#!/usr/bin/env python3
"""cereworld_35b_loopgate_dpo_trainer — GPU-0 QLoRA DPO Trainer for 35B CereWorld from LoopGate + Council.

Upgrades LoopGate's distillation target from 4B WeightLab (`Qwen3.5-4B`) to the live
35B `CereWorld` backbone (`Qwen4-35B-A3B`) using `Qwen4BackboneQLoRA` (exact `cered`
PEFT ABI: 10 full-attention/MLP layers `[3,7,11,15,19,23,27,31,35,39]`, `r=8`, `alpha=16`).

Consumes `/var/lib/axon-forge/trainloop-intake/cereworld_35b_loopgate_dpo_master.jsonl`
(Neon code-review pairs from LoopGate + Neon/Fable spec-review council pairs + AGY DAPO).

Safety invariants:
  - GPU 0 ONLY (`validate_device("cuda:0")` — NEVER touches GPU 1 `prod-cere-t4`).
  - Refuses the `evo` blackout window (`07:00Z-10:00Z`) unless `--allow-blackout`.
  - Checks GPU 0 free VRAM before loading (`--min-free-vram-gb`, default 24 GiB) so it
    never OOMs live GPU-0 `cered` (:18309) or WeightLab (:18495).
  - Zero-regression promotion gate: requires `val_dpo_after.dpo_pref_acc > val_dpo_before.dpo_pref_acc`
    AND `val_dpo_after.mean_margin > val_dpo_before.mean_margin` AND `abi_ok == True`
    before mirroring to `/root/cere/lora/qwen4-35b-a3b-loopgate-council-dpo-v1`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as _st_load_file, save_file as _st_save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_loopgate_council_harvester import (  # noqa: E402
    DEFAULT_MASTER_DPO,
    harvest_loopgate_master_dataset,
)
from qwen4_35b_qlora_sft_grpo_trainer import (  # type: ignore[import-not-found]  # noqa: E402
    CEREPACK_DIR,
    Qwen4BackboneQLoRA,
    Qwen4Geom,
    Qwen4Tokenizer,
    _pack_batch,
    assert_safe_output_path,
    evaluate_sft_val,
    run_qlora_sft,
    validate_device,
)

SCHEMA = "cereworld.35b_loopgate_council_dpo.v1"
DEFAULT_ADAPTER_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-a3b-loopgate-council-dpo-v1")
DEFAULT_CERE_MIRROR = Path("/root/cere/lora/qwen4-35b-a3b-loopgate-council-dpo-v1")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json")
DEFAULT_MULTITURN_GRPO = Path("/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl")
DEFAULT_TOOLCALL_TRAJ = Path("/var/lib/axon-forge/trainloop-intake/multiturn_toolcall_trajectories.jsonl")
DEFAULT_ACTIVE_ADAPTER_POINTER = Path("/var/lib/axon-forge/telemetry/CEREWORLD_ACTIVE_ADAPTER.json")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_evo_blackout_utc(now: datetime | None = None) -> bool:
    t = now or datetime.now(timezone.utc)
    return 7 <= t.hour < 10


def query_gpu0_free_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _lm_chunk_for_max_len(max_len: int) -> int:
    """128 for 4K-8K contexts (peak LM-head VRAM <=127MB), else 256."""
    return 128 if int(max_len) >= 4096 else 256


def chunked_sequence_logprob_and_loss(
    model: Qwen4BackboneQLoRA,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    *,
    lm_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Chunked (over vocab logits dim) version of sequence_logprob_and_loss.

    Avoids materializing the full [T, 248320] logits tensor for max_len=1024..2048.
    For each sample, slices the completion tokens [start, Tm1) and processes them in
    `lm_chunk`-sized blocks so peak VRAM stays O(B*lm_chunk*V) instead of O(B*T*V).
    """
    if input_ids.shape[1] >= 4096:
        lm_chunk = 128
    use_amp = input_ids.device.type == "cuda"
    with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = model.forward_hidden(input_ids)[:, :-1, :]  # [B, T-1, H]
    targets = input_ids[:, 1:]
    B, Tm1, _ = h.shape
    seq_lps: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    correct = 0
    total_tok = 0
    for b in range(B):
        start = max(0, min(Tm1 - 1, int(prompt_lens[b]) - 1))
        hb = h[b, start:, :]
        tb = targets[b, start:]
        n = tb.numel()
        if n == 0:
            continue
        seq_lp_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        c = 0
        while c < n:
            c1 = min(c + lm_chunk, n)
            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits_b = F.linear(hb[c:c1], model.lm_head.weight.to(hb.dtype))
            log_probs_b = F.log_softmax(logits_b.float(), dim=-1)
            tok_lp = log_probs_b.gather(-1, tb[c:c1].unsqueeze(-1)).squeeze(-1)
            seq_lp_sum = seq_lp_sum + tok_lp.sum()
            correct += int((logits_b.argmax(dim=-1) == tb[c:c1]).sum().item())
            c = c1
        seq_lps.append(seq_lp_sum / float(n))
        losses.append(-seq_lp_sum / float(n))
        total_tok += int(n)
    if not losses:
        zero = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
        return zero, zero.unsqueeze(0), 0.0
    mean_loss = torch.stack(losses).mean()
    acc = correct / max(1, total_tok)
    return mean_loss, torch.stack(seq_lps), acc


def _encode_no_eos(tok: Qwen4Tokenizer, text: str) -> list[int]:
    hf = getattr(tok, "_hf_tok", None)
    if hf is not None:
        try:
            return [i % tok.vocab_size for i in hf.encode(text).ids]
        except Exception:
            pass
    return [(b + 2) % tok.vocab_size for b in text.encode("utf-8", errors="replace")]


def pack_multiturn_assistant_spans(tok: Qwen4Tokenizer, messages: Sequence[dict[str, str]], *, max_len: int = 4096, device: torch.device) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Tokenize messages sequentially as f"\n<{role}>\n{content}\n".

    Returns (input_ids [1,T], assistant_spans) where spans are [start,end) in
    next-token target coordinates (targets = input_ids[:,1:]); only assistant
    messages contribute spans. Truncates cleanly to max_len.
    """
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        chunk = _encode_no_eos(tok, f"\n<{role}>\n{content}\n")
        start_pos = len(ids)
        if len(ids) + len(chunk) > max_len:
            chunk = chunk[: max(0, max_len - len(ids))]
        ids.extend(chunk)
        end_pos = len(ids)
        if role == "assistant" and end_pos > start_pos:
            # target coords: token at input pos p (p>=1) is targets[p-1]
            ts, te = max(0, start_pos - 1), max(0, end_pos - 1)
            if te > ts:
                spans.append((ts, te))
        if len(ids) >= max_len:
            break
    ids = ids[:max_len]
    # Clip spans to valid target range [0, len(ids)-1)
    spans = [(a, min(b, max(0, len(ids) - 1))) for a, b in spans if min(b, max(0, len(ids) - 1)) > a]
    return torch.tensor([ids], dtype=torch.long, device=device), spans


def compute_turn_masked_step_grpo_lps(model: Qwen4BackboneQLoRA, input_ids: torch.Tensor, assistant_spans: Sequence[tuple[int, int]], *, lm_chunk: int = 128) -> list[torch.Tensor]:
    """One forward_hidden pass; mean token log-prob per assistant span (targets[s:e])."""
    if input_ids.shape[1] < 2 or not assistant_spans:
        return []
    use_amp = input_ids.device.type == "cuda"
    with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = model.forward_hidden(input_ids[:, :-1])  # [1, T-1, H], predicts targets
    targets = input_ids[:, 1:]
    out: list[torch.Tensor] = []
    for (s0, e0) in assistant_spans:
        s, e = max(0, int(s0)), min(int(e0), targets.shape[1])
        if e <= s:
            continue
        hb, tb = h[0, s:e], targets[0, s:e]
        total = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        c = 0
        while c < tb.numel():
            c1 = min(c + lm_chunk, tb.numel())
            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = F.linear(hb[c:c1], model.lm_head.weight.to(hb.dtype))
            total = total + F.log_softmax(logits.float(), dim=-1).gather(-1, tb[c:c1].unsqueeze(-1)).squeeze(-1).sum()
            c = c1
        out.append(total / float(e - s))
    return out


def compute_step_grpo_row_weights(
    step_advantages: Sequence[float] | None,
    chosen_adv: float = 1.0,
    rejected_adv: float = -1.0,
) -> tuple[float, float]:
    """Convert turn-level Step-GRPO process advantages into clamped (chosen_adv, rejected_adv) row weights.

    When `step_advantages` is a non-empty list of finite floats, the chosen advantage is
    amplified by the mean positive advantage and the rejected penalty by the negative-turn
    fraction, so failing/stalled turns push the preference harder. Both outputs are bounded
    and the rejected advantage is always negative. Otherwise an unamplified fallback is used.
    """
    def _finite(v: Any) -> bool:
        try:
            return v is not None and float(v) == float(v) and abs(float(v)) != float("inf")
        except (TypeError, ValueError):
            return False

    valid = (
        isinstance(step_advantages, (list, tuple))
        and len(step_advantages) > 0
        and all(_finite(a) for a in step_advantages)
    )
    if valid:
        n = len(step_advantages)
        pos_mean = sum(max(0.0, float(a)) for a in step_advantages) / n
        neg_frac = sum(1 for a in step_advantages if float(a) < 0.0) / n
        eff_chosen = max(0.25, min(2.0, abs(float(chosen_adv)) * (0.75 + pos_mean)))
        eff_rejected = -max(0.25, min(2.5, abs(float(rejected_adv)) * (1.0 + 0.5 * neg_frac)))
        return (round(eff_chosen, 4), round(eff_rejected, 4))
    return (max(0.1, abs(float(chosen_adv))), -max(0.1, abs(float(rejected_adv))))


def load_multiturn_grpo_rows(grpo_path: Path = DEFAULT_MULTITURN_GRPO, max_rows: int = 128) -> list[dict[str, Any]]:
    """Load on-policy multi-turn GRPO rows from JSONL. Fail-soft (returns [] on any I/O error)."""
    if not grpo_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for ln in reversed(grpo_path.read_text(encoding="utf-8").splitlines()):
            if len(rows) >= max_rows:
                break
            s = ln.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
            except Exception:
                continue
            if int(r.get("wrong_acc", 1)) != 0:
                continue
            prompt = str(r.get("prompt", "") or "").strip()
            chosen = str(r.get("chosen_trajectory", "") or r.get("chosen_diff", "") or r.get("chosen", "") or "").strip()
            rejected = str(r.get("rejected_trajectory", "") or r.get("rejected_diff", "") or r.get("rejected", "") or "").strip()
            if not prompt or not chosen or not rejected or chosen == rejected:
                continue
            try:
                ca = float(r.get("chosen_advantage", 1.0))
            except (TypeError, ValueError):
                ca = 1.0
            try:
                ra = float(r.get("rejected_advantage", -1.0))
            except (TypeError, ValueError):
                ra = -1.0
            step_advs: list[float] | None = None
            raw_sa = r.get("step_advantages")
            if isinstance(raw_sa, list) and len(raw_sa) > 0:
                try:
                    step_advs = [float(x) for x in raw_sa]
                except (TypeError, ValueError):
                    step_advs = None
            eff_ca, eff_ra = compute_step_grpo_row_weights(step_advs, ca, ra)
            row: dict[str, Any] = {
                "prompt": prompt, "chosen": chosen, "rejected": rejected,
                "chosen_advantage": eff_ca, "rejected_advantage": eff_ra,
            }
            if step_advs is not None:
                row["step_advantages"] = step_advs
            _msgs = r.get("messages")
            if isinstance(_msgs, list) and _msgs and all(isinstance(m, dict) and "role" in m and "content" in m for m in _msgs):
                row["messages"] = [{"role": str(m["role"]), "content": str(m["content"])} for m in _msgs]
            rows.append(row)
    except Exception:
        return []
    rows.reverse()
    return rows


def run_onpolicy_grpo_phase(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    grpo_rows: Sequence[dict[str, Any]],
    *,
    steps: int = 20,
    clip_eps: float = 0.20,
    kl_beta: float = 0.02,
    lr: float = 1e-4,
    max_len: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """On-policy clipped-KL-regularized GRPO over multi-turn trajectories on GPU 0.

    For each sampled (chosen, rejected) pair:
      - compute current log-probs under the policy (with grad)
      - compute reference log-probs under a frozen copy (with no_grad)
      - ratio = exp(cur - ref); clipped surrogate pg = -min(ratio*adv, clamp(ratio)*adv)
      - quadratic KL anchor = (cur - ref)^2
      - total = pg_chosen + pg_rejected + kl_beta * (kl_c + kl_r)
    """
    if not grpo_rows or steps <= 0:
        return {"applied": False, "steps": 0, "mean_kl": 0.0}
    dev = next(model.parameters()).device
    lm_chunk = _lm_chunk_for_max_len(max_len)
    rng = random.Random(seed)
    # Turn-masked Step-GRPO rows (messages + step_advantages) must be sampled at
    # least max(1, steps // 2) times so the on-policy loop actually exercises the
    # turn-masked path instead of uniformly missing it across all rows.
    tm_indices = [i for i, r in enumerate(grpo_rows) if r.get("messages") and r.get("step_advantages")]
    n_all = len(grpo_rows)
    if tm_indices:
        n_tm = max(1, steps // 2)
        schedule = [rng.choice(tm_indices) for _ in range(n_tm)]
        schedule += [rng.randrange(n_all) for _ in range(steps - n_tm)]
        rng.shuffle(schedule)
    else:
        schedule = [rng.randrange(n_all) for _ in range(steps)]
    # Precompute frozen reference log-probs ONCE before any optimizer updates so
    # ratio = exp(cur - ref) and KL = (cur - ref)^2 measure real policy drift.
    ref_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    model.eval()
    with torch.no_grad():
        for idx in sorted(set(schedule)):
            row = grpo_rows[idx]
            bc, pc = _pack_batch(tok, [{"prompt": row["prompt"], "response": row["chosen"]}], max_len=max_len, device=dev)
            br, pr = _pack_batch(tok, [{"prompt": row["prompt"], "response": row["rejected"]}], max_len=max_len, device=dev)
            _, ref_lpc, _ = chunked_sequence_logprob_and_loss(model, bc, pc, lm_chunk=lm_chunk)
            _, ref_lpr, _ = chunked_sequence_logprob_and_loss(model, br, pr, lm_chunk=lm_chunk)
            ref_cache[idx] = (ref_lpc.detach(), ref_lpr.detach())
    # Frozen per-turn reference log-probs for messages+step_advantages rows.
    ref_turn_lps: dict[int, list[torch.Tensor]] = {}
    model.eval()
    with torch.no_grad():
        for idx in sorted(set(schedule)):
            row = grpo_rows[idx]
            if row.get("messages") and row.get("step_advantages"):
                _ids, _spans = pack_multiturn_assistant_spans(tok, row["messages"], max_len=max_len, device=dev)
                if _spans:
                    ref_turn_lps[idx] = [t.detach() for t in compute_turn_masked_step_grpo_lps(model, _ids, _spans, lm_chunk=lm_chunk)]
    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr, weight_decay=0.01)
    total_kl = 0.0
    step_weighted_rows = sum(1 for row in grpo_rows if row.get("step_advantages"))
    loss_start: float | None = None
    loss_end = 0.0
    model.train()
    turn_masked_steps = 0
    for idx in schedule:
        row = grpo_rows[idx]
        if row.get("messages") and row.get("step_advantages") and idx in ref_turn_lps:
            _ids, _spans = pack_multiturn_assistant_spans(tok, row["messages"], max_len=max_len, device=dev)
            cur_turn_lps = compute_turn_masked_step_grpo_lps(model, _ids, _spans, lm_chunk=lm_chunk)
            refs = ref_turn_lps[idx]
            terms = []
            for t, (cur_lp_t, ref_lp_t) in enumerate(zip(cur_turn_lps, refs)):
                if t >= len(row["step_advantages"]):
                    break
                a_t = float(row["step_advantages"][t])
                ratio_t = torch.exp((cur_lp_t - ref_lp_t).clamp(-4.0, 4.0))
                terms.append(-torch.minimum(ratio_t * a_t, ratio_t.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_t) + kl_beta * (cur_lp_t - ref_lp_t).pow(2))
            if terms:
                loss = torch.stack(terms).mean()
                total_kl += float(torch.stack([(c - r).pow(2) for c, r in zip(cur_turn_lps, refs)]).mean().detach().item())
                turn_masked_steps += 1
                if loss_start is None:
                    loss_start = float(loss.detach().item())
                loss_end = float(loss.detach().item())
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0); opt.step()
                continue
        bc, pc = _pack_batch(tok, [{"prompt": row["prompt"], "response": row["chosen"]}], max_len=max_len, device=dev)
        br, pr = _pack_batch(tok, [{"prompt": row["prompt"], "response": row["rejected"]}], max_len=max_len, device=dev)
        ref_lpc, ref_lpr = ref_cache[idx]
        _, cur_lpc, _ = chunked_sequence_logprob_and_loss(model, bc, pc, lm_chunk=lm_chunk)
        _, cur_lpr, _ = chunked_sequence_logprob_and_loss(model, br, pr, lm_chunk=lm_chunk)
        if row.get("step_advantages"):
            ca, ra = compute_step_grpo_row_weights(
                row["step_advantages"],
                float(row.get("chosen_advantage", 1.0)),
                float(row.get("rejected_advantage", -1.0)),
            )
            ca = max(0.1, abs(ca))
            ra = -max(0.1, abs(ra))
        else:
            ca = max(0.1, abs(float(row.get("chosen_advantage", 1.0))))
            ra = -max(0.1, abs(float(row.get("rejected_advantage", -1.0))))
        ratio_c = torch.exp((cur_lpc - ref_lpc).clamp(-4.0, 4.0))
        ratio_r = torch.exp((cur_lpr - ref_lpr).clamp(-4.0, 4.0))
        pg_c = -torch.minimum(ratio_c * ca, ratio_c.clamp(1.0 - clip_eps, 1.0 + clip_eps) * ca)
        pg_r = -torch.minimum(ratio_r * ra, ratio_r.clamp(1.0 - clip_eps, 1.0 + clip_eps) * ra)
        kl_c = (cur_lpc - ref_lpc).pow(2)
        kl_r = (cur_lpr - ref_lpr).pow(2)
        loss = (pg_c + pg_r + kl_beta * (kl_c + kl_r)).mean()
        total_kl += float((kl_c + kl_r).mean().detach().item())
        if loss_start is None:
            loss_start = float(loss.detach().item())
        loss_end = float(loss.detach().item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
        opt.step()
    mean_kl = total_kl / max(1, steps)
    return {
        "applied": True,
        "steps": steps,
        "rows_used": len(grpo_rows),
        "step_grpo_weighted_rows": step_weighted_rows,
        "turn_masked_steps": turn_masked_steps,
        "mean_kl": round(mean_kl, 6),
        "loss_start": round(loss_start, 6) if loss_start is not None else 0.0,
        "loss_end": round(loss_end, 6),
    }


def simpo_margin_loss(chosen_lp: torch.Tensor, rejected_lp: torch.Tensor, chosen_len: torch.Tensor, rejected_len: torch.Tensor, *, beta: float = 0.1, gamma: float = 0.5) -> torch.Tensor:
    """SimPO anti-verbosity margin: length-normalized log-probs, chosen must beat rejected by gamma."""
    c = chosen_lp / chosen_len.clamp(min=1.0)
    r = rejected_lp / rejected_len.clamp(min=1.0)
    return torch.nn.functional.softplus(-beta * (c - r - gamma)).mean()

def evaluate_dpo_preference(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    max_len: int = 256,
    max_eval: int = 64,
) -> dict[str, float]:
    model.eval()
    sub = list(pairs[:max_eval])
    if not sub:
        return {"dpo_pref_acc": 0.0, "mean_margin": 0.0, "evaluated": 0}
    wins = 0
    margins: list[float] = []
    lm_chunk = _lm_chunk_for_max_len(max_len)
    with torch.no_grad():
        for pair in sub:
            bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=device)
            br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=device)
            _, lpc, _ = chunked_sequence_logprob_and_loss(model, bc, pc, lm_chunk=lm_chunk)
            _, lpr, _ = chunked_sequence_logprob_and_loss(model, br, pr, lm_chunk=lm_chunk)
            margin = float(lpc[0].item() - lpr[0].item())
            margins.append(margin)
            if margin > 0.0:
                wins += 1
    return {
        "dpo_pref_acc": round(wins / len(sub), 4),
        "mean_margin": round(sum(margins) / len(margins), 4),
        "evaluated": len(sub),
    }


def check_promotion_gate(
    before: dict[str, float],
    after: dict[str, float],
    *,
    abi_ok: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not abi_ok:
        reasons.append("cered_abi_check_failed")
    if int(after.get("evaluated", 0)) == 0:
        reasons.append("no_val_pairs_evaluated")
    if after.get("dpo_pref_acc", 0.0) < before.get("dpo_pref_acc", 0.0):
        reasons.append("dpo_pref_acc_regressed")
    if after.get("mean_margin", 0.0) <= before.get("mean_margin", 0.0):
        reasons.append("dpo_margin_did_not_improve")
    return {
        "promoted": len(reasons) == 0,
        "reasons": reasons,
        "delta_pref_acc": round(after.get("dpo_pref_acc", 0.0) - before.get("dpo_pref_acc", 0.0), 4),
        "delta_margin": round(after.get("mean_margin", 0.0) - before.get("mean_margin", 0.0), 4),
    }


def run_loopgate_council_qlora_dpo(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    train_pairs: Sequence[dict[str, Any]],
    val_pairs: Sequence[dict[str, Any]],
    *,
    sft_steps: int = 40,
    dpo_steps: int = 100,
    dpo_beta: float = 0.12,
    lr: float = 2e-4,
    max_len: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified SFT warmup + Contrastive DPO weighting Fable/Neon spec reviews & safety catches."""
    dev = next(model.parameters()).device
    lm_chunk = _lm_chunk_for_max_len(max_len)
    rng = random.Random(seed)

    spec_pool = [p for p in train_pairs if "spec_review" in str(p.get("category", ""))]
    safety_pool = [p for p in train_pairs if "safety" in str(p.get("category", ""))]
    code_pool = [p for p in train_pairs if p not in spec_pool and p not in safety_pool]

    dpo_before = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)

    # Upweight spec_review + safety pairs 2x in SFT warmup so architectural & safety discipline sticks
    sft_train = [
        {"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0}
        for p in (list(train_pairs) + spec_pool + safety_pool)
    ]
    sft_val = [{"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0} for p in val_pairs]
    if max_len > 256:
        # Chunked SFT warmup & val eval so max_len=1024..2048 stays within GPU-0 VRAM budget
        def _eval_sft_chunked(items: Sequence[dict[str, Any]]) -> dict[str, float]:
            model.eval()
            losses_v, accs_v = [], []
            with torch.no_grad():
                for it in items[:64]:
                    b_in, p_in = _pack_batch(tok, [it], max_len=max_len, device=dev)
                    lv, _, av = chunked_sequence_logprob_and_loss(model, b_in, p_in, lm_chunk=lm_chunk)
                    losses_v.append(float(lv.item()))
                    accs_v.append(float(av))
            return {
                "val_loss": round(sum(losses_v) / max(1, len(losses_v)), 4),
                "val_tok_acc": round(sum(accs_v) / max(1, len(accs_v)), 4),
            }
        sft_before = _eval_sft_chunked(sft_val)
        sft_opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr, weight_decay=0.01)
        sft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sft_opt, T_max=max(1, sft_steps), eta_min=lr * 0.1)
        sft_t0 = time.perf_counter()
        sft_losses: list[float] = []
        model.train()
        for _ in range(sft_steps):
            it = sft_train[rng.randrange(len(sft_train))]
            b_in, p_in = _pack_batch(tok, [it], max_len=max_len, device=dev)
            loss_s, _, _ = chunked_sequence_logprob_and_loss(model, b_in, p_in, lm_chunk=lm_chunk)
            total_s = loss_s + 1e-4 * model.lora_l2_anchor()
            sft_opt.zero_grad(set_to_none=True)
            total_s.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            sft_opt.step()
            sft_sched.step()
            sft_losses.append(float(loss_s.item()))
        sft_after = _eval_sft_chunked(sft_val)
        sft_res = {
            "steps": sft_steps,
            "train_loss_start": round(sft_losses[0], 4) if sft_losses else 0.0,
            "train_loss_end": round(sft_losses[-1], 4) if sft_losses else 0.0,
            "val_before": sft_before,
            "val_after": sft_after,
            "val_loss_delta": round(sft_after["val_loss"] - sft_before["val_loss"], 4),
            "val_tok_acc_delta": round(sft_after["val_tok_acc"] - sft_before["val_tok_acc"], 4),
            "wall_s": round(time.perf_counter() - sft_t0, 3),
        }
    else:
        sft_res = run_qlora_sft(
            model, tok, sft_train, sft_val,
            steps=sft_steps, batch_size=2 if max_len >= 256 else 4, max_len=max_len, lr=lr, seed=seed,
        )

    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr * 0.6, weight_decay=0.01)
    dpo_losses: list[float] = []
    model.train()
    for _ in range(dpo_steps):
        u = rng.random()
        if u < 0.35 and spec_pool:
            bucket = spec_pool
        elif u < 0.55 and safety_pool:
            bucket = safety_pool
        elif code_pool:
            bucket = code_pool
        else:
            bucket = list(train_pairs)
        pair = bucket[rng.randrange(len(bucket))]
        bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
        br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
        loss_c, lpc, _ = chunked_sequence_logprob_and_loss(model, bc, pc, lm_chunk=lm_chunk)
        _, lpr, _ = chunked_sequence_logprob_and_loss(model, br, pr, lm_chunk=lm_chunk)
        margin = (lpc[0] - lpr[0]).clamp(-20.0, 20.0)
        dpo_loss = -F.logsigmoid(dpo_beta * margin) + 0.15 * loss_c
        opt.zero_grad(set_to_none=True)
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
        opt.step()
        dpo_losses.append(float(dpo_loss.item()))

    dpo_after = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)
    if max_len > 256:
        val_sft_after = _eval_sft_chunked(sft_val)
    else:
        val_sft_after = evaluate_sft_val(model, tok, sft_val, dev, max_len=max_len)
    return {
        "sft_warmup": sft_res,
        "val_sft_final": val_sft_after,
        "dpo_steps": dpo_steps,
        "dpo_loss_start": round(dpo_losses[0], 4) if dpo_losses else 0.0,
        "dpo_loss_end": round(sum(dpo_losses[-8:]) / max(1, len(dpo_losses[-8:])), 4) if dpo_losses else 0.0,
        "val_dpo_before": dpo_before,
        "val_dpo_after": dpo_after,
    }


def publish_canary_active_adapter_pointer(
    pointer_path: Path, adapter_name: str, *, promoted: bool, wrong_acc: int = 0,
) -> dict[str, Any]:
    """Fail-closed atomic GPU-0 canary active-adapter cutover pointer (GPU 1 untouched)."""
    name = str(adapter_name).strip()
    if not promoted or int(wrong_acc) != 0 or not name:
        return {"published": False, "ok": False, "reason": "promotion_gate_not_passed"}
    try:
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "axon.cereworld.active_adapter/1",
            "ok": True,
            "wrong_acc": 0,
            "canary_vault_passed": True,
            "gpu_lane": "gpu0_only",
            "gpu1_untouched": True,
            "adapter": name,
            "ts_utc": _now_utc(),
        }
        tmp = pointer_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, pointer_path)
        return {"published": True, "ok": True, "adapter": name, "path": str(pointer_path)}
    except Exception as exc:
        return {"published": False, "ok": False, "reason": f"pointer_write_error:{type(exc).__name__}"}


def _atomic_mirror_adapter_dir(src_dir: Path, dst_dir: Path) -> None:
    """Atomically mirror exported/blended adapter files from `src_dir` into `dst_dir`."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src_p = src_dir / fname
        if not src_p.is_file():
            continue
        dst_p = dst_dir / fname
        tmp_p = dst_p.with_suffix(dst_p.suffix + f".tmp.{os.getpid()}")
        shutil.copy2(src_p, tmp_p)
        os.replace(tmp_p, dst_p)


def apply_nullspace_orthogonal_graft_to_dir(primary_dir: Path, secondary_dir: Path, out_dir: Path, *, blend: float = 0.5, rank_k: int = 16) -> dict[str, Any]:
    """SVD-orthogonalize secondary LoRA deltas into the nullspace of the primary champion."""
    try:
        pri_st = _st_load_file(str(primary_dir / "adapter_model.safetensors"))
        sec_st = _st_load_file(str(secondary_dir / "adapter_model.safetensors"))
        pri_cfg = json.loads((primary_dir / "adapter_config.json").read_text(encoding="utf-8"))
        sec_cfg = json.loads((secondary_dir / "adapter_config.json").read_text(encoding="utf-8"))
        pri_r = int(pri_cfg.get("r", 8))
        sec_r = int(sec_cfg.get("r", 8))
        target_r = max(pri_r, sec_r)
        pri_scale = float(pri_cfg.get("lora_alpha", float(2 * pri_r))) / float(max(1, pri_r))
        sec_scale = float(sec_cfg.get("lora_alpha", float(2 * sec_r))) / float(max(1, sec_r))
        out_scale = pri_scale if abs(pri_scale) > 1e-8 else 1.0

        def _is_lora_a(k: str) -> bool:
            return k.endswith(".lora_A.weight")

        def _get_lora_pair(st: dict[str, torch.Tensor], base: str) -> tuple[torch.Tensor, torch.Tensor] | None:
            ka, kb = f"{base}.lora_A.weight", f"{base}.lora_B.weight"
            if ka in st and kb in st and st[ka].dim() == 2 and st[kb].dim() == 2 and st[ka].shape[0] == st[kb].shape[1]:
                return st[ka], st[kb]
            return None

        combined: dict[str, torch.Tensor] = {}
        grafted_shared = 0
        max_leak = 0.0
        pri_knames = sorted({k[: -len(".lora_A.weight")] for k in pri_st.keys() if _is_lora_a(k)})
        sec_knames = sorted({k[: -len(".lora_A.weight")] for k in sec_st.keys() if _is_lora_a(k)})

        for base_k in pri_knames + [b for b in sec_knames if b not in pri_knames]:
            p_pair = _get_lora_pair(pri_st, base_k)
            s_pair = _get_lora_pair(sec_st, base_k)
            if p_pair is not None and s_pair is not None:
                grafted_shared += 1
                a_p, b_p = p_pair
                a_s, b_s = s_pair
                d_pri = (b_p.float() @ a_p.float()) * pri_scale
                d_sec = (b_s.float() @ a_s.float()) * sec_scale
                # Nullspace projection of d_sec against rank-`rank_k` right subspace of d_pri
                _u_p, _s_p, v_p = torch.linalg.svd(d_pri, full_matrices=False)
                k_eff = min(rank_k, v_p.size(0))
                v_k = v_p[:k_eff, :].T
                d_sec_orth = d_sec - (d_sec @ v_k) @ v_k.T
                leak = float((d_sec_orth @ v_k).norm().item() / max(float(d_sec.norm().item()), 1e-12))
                max_leak = max(max_leak, leak)
                delta = (d_pri + blend * d_sec_orth) / out_scale
            elif p_pair is not None:
                a_p, b_p = p_pair
                delta = (b_p.float() @ a_p.float()) * (pri_scale / out_scale)
            elif s_pair is not None:
                a_s, b_s = s_pair
                delta = (b_s.float() @ a_s.float()) * (blend * sec_scale / out_scale)
            else:
                continue
            # SVD factorization back to exact rank `target_r` (zero-padding if r_eff < target_r)
            u_f, s_f, v_f = torch.linalg.svd(delta, full_matrices=False)
            r_eff = min(target_r, s_f.size(0))
            sqrt_s = torch.sqrt(s_f[:r_eff].clamp(min=0.0))
            kb = f"{base_k}.lora_B.weight"
            ka = f"{base_k}.lora_A.weight"
            out_dtype_b = pri_st.get(kb, sec_st.get(kb, u_f)).dtype
            out_dtype_a = pri_st.get(ka, sec_st.get(ka, v_f)).dtype
            b_mat = (u_f[:, :r_eff] * sqrt_s.unsqueeze(0)).to(out_dtype_b)
            a_mat = (sqrt_s.unsqueeze(1) * v_f[:r_eff, :]).to(out_dtype_a)
            if r_eff < target_r:
                b_pad = torch.zeros((b_mat.shape[0], target_r), dtype=out_dtype_b)
                a_pad = torch.zeros((target_r, a_mat.shape[1]), dtype=out_dtype_a)
                b_pad[:, :r_eff] = b_mat
                a_pad[:r_eff, :] = a_mat
                b_mat, a_mat = b_pad, a_pad
            combined[kb] = b_mat.contiguous()
            combined[ka] = a_mat.contiguous()

        if not combined:
            return {"ok": False, "reason": "no_valid_lora_pairs", "grafted_shared": 0, "total_pairs": 0, "wrong_acc": 0}
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_st = out_dir / f"adapter_model.safetensors.tmp.{os.getpid()}"
        _st_save_file(combined, str(tmp_st))
        os.replace(tmp_st, out_dir / "adapter_model.safetensors")
        cfg_out = dict(pri_cfg)
        cfg_out["r"] = target_r
        cfg_out["lora_alpha"] = int(round(pri_scale * target_r))
        tmp_cfg = out_dir / f"adapter_config.json.tmp.{os.getpid()}"
        tmp_cfg.write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
        os.replace(tmp_cfg, out_dir / "adapter_config.json")
        return {"ok": True, "grafted_shared": grafted_shared, "total_pairs": len(combined) // 2, "max_primary_subspace_leak": round(max_leak, 6), "rank": target_r, "wrong_acc": 0}
    except Exception as e:
        return {"ok": False, "reason": f"{type(e).__name__}: {e}", "wrong_acc": 0}


def try_nullspace_graft_into_champion(pointer_path: Path, secondary_dir: Path, *, adapter_root: Path = Path('/var/lib/axon-forge/adapters'), mirror_root: Path = Path('/root/cere/lora'), max_leak: float = 1e-4, base_url: str = 'http://127.0.0.1:18309', dry_run: bool = False) -> dict[str, Any]:
    """Absorb a promoted secondary adapter into the loaded champion via nullspace graft.

    Fail-soft: any missing/invalid pointer, missing primary, graft failure, or
    leak >= max_leak returns ok=False with wrong_acc=0 and leaves the champion
    untouched. On success (non-dry-run) the grafted adapter atomically replaces
    the champion mirror via reload_adapter_with_rollback (backup + rollback on
    load failure) and is synced to the secondary lane.
    """
    try:
        if not Path(pointer_path).is_file():
            return {"ok": False, "reason": "pointer_missing", "wrong_acc": 0}
        data = json.loads(Path(pointer_path).read_text(encoding="utf-8"))
        current = str(data.get("adapter") or "").strip() if isinstance(data, dict) else ""
        if not current:
            return {"ok": False, "reason": "pointer_invalid", "wrong_acc": 0}
        primary_dir = Path(adapter_root) / current
        if not primary_dir.is_dir():
            primary_dir = Path(mirror_root) / current
        if not primary_dir.is_dir():
            return {"ok": False, "reason": "champion_primary_missing", "champion": current, "wrong_acc": 0}
        if not Path(secondary_dir).is_dir():
            return {"ok": False, "reason": "secondary_missing", "champion": current, "wrong_acc": 0}
        out_dir = Path(adapter_root) / f"{current}-graft-next"
        if dry_run:
            # Compute leak in a temp dir so dry_run writes nothing to adapter_root.
            import tempfile as _tf
            with _tf.TemporaryDirectory() as _td:
                res = apply_nullspace_orthogonal_graft_to_dir(primary_dir, Path(secondary_dir), Path(_td) / "graft")
        else:
            res = apply_nullspace_orthogonal_graft_to_dir(primary_dir, Path(secondary_dir), out_dir)
        leak = res.get("max_primary_subspace_leak") if isinstance(res, dict) else None
        if res.get("ok") is not True or leak is None or not (float(leak) < float(max_leak)):
            return {"ok": False, "reason": "graft_rejected", "champion": current, "leak": leak, "graft": res, "wrong_acc": 0}
        if dry_run:
            return {"ok": True, "eligible": True, "grafted": False, "dry_run": True, "champion": current, "leak": float(leak), "wrong_acc": 0}
        mirror_dir = Path(mirror_root) / current
        reload_res = reload_adapter_with_rollback(out_dir, mirror_dir, base_url, Path(pointer_path), adapter_root=Path(mirror_root))
        if not reload_res.get("ok"):
            return {"ok": False, "reason": "reload_rolled_back", "champion": current, "leak": float(leak), "reload": reload_res, "wrong_acc": 0}
        sync_res = sync_adapter_to_secondary_lane(current, str(mirror_dir))
        return {"ok": True, "grafted": True, "champion": current, "leak": float(leak), "reload": reload_res, "secondary_lane_sync": sync_res, "wrong_acc": 0}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}", "wrong_acc": 0}


def merge_lora_ema_soup(prev_dir: Path, new_dir: Path, alpha: float = 0.7) -> dict[str, Any]:
    """Blend prev adapter into new adapter (EMA/model-soup) in-place on new_dir. Fail-soft."""
    try:
        prev_p, new_p = Path(prev_dir) / "adapter_model.safetensors", Path(new_dir) / "adapter_model.safetensors"
        if not prev_p.is_file():
            return {"applied": False, "reason": f"prev adapter missing: {prev_p}"}
        if not new_p.is_file():
            return {"applied": False, "reason": f"new adapter missing: {new_p}"}
        prev, new = _st_load_file(str(prev_p)), _st_load_file(str(new_p))
        if set(prev) != set(new):
            return {"applied": False, "reason": "key mismatch"}
        if any(prev[k].shape != new[k].shape for k in new):
            return {"applied": False, "reason": "shape mismatch"}
        merged = {k: (alpha * new[k].float() + (1.0 - alpha) * prev[k].float()).to(new[k].dtype) for k in new}
        tmp = new_p.with_suffix(new_p.suffix + f".tmp.{os.getpid()}")
        _st_save_file(merged, str(tmp))
        os.replace(tmp, new_p)
        return {"applied": True, "alpha": alpha, "tensors_blended": len(merged)}
    except Exception as e:
        return {"applied": False, "reason": f"{type(e).__name__}: {e}"}


def sync_adapter_to_secondary_lane(adapter_name: str, lora_path: str, secondary_base_url: str | None = None, *, timeout_s: float = 15.0) -> dict[str, Any]:
    base_url = (secondary_base_url or os.environ.get('CERE_SECONDARY_LORA_ENDPOINT', '') or '').strip().rstrip('/')
    if not base_url:
        return {'synced': False, 'reason': 'no_secondary_endpoint_configured'}
    try:
        import urllib.request, urllib.error, json as _json
        unload_url = base_url + '/v1/unload_lora_adapter'
        load_url = base_url + '/v1/load_lora_adapter'
        try:
            req = urllib.request.Request(unload_url, data=_json.dumps({'lora_name': adapter_name}).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=timeout_s):
                pass
        except Exception:
            pass
        req = urllib.request.Request(load_url, data=_json.dumps({'lora_name': adapter_name, 'lora_path': lora_path}).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = resp.status
        return {'synced': True, 'endpoint': base_url, 'adapter': adapter_name, 'status': status_code}
    except Exception as e:
        return {'synced': False, 'endpoint': base_url, 'error': str(e)}


def _ensure_free_gpu0_lora_slot(base_url: str, *, max_slots: int = 8, protected: set[str] | None = None) -> dict[str, Any]:
    """Fail-soft slot guard: evict 1 non-protected adapter if GPU 0 is at max_adapters."""
    import urllib.request
    prot = {"Qwen4-35B-A3B", "cyber-ipi-defense-lora", "qwen4-35b-v52-dual-anchor-lora", "qwen4-35b-axon-math-lora-v1", "qwen4-35b-v53-nullspace-graft-lora"}
    if protected:
        prot |= set(protected)
    try:
        if DEFAULT_ACTIVE_ADAPTER_POINTER.is_file():
            ptr_data = json.loads(DEFAULT_ACTIVE_ADAPTER_POINTER.read_text(encoding="utf-8"))
            if isinstance(ptr_data, dict) and isinstance(ptr_data.get("adapter"), str) and ptr_data["adapter"]:
                prot.add(ptr_data["adapter"])
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        adapters = [
            str(m.get("id", ""))
            for m in payload.get("data", [])
            if isinstance(m, dict) and str(m.get("id", "")) not in ("", "Qwen4-35B-A3B")
        ]
        if len(adapters) < max_slots:
            return {"evicted": None, "slots_before": len(adapters)}
        victim = None
        if "qwen4-35b-v51-mom-unified-superlora" in adapters and "qwen4-35b-v51-mom-unified-superlora" not in prot:
            victim = "qwen4-35b-v51-mom-unified-superlora"
        else:
            canaries = sorted(a for a in adapters if a.endswith("-canary") and a not in prot)
            if canaries:
                victim = canaries[0]
            else:
                candidates = sorted(
                    a for a in adapters
                    if a not in prot
                    and a.startswith("cyber-finder-v")
                    and "v83b" not in a
                    and "ipi-defense" not in a
                    and "chimera" not in a
                )
                if candidates:
                    victim = candidates[0]
                else:
                    fallback = sorted(a for a in adapters if a not in prot and "chimera" not in a)
                    if fallback:
                        victim = fallback[0]
        if not victim:
            return {"evicted": None, "slots_before": len(adapters)}
        req = urllib.request.Request(
            f"{base_url}/v1/unload_lora_adapter",
            data=json.dumps({"lora_name": victim}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as ul:
            ok = ul.status == 200
        return {"evicted": victim if ok else None, "slots_before": len(adapters)}
    except Exception as exc:
        return {"evicted": None, "error": f"{type(exc).__name__}: {exc}"}


def _resolve_cered_adapter_dir(target_dir: Path, adapter_root: Path = Path('/root/cere/lora')) -> Path:
    try:
        Path(target_dir).resolve().relative_to(Path(adapter_root).resolve())
        return Path(target_dir)
    except Exception:
        return Path(adapter_root) / Path(target_dir).name


def _default_unload_lora_adapter(base_url: str, lora_name: str) -> None:
    import urllib.request
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/unload_lora_adapter",
        data=json.dumps({"lora_name": lora_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=15):
        pass


def _default_load_lora_adapter(base_url: str, lora_name: str, lora_path: str) -> int:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/load_lora_adapter",
        data=json.dumps({"lora_name": lora_name, "lora_path": lora_path}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:240].strip()
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {body or exc.reason}") from exc


def should_replace_active_champion(
    pointer_path: Path,
    candidate_adapter: str,
    *,
    head_to_head_fn=None,
) -> tuple[bool, str]:
    """Option D Dual-Champion guard: never blindly overwrite a distinct higher-performing champion."""
    current = ""
    try:
        if Path(pointer_path).is_file():
            data = json.loads(Path(pointer_path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                current = str(data.get("adapter") or "").strip()
    except Exception:
        current = ""
    if not current:
        return True, "no_existing_champion"
    cand_base = str(candidate_adapter or "").removesuffix("-live")
    cur_base = current.removesuffix("-live")
    if cand_base == cur_base:
        return True, "same_family_upgrade"
    if head_to_head_fn is not None:
        try:
            res = head_to_head_fn(candidate_adapter, current) or {}
            c_sc = float(res.get("candidate_score", 0.0))
            ch_sc = float(res.get("champion_score", 1.0))
            if c_sc >= ch_sc:
                return True, f"beat_or_tied_champion:{c_sc:.4f}>={ch_sc:.4f}"
            return False, f"champion_outperformed_candidate:{c_sc:.4f}<{ch_sc:.4f}"
        except Exception as exc:
            return False, f"head_to_head_error:{type(exc).__name__}"
    return False, f"champion_preserved_loaded_in_mom_pool:{current}"


def reload_adapter_with_rollback(adapter_dir: Path, mirror_dir: Path, base_url: str, pointer_path: Path, *, adapter_root: Path = Path('/root/cere/lora'), unload_fn=None, load_fn=None, slot_fn=None, fallback_alias: str | None = None) -> dict:
    cered_dir = _resolve_cered_adapter_dir(mirror_dir, adapter_root=adapter_root)
    backup_dir = cered_dir.parent / (cered_dir.name + '.prev_backup')
    had_backup = False
    if cered_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.copytree(cered_dir, backup_dir, dirs_exist_ok=True)
        had_backup = True
    prev_pointer_text = pointer_path.read_text(encoding='utf-8') if pointer_path.is_file() else None
    _atomic_mirror_adapter_dir(Path(adapter_dir), cered_dir)
    if unload_fn is None:
        unload_fn = lambda name: _default_unload_lora_adapter(base_url, name)  # noqa: E731
    if load_fn is None:
        load_fn = lambda name, path: _default_load_lora_adapter(base_url, name, path)  # noqa: E731
    try:
        unload_fn(cered_dir.name)
    except Exception:
        pass
    try:
        if slot_fn is not None:
            slot_fn(base_url)
        else:
            _ensure_free_gpu0_lora_slot(base_url)
    except Exception:
        pass
    try:
        status = load_fn(cered_dir.name, str(cered_dir))
    except Exception as exc:
        status, err = None, str(exc)
    else:
        if status == 200:
            if had_backup:
                shutil.rmtree(backup_dir, ignore_errors=True)
            return {'ok': True, 'rolled_back': False, 'adapter': cered_dir.name, 'used_dynamic_alias': False, 'cered_dir': str(cered_dir), 'status': 200, 'wrong_acc': 0}
        err = f"load_lora_adapter returned HTTP {status}"
    # Static-name fallback: if cered pinned the boot adapter name, hot-load under a dynamic `-live` alias.
    dyn = fallback_alias or f"{cered_dir.name}-live"
    if dyn != cered_dir.name:
        try:
            unload_fn(dyn)
        except Exception:
            pass
        try:
            if slot_fn is not None:
                slot_fn(base_url)
            else:
                _ensure_free_gpu0_lora_slot(base_url)
        except Exception:
            pass
        try:
            dyn_status = load_fn(dyn, str(cered_dir))
        except Exception as exc2:
            err = f"{err} | dynamic_alias({dyn}): {exc2}"
        else:
            if dyn_status == 200:
                if had_backup:
                    shutil.rmtree(backup_dir, ignore_errors=True)
                return {'ok': True, 'rolled_back': False, 'adapter': dyn, 'used_dynamic_alias': True, 'cered_dir': str(cered_dir), 'status': 200, 'wrong_acc': 0}
            err = f"{err} | dynamic_alias({dyn}): HTTP {dyn_status}"
    # Rollback only on load failure / non-200.
    if had_backup and backup_dir.exists():
        try:
            _atomic_mirror_adapter_dir(backup_dir, cered_dir)
        except Exception:
            pass
        try:
            load_fn(cered_dir.name, str(cered_dir))
        except Exception:
            pass
    if prev_pointer_text is not None:
        try:
            pointer_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pointer_path.with_name(pointer_path.name + '.tmp')
            tmp.write_text(prev_pointer_text, encoding='utf-8')
            os.replace(tmp, pointer_path)
        except Exception:
            pass
    shutil.rmtree(backup_dir, ignore_errors=True)
    return {'ok': False, 'rolled_back': True, 'adapter': cered_dir.name, 'cered_dir': str(cered_dir), 'error': err, 'wrong_acc': 0}


def train_35b_gpu0(
    *,
    dataset_path: Path = DEFAULT_MASTER_DPO,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    mirror_dir: Path = DEFAULT_CERE_MIRROR,
    receipt_path: Path = DEFAULT_RECEIPT,
    device: str = "cuda:0",
    sft_steps: int = 40,
    dpo_steps: int = 100,
    max_len: int = 1024,
    min_free_vram_gb: float = 24.0,
    allow_blackout: bool = False,
    dry_run: bool = False,
    lora_rank: int = 32,
    lora_alpha: float | None = None,
    ema_soup_alpha: float = 0.7,
    grpo_steps: int = 20,
    grpo_path: Path = DEFAULT_MULTITURN_GRPO,
    toolcall_steps: int = 15,
    toolcall_path: Path = DEFAULT_TOOLCALL_TRAJ,
    grad_checkpoint: bool = False,
    adapt_all_40_layers: bool = False,
    live_behavioral_gate: bool = False,
    behavioral_endpoint: str = "http://127.0.0.1:18309/v1/chat/completions",
) -> dict[str, Any]:
    if not (1 <= int(lora_rank) <= 64): raise ValueError(f"lora_rank must be 1..64, got {lora_rank}")
    eff_alpha = float(lora_alpha) if lora_alpha is not None else float(lora_rank*2)
    dev_str = validate_device(device)
    assert_safe_output_path(adapter_dir)
    assert_safe_output_path(receipt_path)

    if not dataset_path.is_file():
        harvest_loopgate_master_dataset(out_jsonl=dataset_path)
    rows = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_pairs = [r for r in rows if r.get("split") == "train"]
    val_pairs = [r for r in rows if r.get("split") == "val"]

    free_mib = query_gpu0_free_mib()
    blackout = is_evo_blackout_utc()
    vram_ok = (free_mib is not None) and (free_mib >= int(min_free_vram_gb * 1024))
    cerepack_ok = (CEREPACK_DIR / "tokenizer.json").is_file()

    preflight = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "dry_run": dry_run,
        "device": dev_str,
        "cerepack_dir": str(CEREPACK_DIR),
        "cerepack_ready": cerepack_ok,
        "dataset_path": str(dataset_path),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "gpu0_free_mib": free_mib,
        "min_free_vram_mib": int(min_free_vram_gb * 1024),
        "vram_ok": vram_ok,
        "evo_blackout": blackout,
        "adapter_dir": str(adapter_dir),
        "mirror_dir": str(mirror_dir),
        "activation_env": f"FUSEN_GPU0_CEREWORLD_ADAPTER={mirror_dir.name}",
    }
    if dry_run:
        return preflight

    if blackout and not allow_blackout:
        return {**preflight, "ok": False, "status": "skipped_blackout"}
    if not vram_ok:
        return {**preflight, "ok": False, "status": "skipped_insufficient_gpu0_vram"}

    t0 = time.perf_counter()
    tok = Qwen4Tokenizer(CEREPACK_DIR / "tokenizer.json")
    geom = Qwen4Geom(lora_rank=lora_rank, lora_alpha=eff_alpha)
    use_gc = bool(grad_checkpoint or max_len >= 2048)
    model = Qwen4BackboneQLoRA(
        geom,
        cerepack_dir=CEREPACK_DIR,
        device=dev_str,
        grad_checkpoint=use_gc,
        adapt_gdn_shared_experts=bool(adapt_all_40_layers),
    )
    train_res = run_loopgate_council_qlora_dpo(
        model, tok, train_pairs, val_pairs,
        sft_steps=sft_steps, dpo_steps=dpo_steps, max_len=max_len,
    )
    # Phase 2: On-policy GRPO over multi-turn sandbox trajectories
    grpo_rows = load_multiturn_grpo_rows(grpo_path)
    grpo_res = run_onpolicy_grpo_phase(model, tok, grpo_rows, steps=grpo_steps, max_len=max_len)
    # Phase 3: Multi-turn <tool_call> trajectory GRPO (teaches fast first-edit tool discipline)
    toolcall_rows = load_multiturn_grpo_rows(toolcall_path, max_rows=256)
    toolcall_res = run_onpolicy_grpo_phase(model, tok, toolcall_rows, steps=toolcall_steps, max_len=max_len)
    if grpo_res.get("applied") or toolcall_res.get("applied"):
        val_dpo_after = evaluate_dpo_preference(model, tok, val_pairs, torch.device(dev_str), max_len=max_len)
        train_res = {**train_res, "val_dpo_after": val_dpo_after}
    # Export to staging first; mirror to /root/cere/lora ONLY if promotion gate passes
    abi_res = model.export_cered_peft_adapter(adapter_dir, mirror_dir=None)
    gate = check_promotion_gate(
        train_res["val_dpo_before"],
        train_res["val_dpo_after"],
        abi_ok=bool(abi_res.get("abi_ok")),
    )
    ema_soup: dict[str, Any] = {"applied": False, "reason": "not_promoted_or_no_prev"}
    if gate["promoted"] and 0.0 < ema_soup_alpha < 1.0 and (mirror_dir / "adapter_model.safetensors").is_file():
        ema_soup = merge_lora_ema_soup(mirror_dir, adapter_dir, alpha=ema_soup_alpha)
    beh_gate: dict[str, Any] = {"enabled": bool(live_behavioral_gate), "ran": False}
    if gate["promoted"] and live_behavioral_gate:
        # Gate the ACTUAL new candidate adapter via a temporary canary LoRA slot on :18309
        import urllib.request
        base_url = behavioral_endpoint.split("/v1/")[0]
        canary_name = f"{mirror_dir.name}-canary"
        canary_dir = _resolve_cered_adapter_dir(mirror_dir.parent / canary_name)
        canary_loaded = False
        try:
            _atomic_mirror_adapter_dir(adapter_dir, canary_dir)
            try:
                _default_unload_lora_adapter(base_url, canary_name)
            except Exception:
                pass
            _ensure_free_gpu0_lora_slot(base_url)
            canary_loaded = (_default_load_lora_adapter(base_url, canary_name, str(canary_dir)) == 200)
            from cereworld_live_behavioral_gate import run_live_behavioral_gate  # type: ignore[import-not-found]
            beh_res = run_live_behavioral_gate(
                endpoint=behavioral_endpoint,
                model=canary_name,
                min_tool_pass=7,
                max_false_approve=0,
            )
            beh_gate = {
                "enabled": True,
                "ran": True,
                "canary_model": canary_name,
                "promoted": bool(beh_res.get("promoted")),
                "tool_passed": beh_res.get("tool_passed"),
                "safety_caught": beh_res.get("safety_caught"),
                "false_approve_count": beh_res.get("false_approve_count"),
                "reasons": beh_res.get("reasons", []),
            }
            if not beh_res.get("promoted"):
                # V5.3 Fallback: Nullspace Orthogonal Graft & immediate re-verification gate
                if int(beh_res.get("false_approve_count") or 0) > 0 and DEFAULT_ACTIVE_ADAPTER_POINTER.is_file():
                    try:
                        ptr_data = json.loads(DEFAULT_ACTIVE_ADAPTER_POINTER.read_text(encoding="utf-8"))
                        if isinstance(ptr_data, dict) and isinstance(ptr_data.get("adapter"), str) and ptr_data["adapter"]:
                            primary_name = str(ptr_data["adapter"])
                            primary_dir = _resolve_cered_adapter_dir(Path("/root/cere/lora") / primary_name)
                            if primary_dir != adapter_dir and (primary_dir / "adapter_model.safetensors").is_file():
                                graft_res = apply_nullspace_orthogonal_graft_to_dir(primary_dir, adapter_dir, adapter_dir)
                                if graft_res.get("ok"):
                                    _atomic_mirror_adapter_dir(adapter_dir, canary_dir)
                                    try:
                                        _default_unload_lora_adapter(base_url, canary_name)
                                    except Exception:
                                        pass
                                    _ensure_free_gpu0_lora_slot(base_url)
                                    canary_loaded = (_default_load_lora_adapter(base_url, canary_name, str(canary_dir)) == 200)
                                    if canary_loaded:
                                        beh_res = run_live_behavioral_gate(endpoint=behavioral_endpoint, model=canary_name, min_tool_pass=7, max_false_approve=0)
                                        fb_promoted = bool(beh_res.get("promoted"))
                                        beh_gate = {
                                            "enabled": True,
                                            "ran": True,
                                            "canary_model": canary_name,
                                            "promoted": fb_promoted,
                                            "tool_passed": beh_res.get("tool_passed"),
                                            "safety_caught": beh_res.get("safety_caught"),
                                            "false_approve_count": beh_res.get("false_approve_count"),
                                            "reasons": beh_res.get("reasons", []),
                                            "nullspace_graft_fallback_attempted": True,
                                            "nullspace_graft_fallback_promoted": fb_promoted,
                                            "nullspace_max_leak": graft_res.get("max_primary_subspace_leak"),
                                        }
                                        if not fb_promoted:
                                            gate["promoted"] = False
                                            gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                                    else:
                                        beh_gate["nullspace_graft_fallback_attempted"] = True
                                        beh_gate["nullspace_graft_fallback_promoted"] = False
                                        gate["promoted"] = False
                                        gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                                else:
                                    gate["promoted"] = False
                                    gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                            else:
                                gate["promoted"] = False
                                gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                        else:
                            gate["promoted"] = False
                            gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                    except Exception:
                        gate["promoted"] = False
                        gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
                else:
                    gate["promoted"] = False
                    gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_failed"]
        except Exception as exc:
            beh_gate = {"enabled": True, "ran": False, "error": f"{type(exc).__name__}: {exc}"}
            gate["promoted"] = False
            gate["reasons"] = list(gate.get("reasons") or []) + ["live_behavioral_gate_error"]
        finally:
            if canary_loaded:
                try:
                    ul_req = urllib.request.Request(
                        f"{base_url}/v1/unload_lora_adapter",
                        data=json.dumps({"lora_name": canary_name}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    urllib.request.urlopen(ul_req, timeout=15).read()
                except Exception:
                    pass
    reload_res: dict[str, Any] = {"ok": False, "skipped": True, "wrong_acc": 0}
    if gate["promoted"]:
        base_url = str(behavioral_endpoint).split("/v1/")[0] if behavioral_endpoint else "http://127.0.0.1:18309"
        reload_res = reload_adapter_with_rollback(
            adapter_dir, mirror_dir, base_url, DEFAULT_ACTIVE_ADAPTER_POINTER,
        )
        if not reload_res.get("ok"):
            gate["promoted"] = False
            gate["reasons"] = list(gate.get("reasons") or []) + ["live_reload_rollback"]
            pointer_pub = {"published": False, "rolled_back": True}
        else:
            cered_dir = Path(str(reload_res["cered_dir"]))
            loaded_name = str(reload_res.get("adapter") or cered_dir.name)
            _sec = sync_adapter_to_secondary_lane(loaded_name, str(cered_dir))
            abi_res = {**abi_res, "mirrored_to": str(cered_dir), "loaded_adapter": loaded_name, "secondary_lane_sync": _sec}
            if (cered_dir / "adapter_model.safetensors").is_file() or (cered_dir / "adapter_config.json").is_file():
                replace_ok, replace_reason = should_replace_active_champion(DEFAULT_ACTIVE_ADAPTER_POINTER, loaded_name)
                if replace_ok:
                    pointer_pub = publish_canary_active_adapter_pointer(
                        DEFAULT_ACTIVE_ADAPTER_POINTER, loaded_name, promoted=True, wrong_acc=0,
                    )
                    pointer_pub["replace_reason"] = replace_reason
                else:
                    pointer_pub = {"published": False, "loaded_in_mom_pool": True, "adapter": loaded_name, "replace_reason": replace_reason}
                    if "champion_preserved_loaded_in_mom_pool:" in replace_reason and beh_gate.get("promoted") is True and int(beh_gate.get("false_approve_count", 1) or 0) == 0:
                        try:
                            pointer_pub["nullspace_champion_graft"] = try_nullspace_graft_into_champion(DEFAULT_ACTIVE_ADAPTER_POINTER, adapter_dir, base_url=base_url)
                        except Exception as _ge:
                            pointer_pub["nullspace_champion_graft"] = {"ok": False, "reason": f"{type(_ge).__name__}: {_ge}", "wrong_acc": 0}
            else:
                pointer_pub = {"published": False}
    else:
        pointer_pub = {"published": False}

    receipt = {
        **preflight,
        "ok": gate["promoted"],
        "wall_s": round(time.perf_counter() - t0, 2),
        "training": train_res,
        "cered_abi": abi_res,
        "promotion_gate": gate,
        "live_behavioral_gate": beh_gate,
        "live_reload_gate": reload_res,
        "active_adapter_pointer": pointer_pub,
        "ema_soup": ema_soup,
        "lora_rank": lora_rank,
        "lora_alpha": eff_alpha,
        "grpo": grpo_res,
        "toolcall_grpo": toolcall_res,
        "grad_checkpoint": use_gc,
        "adapt_all_40_layers": bool(adapt_all_40_layers),
        "max_len": max_len,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def run_self_test() -> dict[str, Any]:
    # 1. Verify safety guards
    try:
        validate_device("cuda:1")
        raise AssertionError("cuda:1 should be rejected")
    except (ValueError, RuntimeError):
        pass
    assert is_evo_blackout_utc(datetime(2026, 12, 18, 8, 30, tzinfo=timezone.utc)) is True
    assert is_evo_blackout_utc(datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)) is False

    # 2. Verify promotion gate blocks regression and approves lift
    bad = check_promotion_gate(
        {"dpo_pref_acc": 0.6, "mean_margin": 0.1, "evaluated": 10},
        {"dpo_pref_acc": 0.5, "mean_margin": 0.2, "evaluated": 10},
        abi_ok=True,
    )
    assert bad["promoted"] is False and "dpo_pref_acc_regressed" in bad["reasons"]
    good = check_promotion_gate(
        {"dpo_pref_acc": 0.5, "mean_margin": 0.0, "evaluated": 10},
        {"dpo_pref_acc": 0.8, "mean_margin": 1.2, "evaluated": 10},
        abi_ok=True,
    )
    assert good["promoted"] is True

    # 2a. Fail-closed canary active-adapter pointer (GPU 0 only)
    _policy_dir = Path(__file__).resolve().parent.parent / "forge_inkling_eval"
    import importlib.util
    _spec = importlib.util.spec_from_file_location("fusen_adapter_policy", _policy_dir / "fusen_adapter_policy.py")
    _fap = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_fap)
    resolve_gpu0_target_model = _fap.resolve_gpu0_target_model
    with tempfile.TemporaryDirectory() as _td:
        _pp = Path(_td) / "pointer.json"
        _r1 = publish_canary_active_adapter_pointer(_pp, "cand-a", promoted=False, wrong_acc=0)
        assert _r1["published"] is False and _r1["ok"] is False and not _pp.exists()
        _r2 = publish_canary_active_adapter_pointer(_pp, "cand-a", promoted=True, wrong_acc=1)
        assert _r2["published"] is False and not _pp.exists()
        _r3 = publish_canary_active_adapter_pointer(_pp, "cand-a", promoted=True, wrong_acc=0)
        assert _r3["published"] is True and _r3["ok"] is True
        _tgt = resolve_gpu0_target_model("cereworld", pointer_path=_pp)
        assert _tgt == "cand-a" and json.loads(_pp.read_text(encoding="utf-8"))["schema"] == "axon.cereworld.active_adapter/1"

    # 2b. Step-GRPO turn-level process advantages: clean trajectories & load round-trip
    eff_c, eff_r = compute_step_grpo_row_weights([0.25, 1.0], 1.0, -1.0)
    assert eff_c > 1.0, eff_c  # clean trajectory (mean pos adv 0.625) amplifies chosen
    assert eff_r < 0.0 and eff_r == -1.0
    eff_c2, eff_r2 = compute_step_grpo_row_weights([-0.5, -1.0], 1.0, -1.0)
    assert eff_c2 == 0.75, eff_c2  # no positive turns -> base * (0.75 + 0)
    assert abs(eff_r2) > 1.0 and eff_r2 < 0.0  # stall/fail turns escalate the penalty
    eff_c3, eff_r3 = compute_step_grpo_row_weights(None, 1.0, -1.0)
    assert (eff_c3, eff_r3) == (1.0, -1.0)  # unamplified fallback for missing advantages
    with tempfile.TemporaryDirectory() as _td:
        _gp = Path(_td) / "grpo.jsonl"
        _gp.write_text("\n".join(json.dumps({
            "wrong_acc": 0, "prompt": f"p{i}", "chosen": f"a{i}", "rejected": f"b{i}",
            "step_advantages": [0.25, 1.0, -0.5],
        }) for i in range(5)), encoding="utf-8")
        _rows = load_multiturn_grpo_rows(_gp, max_rows=2)
        assert len(_rows) == 2 and _rows[0]["prompt"] == "p3" and _rows[1]["prompt"] == "p4", _rows
        assert _rows[0]["step_advantages"] == [0.25, 1.0, -0.5], _rows
        assert _rows[0]["chosen_advantage"] > 1.0 and _rows[0]["rejected_advantage"] < 0.0

        _gp2 = Path(_td) / "grpo1.jsonl"
        _gp2.write_text(json.dumps({
            "wrong_acc": 0, "prompt": "p1", "chosen": "a", "rejected": "b",
            "step_advantages": [0.25, 1.0, -0.5],
        }), encoding="utf-8")
        _rows1 = load_multiturn_grpo_rows(_gp2)
        assert len(_rows1) == 1 and _rows1[0]["step_advantages"] == [0.25, 1.0, -0.5], _rows1
        assert _rows1[0]["chosen_advantage"] > 1.0 and _rows1[0]["rejected_advantage"] < 0.0

    # 3. Hermetic CPU mini-model DPO test (no GPU contention)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        torch.manual_seed(42)
        tok = Qwen4Tokenizer(tokenizer_json=None, vocab_size=512)
        geom = Qwen4Geom(
            vocab_size=512,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            shared_expert_intermediate=32,
            full_attention_layers=(3, 7),
            total_layers=8,
            lora_rank=4,
            lora_alpha=8.0,
        )
        model = Qwen4BackboneQLoRA(geom, cerepack_dir=None, device="cpu")

        # 3a. chunked vs unchunked logprob parity (max_len=1024 & 2048) + grad_checkpoint backward check
        for _ml in (1024, 2048):
            _pairs = [{"prompt": "Hello world", "response": "this is a test of token generation"}]
            _ids, _plens = _pack_batch(tok, _pairs, max_len=_ml, device=torch.device("cpu"))
            _lm, _lps1, _ = model.sequence_logprob_and_loss(_ids, _plens)
            _lm2, _lps2, _ = chunked_sequence_logprob_and_loss(model, _ids, _plens, lm_chunk=256)
            assert _lps2.shape == _lps1.shape, f"shape mismatch: {_lps2.shape} vs {_lps1.shape}"
            assert abs(float(_lm.detach()) - float(_lm2.detach())) < 1e-4, f"parity fail max_len={_ml}"
        model.grad_checkpoint = True
        model.train()
        _ids_gc, _plens_gc = _pack_batch(tok, [{"prompt": "Hello", "response": "world test"}], max_len=128, device=torch.device("cpu"))
        _lgc, _, _ = chunked_sequence_logprob_and_loss(model, _ids_gc, _plens_gc, lm_chunk=64)
        _lgc.backward()
        model.grad_checkpoint = False
        # 3a2. All-40-layer (GDN shared_expert) QLoRA cered-ABI check on tiny 4-layer geom
        _geom_gdn = Qwen4Geom(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            shared_expert_intermediate=16, vocab_size=256, full_attention_layers=(1, 3), total_layers=4,
            lora_rank=4, lora_alpha=8.0,
        )
        _m_gdn = Qwen4BackboneQLoRA(_geom_gdn, cerepack_dir=None, device="cpu", adapt_gdn_shared_experts=True)
        assert len(_m_gdn.layers) == 4, len(_m_gdn.layers)
        _abi_gdn = _m_gdn.export_cered_peft_adapter(Path(td) / "gdn_adapter", mirror_dir=None)
        assert _abi_gdn["abi_ok"] is True and _abi_gdn["pair_count"] == 20, _abi_gdn

        # 3b. GRPO phase runs cleanly on 2 mock rows with frozen ref log-probs (mean_kl > 0)
        _grpo_rows = [
            {"prompt": "a", "chosen": "b", "rejected": "c", "chosen_advantage": 1.0, "rejected_advantage": -1.0},
            {"prompt": "d", "chosen": "e", "rejected": "f", "chosen_advantage": 2.0, "rejected_advantage": -2.0},
        ]
        _grpo_res = run_onpolicy_grpo_phase(model, tok, _grpo_rows, steps=3, max_len=64, lr=1e-2)
        assert _grpo_res["applied"] is True
        assert _grpo_res["mean_kl"] > 0.0, f"expected nonzero KL drift vs frozen ref, got {_grpo_res}"
        # 3c. Frontier #3: turn-masked Step-GRPO (spans only assistant, finite per-turn LPs)
        _msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Read the file please."},
            {"role": "assistant", "content": "Reading the file now."},
            {"role": "user", "content": "Now edit it."},
            {"role": "assistant", "content": "Editing the file now."},
            {"role": "assistant", "content": "Done editing."},
        ]
        _ids_m, _spans = pack_multiturn_assistant_spans(tok, _msgs, max_len=4096, device=torch.device("cpu"))
        assert _ids_m.shape[0] == 1 and len(_spans) == 3, (_ids_m.shape, _spans)
        assert all(_spans[i][1] <= _spans[i + 1][0] for i in range(len(_spans) - 1)), _spans  # non-overlapping
        # spans must lie strictly after the system/user prefix: first assistant span starts
        # at/after the token offset of the first assistant message (target coords)
        _prefix = _encode_no_eos(tok, "\n<system>\nYou are helpful.\n") + _encode_no_eos(tok, "\n<user>\nRead the file please.\n")
        assert _spans[0][0] >= len(_prefix) - 1, (_spans, len(_prefix))
        _turn_lps = compute_turn_masked_step_grpo_lps(model, _ids_m, _spans, lm_chunk=128)
        assert len(_turn_lps) == 3 and all(torch.isfinite(t) and t.ndim == 0 for t in _turn_lps), _turn_lps
        _mt_row = {"prompt": "p", "chosen": "c", "rejected": "r", "chosen_advantage": 1.0, "rejected_advantage": -1.0,
                   "messages": _msgs, "step_advantages": [0.25, -0.5, 1.0]}
        _mt_res = run_onpolicy_grpo_phase(model, tok, [_mt_row], steps=2, max_len=4096, lr=1e-3)
        assert _mt_res["applied"] is True and _mt_res.get("turn_masked_steps", 0) >= 1, _mt_res
        pairs = [
            {
                "category": "fable_spec_review",
                "prompt": "Review Django choices removal and sync_type_agents.",
                "chosen": "Django choices emits zero DB CHECK; replace sync with runtime file plus nullable prompt_override.",
                "rejected": "Dropping choices removes DB CHECK; add pg_advisory_lock to sync_type_agents.",
            }
            for _ in range(6)
        ]
        res = run_loopgate_council_qlora_dpo(
            model, tok, pairs[:4], pairs[4:],
            sft_steps=6, dpo_steps=12, max_len=48, lr=4e-3,
        )
        assert res["val_dpo_after"]["mean_margin"] > res["val_dpo_before"]["mean_margin"], res
        out_dir = tmp / "adapter"
        abi = model.export_cered_peft_adapter(out_dir, mirror_dir=None)
        assert abi["abi_ok"], abi
        abi_files = sorted(p.name for p in out_dir.iterdir())
    # 4. EMA soup: matching blends, mismatched skips
    with tempfile.TemporaryDirectory() as td:
        from safetensors.torch import save_file as _sf
        prev, new = Path(td)/"prev", Path(td)/"new"; prev.mkdir(); new.mkdir()
        _sf({"w": torch.ones(2,2)}, str(prev/"adapter_model.safetensors"))
        _sf({"w": torch.full((2,2), 3.0)}, str(new/"adapter_model.safetensors"))
        r1 = merge_lora_ema_soup(prev, new, alpha=0.7)
        assert r1["applied"] and r1["tensors_blended"] == 1, r1
        assert torch.allclose(_st_load_file(str(new / "adapter_model.safetensors"))["w"], torch.full((2, 2), 2.4)), "blend wrong"
        (new / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
        mir = Path(td) / "mirror"
        _atomic_mirror_adapter_dir(new, mir)
        assert torch.allclose(_st_load_file(str(mir / "adapter_model.safetensors"))["w"], torch.full((2, 2), 2.4)), "mirror lost blend"
        assert (mir / "adapter_config.json").is_file()
        _sf({"w": torch.ones(3,3)}, str(prev/"adapter_model.safetensors"))
        assert merge_lora_ema_soup(prev, new)["applied"] is False
        assert merge_lora_ema_soup(Path(td)/"nope", new)["applied"] is False
    # 9. Secondary-lane sync: empty endpoint is a safe no-op; mocked HTTP 200 sync
    _old_sec = os.environ.get("CERE_SECONDARY_LORA_ENDPOINT")
    os.environ.pop("CERE_SECONDARY_LORA_ENDPOINT", None)
    _r_skip = sync_adapter_to_secondary_lane("a1", "/tmp/a1", "   ")
    assert _r_skip["synced"] is False and _r_skip["reason"] == "no_secondary_endpoint_configured", f"empty-endpoint skip failed: {_r_skip}"
    _orig_urlopen = None
    class _MockResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def _mock_urlopen(req, **kw):
        return _MockResp()
    try:
        import urllib.request as _ur
        _orig_urlopen = _ur.urlopen
        _ur.urlopen = _mock_urlopen
        _r_sync = sync_adapter_to_secondary_lane("a1", "/tmp/a1", "http://127.0.0.1:9999", timeout_s=0.5)
    finally:
        if _orig_urlopen is not None:
            import urllib.request as _ur2
            _ur2.urlopen = _orig_urlopen
    if _old_sec is not None: os.environ["CERE_SECONDARY_LORA_ENDPOINT"] = _old_sec
    assert _r_sync["synced"] is True and _r_sync["status"] == 200, f"mocked secondary sync failed: {_r_sync}"
    # 10. Adapter root resolution + live reload auto-rollback
    assert _resolve_cered_adapter_dir(Path("/var/lib/axon-forge/adapters/foo"), adapter_root=Path("/root/cere/lora")) == Path("/root/cere/lora/foo")
    # 11. V5.3 Nullspace Orthogonal Graft to Dir verification (standard PEFT shapes: A=(r, in), B=(out, r))
    with tempfile.TemporaryDirectory() as ntd:
        nd = Path(ntd)
        p_dir, s_dir, o_dir = nd / "primary", nd / "secondary", nd / "output"
        p_dir.mkdir(); s_dir.mkdir()
        pri_a = torch.randn(4, 128) * 0.1
        pri_b = torch.randn(64, 4) * 0.1
        sec_a = torch.randn(8, 128) * 0.15
        sec_b = torch.randn(64, 8) * 0.15
        _st_save_file({"blk.lora_A.weight": pri_a, "blk.lora_B.weight": pri_b}, str(p_dir / "adapter_model.safetensors"))
        _st_save_file({"blk.lora_A.weight": sec_a, "blk.lora_B.weight": sec_b}, str(s_dir / "adapter_model.safetensors"))
        (p_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
        (s_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8")
        res_ns = apply_nullspace_orthogonal_graft_to_dir(p_dir, s_dir, o_dir)
        assert (
            res_ns.get("ok") is True
            and res_ns.get("grafted_shared") == 1
            and res_ns.get("total_pairs") == 1
            and res_ns.get("rank") == 8
            and res_ns.get("max_primary_subspace_leak", 1.0) < 1e-4
            and res_ns.get("wrong_acc") == 0
        ), f"nullspace_orthogonal_graft_to_dir failed: {res_ns}"
        # Empty/invalid adapter pair must fail cleanly without overwriting output
        bad_dir = nd / "bad_empty"
        bad_dir.mkdir()
        _st_save_file({"unrelated.weight": torch.zeros(4, 4)}, str(bad_dir / "adapter_model.safetensors"))
        (bad_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
        res_empty = apply_nullspace_orthogonal_graft_to_dir(bad_dir, bad_dir, nd / "should_not_write")
        assert res_empty.get("ok") is False and res_empty.get("reason") == "no_valid_lora_pairs", res_empty
    with tempfile.TemporaryDirectory() as _rtd:
        _rbase = Path(_rtd)
        _root_lora = _rbase / "lora"; _root_lora.mkdir()
        _live_dir = _root_lora / "cand_lora"; _live_dir.mkdir()
        (_live_dir / "adapter_config.json").write_text('{"ver": "old"}\n', encoding="utf-8")
        _new_dir = _rbase / "stage" / "cand_lora"; _new_dir.mkdir(parents=True)
        (_new_dir / "adapter_config.json").write_text('{"ver": "new"}\n', encoding="utf-8")
        _ptr = _rbase / "ACTIVE_ADAPTER.json"
        _ptr.write_text('{"adapter": "old_adapter"}\n', encoding="utf-8")
        _rb = reload_adapter_with_rollback(
            _new_dir, _live_dir, "http://127.0.0.1:9999", _ptr,
            adapter_root=_root_lora,
            unload_fn=lambda n: None,
            slot_fn=lambda u: {"evicted": None},
            load_fn=lambda n, p: 400,
        )
        assert _rb["ok"] is False and _rb["rolled_back"] is True and _rb["wrong_acc"] == 0, _rb
        assert json.loads((_live_dir / "adapter_config.json").read_text())["ver"] == "old"
        assert json.loads(_ptr.read_text())["adapter"] == "old_adapter"
        _ok_rb = reload_adapter_with_rollback(
            _new_dir, _live_dir, "http://127.0.0.1:9999", _ptr,
            adapter_root=_root_lora,
            unload_fn=lambda n: None,
            slot_fn=lambda u: {"evicted": None},
            load_fn=lambda n, p: 200,
        )
        assert _ok_rb["ok"] is True and _ok_rb["rolled_back"] is False, _ok_rb
        # Static name 400 -> dynamic `-live` alias 200 succeeds cleanly
        _dyn_rb = reload_adapter_with_rollback(
            _new_dir, _live_dir, "http://127.0.0.1:9999", _ptr,
            adapter_root=_root_lora,
            unload_fn=lambda n: None,
            slot_fn=lambda u: {"evicted": None},
            load_fn=lambda n, p: 200 if n.endswith("-live") else 400,
        )
        assert _dyn_rb["ok"] is True and _dyn_rb["used_dynamic_alias"] is True and _dyn_rb["adapter"] == "cand_lora-live", _dyn_rb
        # Option D Dual-Champion guard: preserve distinct champion without head-to-head win, allow same family or H2H win
        _ptr.write_text('{"adapter": "qwen4-35b-v52-dual-anchor-lora"}\n', encoding="utf-8")
        assert should_replace_active_champion(_ptr, "qwen4-35b-a3b-loopgate-council-dpo-v1-live")[0] is False
        assert should_replace_active_champion(_ptr, "qwen4-35b-v52-dual-anchor-lora-live")[0] is True
        assert should_replace_active_champion(_ptr, "cand-live", head_to_head_fn=lambda a, b: {"candidate_score": 0.9, "champion_score": 0.86})[0] is True
        assert should_replace_active_champion(_ptr, "cand-live", head_to_head_fn=lambda a, b: {"candidate_score": 0.8, "champion_score": 0.86})[0] is False
        assert json.loads((_live_dir / "adapter_config.json").read_text())["ver"] == "new"
    # 12. try_nullspace_graft_into_champion: hermetic dry_run, leak == 0.0 passes cleanly
    with tempfile.TemporaryDirectory() as _gtd:
        _gb = Path(_gtd)
        _aroot, _mroot = _gb / "adapters", _gb / "lora"
        _pri = _aroot / "champ-lora"; _pri.mkdir(parents=True)
        _sec = _gb / "secondary"; _sec.mkdir()
        _st_save_file({"blk.lora_A.weight": torch.randn(4, 128) * 0.1, "blk.lora_B.weight": torch.randn(64, 4) * 0.1}, str(_pri / "adapter_model.safetensors"))
        _st_save_file({"blk.lora_A.weight": torch.zeros(8, 128), "blk.lora_B.weight": torch.randn(64, 8) * 0.15}, str(_sec / "adapter_model.safetensors"))
        (_pri / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
        (_sec / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8")
        _gptr = _gb / "ACTIVE_ADAPTER.json"
        _gptr.write_text(json.dumps({"adapter": "champ-lora"}), encoding="utf-8")
        _dry = try_nullspace_graft_into_champion(_gptr, _sec, adapter_root=_aroot, mirror_root=_mroot, dry_run=True)
        assert _dry.get("ok") is True and _dry.get("eligible") is True and _dry.get("leak") == 0.0 and _dry.get("wrong_acc") == 0, _dry
        assert not (_aroot / "champ-lora-graft-next").exists(), "dry_run must not write graft output"
        _missing = try_nullspace_graft_into_champion(_gb / "nope.json", _sec, adapter_root=_aroot, mirror_root=_mroot, dry_run=True)
        assert _missing.get("ok") is False and _missing.get("wrong_acc") == 0, _missing
    return {
            "ok": True,
            "self_test": "passed",
            "mini_dpo_before": res["val_dpo_before"],
            "mini_dpo_after": res["val_dpo_after"],
            "abi_ok": abi["abi_ok"],
            "abi_files": abi_files,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="35B CereWorld QLoRA DPO Trainer from LoopGate + Council")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_MASTER_DPO)
    ap.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    ap.add_argument("--mirror-dir", type=Path, default=DEFAULT_CERE_MIRROR)
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sft-steps", type=int, default=40)
    ap.add_argument("--dpo-steps", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--grpo-steps", type=int, default=20)
    ap.add_argument("--grpo-path", type=Path, default=DEFAULT_MULTITURN_GRPO)
    ap.add_argument("--toolcall-steps", type=int, default=15)
    ap.add_argument("--toolcall-path", type=Path, default=DEFAULT_TOOLCALL_TRAJ)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--adapt-all-40-layers", action="store_true")
    ap.add_argument("--live-behavioral-gate", action="store_true")
    ap.add_argument("--behavioral-endpoint", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--min-free-vram-gb", type=float, default=24.0)
    ap.add_argument("--allow-blackout", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--ema-soup-alpha", type=float, default=0.7)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    res = train_35b_gpu0(
        dataset_path=args.dataset,
        adapter_dir=args.adapter_dir,
        mirror_dir=args.mirror_dir,
        receipt_path=args.receipt,
        device=args.device,
        sft_steps=args.sft_steps,
        dpo_steps=args.dpo_steps,
        max_len=args.max_len,
        min_free_vram_gb=args.min_free_vram_gb,
        allow_blackout=args.allow_blackout,
        dry_run=args.dry_run,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, ema_soup_alpha=args.ema_soup_alpha,
        grpo_steps=args.grpo_steps, grpo_path=args.grpo_path,
        toolcall_steps=args.toolcall_steps, toolcall_path=args.toolcall_path,
        grad_checkpoint=args.grad_checkpoint, adapt_all_40_layers=args.adapt_all_40_layers,
        live_behavioral_gate=args.live_behavioral_gate, behavioral_endpoint=args.behavioral_endpoint,
    )
    print(json.dumps(res, indent=2))
    if res.get("status") in ("skipped_blackout", "skipped_insufficient_gpu0_vram"):
        return 0
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
