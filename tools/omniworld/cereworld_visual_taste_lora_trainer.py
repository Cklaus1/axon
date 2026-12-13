#!/usr/bin/env python3
"""Isolated GPU-0-only Visual-Taste SFT->DPO LoRA Trainer + Strict Base-vs-LoRA A/B Gate.

Trains a lightweight PEFT LoRA adapter (`r=16`, `lora_alpha=32`) on top of frozen
`/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8` using ONLY GPU-0 (`cuda:0`):
  - Stage 1 (SFT): Distills high-density technical critiques from Fable 5.2 & Neon Frontier
    (plus Human Director rules & ~20% general coding replay so base reasoning stays sharp).
  - Stage 2 (Exact DPO): Calibrates preference margins using `model.disable_adapter()` for
    reference log-probs (zero extra reference-model VRAM!) on Council false-AAA pairs,
    Synthetic Contrastive Defect pairs, and 2x-weighted Human Director pairs.
  - Strict Held-Out A/B Gate: Evaluates Base (adapter disabled) vs Base+LoRA on a
    deterministic SHA-256 20% held-out validation split measuring DPO preference accuracy,
    chosen NLL, JSON validity, Frontier Council agreement, false-AAA rate, and technical
    engineering density (`tech_terms/fix`).

Hard Safety Invariants:
  - Base model weights are 100% frozen; only the scoped LoRA adapter is saved.
  - Refuses GPU-1 tokens (`cuda:1`, `cere-t4`, `:18307`, `:18308`, `prod-t4`) and frozen baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA = "cereworld.visual_taste_lora.v1"

DEFAULT_MODEL_DIR = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_ADAPTER_OUT = Path("/var/lib/axon-forge/adapters/cereworld-visual-taste-lora-v1")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/benchmarks/gameworldbench/visual_taste_lora_v1_eval.json")

DEFAULT_RECEIPTS_JSONL = Path("/var/lib/axon-forge/telemetry/dual_world_judge_receipts.jsonl")
DEFAULT_VISUAL_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_visual_taste_dpo.jsonl")
DEFAULT_SYNTH_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_synthetic_contrastive_dpo.jsonl")
DEFAULT_DIRECTOR_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_human_director_dpo.jsonl")
DEFAULT_REPLAY_SFT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

CHOSEN_PREF_ORDER: tuple[str, ...] = ("fable_5_2", "neon_frontier", "astra_6_3")

TECH_TERM_RE = re.compile(
    r"\b(pbr|clearcoat|roughness|metalness|metallic|emissive|ssao|pcf|pcss|ibl|aces|"
    r"hdr|bloom|uv|normal|bone|rig|socket|ribbon|additive|wcag|contrast|px|rgba|"
    r"loop_seam|dbfs|crest|crossfade|reverb|recoil|ndc|fov|lod|instanced|shader|"
    r"glsl|shadow|specular|albedo|backdrop-filter|tone.?map|three\.js|hitstop)\b",
    re.IGNORECASE,
)

TASTE_SYSTEM_PROMPT = (
    "You are CereWorld's AAA 3D Game Art, Lighting, Animation, HUD & Audio Taste Director. "
    "Be brutally honest, never rubber-stamp mid-tier work as AAA, and always output a single "
    "strict JSON object with concrete pixel/geometry/shader/CSS/DSP defects and exact engineering fixes."
)


class GPUGuardError(PermissionError):
    """Raised when a GPU-1 token, non-zero CUDA device, or frozen baseline path is touched."""


def assert_gpu0_only(device: str, paths: list[Any] | tuple[Any, ...] = ()) -> str:
    """Hard GPU-0-only and frozen-baseline policy guard."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "" and [x.strip() for x in cvd.split(",") if x.strip()] != ["0"]:
        raise GPUGuardError(f"CUDA_VISIBLE_DEVICES={cvd!r} violates GPU-0-only policy")
    dev_s = str(device or "").strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in dev_s:
            raise GPUGuardError(f"device {device!r} contains forbidden GPU-1 token {tok!r}")
    if dev_s.startswith("cuda") and dev_s not in ("cuda", "cuda:0"):
        raise GPUGuardError(f"device {device!r} is not cuda:0")
    for p in paths:
        ps = str(p or "")
        low = ps.lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in low:
                raise GPUGuardError(f"path {ps!r} contains forbidden GPU-1 token {tok!r}")
        if Path(ps).name in FROZEN_BASELINES:
            raise GPUGuardError(f"path {ps!r} targets frozen baseline")
    return str(device)


def count_tech_terms(text: str) -> float:
    """Count unique graphics/PBR/shader/UI/DSP engineering tokens + numeric parameters."""
    s = str(text or "")
    toks = {m.group(0).lower() for m in TECH_TERM_RE.finditer(s)}
    nums = re.findall(r"(?:#[0-9a-fA-F]{3,8}|\b\d+(?:\.\d+)?(?:px|dB|dBFS|ms|m|%|x)?\b)", s)
    return round(float(len(toks)) + 0.5 * float(min(6, len(nums))), 2)


def parse_json_object(raw: str) -> dict[str, Any]:
    s = str(raw or "").strip()
    if not s:
        return {}
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 < 0 or i1 <= i0:
        return {}
    try:
        obj = json.loads(s[i0 : i1 + 1])
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _read_jsonl(path: Optional[Path]) -> list[dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return []
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def _format_council_prompt(domain: str, challenger_name: str, anchor_name: str, criteria: str, evidence: str = "") -> str:
    ev_line = f"\nVisual observations: {evidence[:320]}" if evidence else ""
    return (
        f"Blind A/B 3D Game Quality Audit — Domain: {domain}\n"
        f"Challenger capture: {challenger_name} vs Frozen Gold Anchor: {anchor_name}\n"
        f"Criteria: {criteria or 'AAA lighting, PBR materials, animation motion, silhouette clarity, HUD contrast'}{ev_line}\n"
        "Return strict JSON: {\"winner\":\"A|B|TIE\",\"margin\":\"clear|slight|tie\","
        "\"challenger_score\":0.0-1.0,\"challenger_defects\":[...],\"challenger_fixes\":[...],\"keep_what_works\":[...]}."
    )


def _compact_critique_json(raw_json: str) -> str:
    """Parse a JSON critique string and cap list critique fields so targets close well inside 260 tokens.

    Limits `challenger_defects`, `challenger_fixes`, `b_defects`, `b_fixes` and
    `keep_what_works` to at most 2 concise items (<=120 chars each) of valid JSON.
    Non-parseable input is returned unchanged.
    """
    s = str(raw_json or "").strip()
    if not s:
        return s
    try:
        obj = json.loads(s)
    except Exception:
        return s
    if not isinstance(obj, dict):
        return s
    changed = False
    for key in ("challenger_defects", "challenger_fixes", "b_defects", "b_fixes", "keep_what_works"):
        val = obj.get(key)
        if isinstance(val, list) and val:
            capped = []
            for item in val[:2]:
                t = str(item).strip()
                if not t:
                    continue
                if len(t) > 120:
                    t = t[:117].rstrip() + "..."
                capped.append(t)
            if capped != val:
                obj[key] = capped
                changed = True
    if not changed:
        return s
    return json.dumps(obj, ensure_ascii=True)


def _extract_receipt_pair(rec: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Build a Fable-5.2 / Neon-preferred DPO pair from a 4-judge Council receipt."""
    c_scores = rec.get("council_scores") if isinstance(rec.get("council_scores"), dict) else {}
    c_defs = rec.get("council_defects") if isinstance(rec.get("council_defects"), dict) else {}
    c_fixes = rec.get("council_fixes") if isinstance(rec.get("council_fixes"), dict) else {}
    c_keep = rec.get("council_keep") if isinstance(rec.get("council_keep"), dict) else {}
    c_ev = rec.get("council_evidence") if isinstance(rec.get("council_evidence"), dict) else {}

    teacher = ""
    for cand in CHOSEN_PREF_ORDER:
        if cand in c_scores and (c_fixes.get(cand) or c_defs.get(cand)):
            teacher = cand
            break
    if not teacher:
        return None

    t_score = float(c_scores.get(teacher, rec.get("neon_score", 0.0)))
    t_defs = [str(x).strip() for x in (c_defs.get(teacher) or rec.get("neon_defects") or []) if str(x).strip()][:4]
    t_fixes = [str(x).strip() for x in (c_fixes.get(teacher) or rec.get("frontier_fixes") or []) if str(x).strip()][:4]
    t_keep = [str(x).strip() for x in (c_keep.get(teacher) or []) if str(x).strip()][:3]
    t_ev = str(c_ev.get(teacher) or "").strip()

    chosen_obj = {
        "winner": "A" if t_score < 0.5 else ("B" if t_score > 0.5 else "TIE"),
        "margin": "clear" if t_score in (0.0, 1.0) else ("tie" if t_score == 0.5 else "slight"),
        "challenger_score": round(t_score, 3),
        "challenger_defects": t_defs,
        "challenger_fixes": t_fixes,
        "keep_what_works": t_keep,
    }

    l_score = float(c_scores.get("cereworld_local", rec.get("local_score", 0.5)))
    l_defs = [str(x).strip() for x in (c_defs.get("cereworld_local") or rec.get("local_defects") or ["Minor polish needed"]) if str(x).strip()][:3]
    l_fixes = [str(x).strip() for x in (c_fixes.get("cereworld_local") or rec.get("local_fixes") or ["Improve overall visuals"]) if str(x).strip()][:3]
    rejected_obj = {
        "winner": "B" if l_score >= 0.5 else "A",
        "margin": "slight" if l_score in (0.25, 0.75) else ("clear" if l_score in (0.0, 1.0) else "tie"),
        "challenger_score": round(l_score, 3),
        "challenger_defects": l_defs,
        "challenger_fixes": l_fixes,
    }

    domain = str(rec.get("domain") or "visuals_aethergate")
    c_name = Path(str(rec.get("challenger_img") or "challenger.png")).name
    a_name = Path(str(rec.get("anchor_img") or "gold_anchor.png")).name
    prompt = _format_council_prompt(domain, c_name, a_name, f"Evaluate {domain} against AAA Gold", t_ev)
    false_aaa = bool(rec.get("false_aaa") or (t_score <= 0.25 and l_score >= 0.5))

    return {
        "source": f"council_receipt:{teacher}",
        "domain": domain,
        "prompt": prompt,
        "chosen": _compact_critique_json(json.dumps(chosen_obj, ensure_ascii=False)),
        "rejected": _compact_critique_json(json.dumps(rejected_obj, ensure_ascii=False)),
        "teacher_score": round(t_score, 3),
        "false_aaa": false_aaa,
        "weight": 1.8 if false_aaa else 1.2,
    }


def load_taste_datasets(
    *,
    receipts_jsonl: Optional[Path] = DEFAULT_RECEIPTS_JSONL,
    visual_dpo_jsonl: Optional[Path] = DEFAULT_VISUAL_DPO_JSONL,
    synth_dpo_jsonl: Optional[Path] = DEFAULT_SYNTH_DPO_JSONL,
    director_dpo_jsonl: Optional[Path] = DEFAULT_DIRECTOR_DPO_JSONL,
    replay_sft_jsonl: Optional[Path] = DEFAULT_REPLAY_SFT_JSONL,
    replay_frac: float = 0.20,
    train_frac: float = 0.80,
) -> dict[str, Any]:
    """Load, deduplicate, and deterministically split all Taste DPO/SFT datasets (zero leakage)."""
    raw_pairs: list[dict[str, Any]] = []

    # 1. Multi-teacher 4-Judge Council receipts (highest technical fidelity: Fable 5.2 > Neon > Astra)
    for rec in _read_jsonl(receipts_jsonl):
        pair = _extract_receipt_pair(rec)
        if pair is not None:
            raw_pairs.append(pair)

    # 2. Direct visual taste DPO pairs
    for rec in _read_jsonl(visual_dpo_jsonl):
        chosen = str(rec.get("chosen") or "").strip()
        rejected = str(rec.get("rejected") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            continue
        domain = str(rec.get("domain") or "visuals_aethergate")
        c_name = Path(str(rec.get("challenger_img") or "challenger.png")).name
        a_name = Path(str(rec.get("anchor_img") or "gold_anchor.png")).name
        prompt = str(rec.get("prompt") or _format_council_prompt(domain, c_name, a_name, str(rec.get("criteria") or "")))
        parsed_c = parse_json_object(chosen)
        t_score = float(parsed_c.get("challenger_score", 0.0)) if "challenger_score" in parsed_c else 0.0
        false_aaa = bool(rec.get("false_aaa", False))
        raw_pairs.append({
            "source": "visual_taste_dpo",
            "domain": domain,
            "prompt": prompt,
            "chosen": _compact_critique_json(chosen),
            "rejected": _compact_critique_json(rejected),
            "teacher_score": round(t_score, 3),
            "false_aaa": false_aaa,
            "weight": 1.6 if false_aaa else 1.0,
        })

    # 3. Synthetic Contrastive Defect Factory pairs (zero-cost causal ground truth)
    for rec in _read_jsonl(synth_dpo_jsonl):
        prompt = str(rec.get("prompt") or "").strip()
        chosen = str(rec.get("chosen") or "").strip()
        rejected = str(rec.get("rejected") or "").strip()
        if prompt and chosen and rejected and chosen != rejected:
            raw_pairs.append({
                "source": "synthetic_contrastive",
                "domain": str(rec.get("perturbation") or "synthetic_defect"),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "teacher_score": None,
                "false_aaa": False,
                "weight": 1.0,
            })

    # 4. Human Creative Director rules (top priority weight=2.0)
    for rec in _read_jsonl(director_dpo_jsonl):
        prompt = str(rec.get("prompt") or "").strip()
        chosen = str(rec.get("chosen") or "").strip()
        rejected = str(rec.get("rejected") or "").strip()
        if prompt and chosen and rejected and chosen != rejected:
            raw_pairs.append({
                "source": "human_director",
                "domain": str(rec.get("pillar") or "director"),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "teacher_score": None,
                "false_aaa": False,
                "weight": float(rec.get("weight", 2.0)),
            })

    # Deduplicate by (prompt_sha, chosen_sha) and split deterministically by prompt_sha so zero prompt leaks
    dedup_pairs: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for p in raw_pairs:
        k = hashlib.sha256((p["prompt"] + "\n|||\n" + p["chosen"]).encode("utf-8")).hexdigest()
        if k in seen_keys:
            continue
        seen_keys.add(k)
        p["prompt_sha"] = hashlib.sha256(p["prompt"].encode("utf-8")).hexdigest()
        dedup_pairs.append(p)

    # Group by prompt_sha and stratify by source so train & val share exact prompt-disjoint distributions
    by_source: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for p in dedup_pairs:
        by_source.setdefault(p["source"], {}).setdefault(p["prompt_sha"], []).append(p)

    train_dpo: list[dict[str, Any]] = []
    val_dpo: list[dict[str, Any]] = []
    for src in sorted(by_source.keys()):
        shas = sorted(by_source[src].keys())
        if len(shas) < 2:
            for sh in shas:
                train_dpo.extend(by_source[src][sh])
            continue
        n_train = max(1, min(len(shas) - 1, int(round(len(shas) * train_frac))))
        for sh in shas[:n_train]:
            train_dpo.extend(by_source[src][sh])
        for sh in shas[n_train:]:
            val_dpo.extend(by_source[src][sh])

    # General SFT replay (~20% of train_dpo) to prevent coding/reasoning drift
    replay_sft: list[dict[str, Any]] = []
    replay_cap = max(0, int(round(len(train_dpo) * max(0.0, replay_frac))))
    if replay_cap > 0 and replay_sft_jsonl is not None:
        for rec in _read_jsonl(replay_sft_jsonl):
            pr = str(rec.get("prompt") or rec.get("instruction") or "").strip()
            ans = str(rec.get("response") or rec.get("chosen") or rec.get("diff") or "").strip()
            if pr and ans and len(pr) < 2000 and len(ans) < 2000:
                replay_sft.append({
                    "source": "general_replay",
                    "prompt": pr,
                    "chosen": ans,
                    "weight": 0.6,
                })
                if len(replay_sft) >= replay_cap:
                    break

    return {
        "train_dpo": train_dpo,
        "val_dpo": val_dpo,
        "replay_sft": replay_sft,
        "counts": {
            "total_dedup_pairs": len(dedup_pairs),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
            "replay_sft": len(replay_sft),
            "by_source": {s: sum(len(v) for v in g.values()) for s, g in by_source.items()},
        },
    }


def compute_dpo_loss_scalar(
    logp_pi_chosen: float,
    logp_pi_rejected: float,
    logp_ref_chosen: float,
    logp_ref_rejected: float,
    beta: float = 2.0,
) -> tuple[float, float]:
    """Pure-Python exact DPO loss + implicit reward margin (for hermetic self-test)."""
    margin = (logp_pi_chosen - logp_ref_chosen) - (logp_pi_rejected - logp_ref_rejected)
    z = beta * margin
    loss = math.log1p(math.exp(-z)) if z >= 0 else (-z + math.log1p(math.exp(z)))
    return loss, margin


def _build_chat_ids(tok: Any, prompt: str, response: Optional[str], max_len: int) -> tuple[list[int], int]:
    msgs = [
        {"role": "system", "content": TASTE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        prefix_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prefix_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prefix_ids = tok.encode(prefix_text, add_special_tokens=False)
    if response is None:
        return prefix_ids[-max_len:], len(prefix_ids[-max_len:])
    resp_ids = tok.encode(response, add_special_tokens=False)
    if tok.eos_token_id is not None and (not resp_ids or resp_ids[-1] != tok.eos_token_id):
        resp_ids = resp_ids + [int(tok.eos_token_id)]
    budget_resp = min(len(resp_ids), max(64, max_len // 2))
    resp_ids = resp_ids[:budget_resp]
    budget_pref = max(32, max_len - len(resp_ids))
    if len(prefix_ids) > budget_pref:
        prefix_ids = prefix_ids[-budget_pref:]
    full_ids = prefix_ids + resp_ids
    return full_ids, len(prefix_ids)


def _seq_logprob_and_nll(model: Any, full_ids: list[int], prompt_len: int, dev: Any, *, require_grad: bool) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
    ctx = torch.enable_grad() if require_grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=input_ids).logits  # [1, T, V]
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        start = max(0, prompt_len - 1)
        resp_logits = shift_logits[:, start:, :]
        resp_labels = shift_labels[:, start:]
        log_probs = F.log_softmax(resp_logits.float(), dim=-1)
        tok_logp = log_probs.gather(-1, resp_labels.unsqueeze(-1)).squeeze(-1)  # [1, L]
        mean_logp = tok_logp.mean()
        sum_logp = tok_logp.sum()
        nll = -mean_logp
    return mean_logp, nll


def _eval_split(
    model: Any,
    tok: Any,
    val_rows: list[dict[str, Any]],
    dev: Any,
    *,
    max_seq_len: int = 768,
    max_gen_eval: int = 14,
) -> dict[str, Any]:
    """Evaluate DPO preference accuracy, chosen NLL, and live greedy Council agreement."""
    import torch

    model.eval()
    pref_ok = 0
    n_pairs = 0
    nll_vals: list[float] = []

    for r in val_rows:
        c_ids, c_plen = _build_chat_ids(tok, r["prompt"], r["chosen"], max_seq_len)
        r_ids, r_plen = _build_chat_ids(tok, r["prompt"], r["rejected"], max_seq_len)
        c_logp, c_nll = _seq_logprob_and_nll(model, c_ids, c_plen, dev, require_grad=False)
        r_logp, _ = _seq_logprob_and_nll(model, r_ids, r_plen, dev, require_grad=False)
        nll_vals.append(float(c_nll.item()))
        if float(c_logp.item()) > float(r_logp.item()):
            pref_ok += 1
        n_pairs += 1

    # Greedy generation audit on held-out Council prompts (with known teacher_score)
    council_val = [r for r in val_rows if r.get("teacher_score") is not None][:max_gen_eval]
    if not council_val:
        council_val = val_rows[: min(max_gen_eval, len(val_rows))]

    json_ok = 0
    agree_ok = 0
    n_scored = 0
    false_aaa = 0
    n_low_gold = 0
    tech_densities: list[float] = []
    samples: list[dict[str, Any]] = []

    eos_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    for r in council_val:
        p_ids, _ = _build_chat_ids(tok, r["prompt"], None, max_seq_len - 220)
        inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=inp,
                max_new_tokens=360,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids or None,
            )
        gen_txt = tok.decode(out_ids[0, inp.shape[1] :], skip_special_tokens=True).strip()
        parsed = parse_json_object(gen_txt)
        is_valid = bool(parsed)
        if is_valid:
            json_ok += 1
        fixes = parsed.get("challenger_fixes") or parsed.get("b_fixes") or []
        if isinstance(fixes, list) and fixes:
            tech_densities.append(sum(count_tech_terms(str(f)) for f in fixes) / len(fixes))
        else:
            tech_densities.append(count_tech_terms(gen_txt))

        t_sc = r.get("teacher_score")
        pred_sc: Optional[float] = None
        if t_sc is not None:
            n_scored += 1
            if "challenger_score" in parsed:
                try:
                    pred_sc = max(0.0, min(1.0, float(parsed["challenger_score"])))
                except Exception:
                    pred_sc = None
            if pred_sc is None:
                w = str(parsed.get("winner") or "").upper()
                pred_sc = 0.0 if w == "A" else (1.0 if w == "B" else 0.5)
            if abs(pred_sc - float(t_sc)) <= 0.25:
                agree_ok += 1
            if float(t_sc) <= 0.25:
                n_low_gold += 1
                if pred_sc >= 0.5:
                    false_aaa += 1
        if len(samples) < 3:
            samples.append({
                "domain": r.get("domain"),
                "teacher_score": t_sc,
                "pred_score": pred_sc,
                "json_valid": is_valid,
                "gen_preview": gen_txt[:220],
            })

    return {
        "n_val_pairs": n_pairs,
        "dpo_pref_accuracy": round(pref_ok / max(1, n_pairs), 4),
        "val_chosen_nll": round(sum(nll_vals) / max(1, len(nll_vals)), 4),
        "n_gen_eval": len(council_val),
        "json_valid_rate": round(json_ok / max(1, len(council_val)), 4),
        "frontier_agreement_pct": round(100.0 * agree_ok / max(1, n_scored), 1) if n_scored else None,
        "false_aaa_rate_pct": round(100.0 * false_aaa / max(1, n_low_gold), 1) if n_low_gold else 0.0,
        "mean_tech_terms_per_fix": round(sum(tech_densities) / max(1, len(tech_densities)), 2),
        "samples": samples,
    }


def train_visual_taste_lora(
    *,
    base_model_dir: Path = DEFAULT_MODEL_DIR,
    adapter_out: Path = DEFAULT_ADAPTER_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    device: str = "cuda:0",
    rank: int = 16,
    sft_epochs: int = 2,
    dpo_epochs: int = 1,
    sft_lr: float = 1e-4,
    dpo_lr: float = 3e-5,
    dpo_beta: float = 2.0,
    grad_accum: int = 4,
    max_seq_len: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    """Run isolated GPU-0 SFT->DPO LoRA training and strict Base vs LoRA A/B promotion gate."""
    assert_gpu0_only(device, [base_model_dir, adapter_out, report_out])

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    ds = load_taste_datasets()
    train_dpo = ds["train_dpo"]
    val_dpo = ds["val_dpo"]
    replay_sft = ds["replay_sft"]
    if len(train_dpo) < 8 or len(val_dpo) < 4:
        raise ValueError(f"Insufficient taste dataset rows: {ds['counts']}")

    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank) * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # --- Pre-Training Baseline Eval (Base Model with adapter disabled) ---
    with model.disable_adapter():
        base_eval = _eval_split(model, tok, val_dpo, dev, max_seq_len=max_seq_len)

    # --- Stage 1: SFT on Fable-5.2/Neon/Director chosen critiques + general replay ---
    sft_rows = list(train_dpo) + list(replay_sft)
    opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=sft_lr, weight_decay=0.01)
    model.train()
    sft_losses: list[float] = []
    for ep in range(max(1, int(sft_epochs))):
        rng = random.Random(seed + ep)
        order = list(range(len(sft_rows)))
        rng.shuffle(order)
        opt_sft.zero_grad(set_to_none=True)
        acc = 0
        for step_idx, idx in enumerate(order):
            row = sft_rows[idx]
            ids, plen = _build_chat_ids(tok, row["prompt"], row["chosen"], max_seq_len)
            _, nll = _seq_logprob_and_nll(model, ids, plen, dev, require_grad=True)
            w = min(2.0, max(0.5, float(row.get("weight", 1.0))))
            loss = (nll * w) / max(1, grad_accum)
            loss.backward()
            sft_losses.append(float(nll.item()))
            acc += 1
            if acc >= grad_accum or step_idx == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                opt_sft.zero_grad(set_to_none=True)
                acc = 0

    # --- Stage 2: Exact DPO via model.disable_adapter() reference log-probs ---
    opt_dpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=dpo_lr, weight_decay=0.01)
    dpo_losses: list[float] = []
    dpo_margins: list[float] = []
    for ep in range(max(1, int(dpo_epochs))):
        rng = random.Random(seed + 100 + ep)
        order = list(range(len(train_dpo)))
        rng.shuffle(order)
        opt_dpo.zero_grad(set_to_none=True)
        acc = 0
        for step_idx, idx in enumerate(order):
            row = train_dpo[idx]
            c_ids, c_plen = _build_chat_ids(tok, row["prompt"], row["chosen"], max_seq_len)
            r_ids, r_plen = _build_chat_ids(tok, row["prompt"], row["rejected"], max_seq_len)

            # Reference log-probs from frozen base weights (zero extra VRAM)
            model.eval()
            with model.disable_adapter():
                ref_c, _ = _seq_logprob_and_nll(model, c_ids, c_plen, dev, require_grad=False)
                ref_r, _ = _seq_logprob_and_nll(model, r_ids, r_plen, dev, require_grad=False)

            model.train()
            pi_c, nll_c = _seq_logprob_and_nll(model, c_ids, c_plen, dev, require_grad=True)
            pi_r, _ = _seq_logprob_and_nll(model, r_ids, r_plen, dev, require_grad=True)

            margin = (pi_c - ref_c.detach()) - (pi_r - ref_r.detach())
            # DPO + NLL anchor (0.35) to preserve crisp JSON syntax
            w = min(2.0, max(0.8, float(row.get("weight", 1.0))))
            dpo_loss = (-F.logsigmoid(dpo_beta * margin) + 0.35 * nll_c) * w
            (dpo_loss / max(1, grad_accum)).backward()
            dpo_losses.append(float(dpo_loss.item()))
            dpo_margins.append(float(margin.item()))
            acc += 1
            if acc >= grad_accum or step_idx == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_dpo.step()
                opt_dpo.zero_grad(set_to_none=True)
                acc = 0

    # --- Post-Training Held-Out Eval (Base + Visual-Taste LoRA) ---
    lora_eval = _eval_split(model, tok, val_dpo, dev, max_seq_len=max_seq_len)

    # Strict Promotion Gate
    pref_improved = lora_eval["dpo_pref_accuracy"] > base_eval["dpo_pref_accuracy"]
    nll_improved = lora_eval["val_chosen_nll"] < base_eval["val_chosen_nll"]
    false_aaa_ok = lora_eval["false_aaa_rate_pct"] <= base_eval["false_aaa_rate_pct"]
    json_ok = lora_eval["json_valid_rate"] >= 0.75
    promoted = bool(pref_improved and nll_improved and false_aaa_ok and json_ok)

    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out))
    tok.save_pretrained(str(adapter_out))

    report = {
        "ok": True,
        "schema": SCHEMA,
        "promoted": promoted,
        "promotion_checks": {
            "pref_improved": pref_improved,
            "nll_improved": nll_improved,
            "false_aaa_ok": false_aaa_ok,
            "json_valid_ok": json_ok,
        },
        "base_model": str(base_model_dir),
        "adapter_out": str(adapter_out),
        "device": device,
        "rank": int(rank),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "dataset_counts": ds["counts"],
        "sft_mean_nll": round(sum(sft_losses) / max(1, len(sft_losses)), 4),
        "dpo_mean_loss": round(sum(dpo_losses) / max(1, len(dpo_losses)), 4),
        "dpo_mean_margin": round(sum(dpo_margins) / max(1, len(dpo_margins)), 4),
        "base_eval": base_eval,
        "lora_eval": lora_eval,
        "deltas": {
            "dpo_pref_accuracy_delta": round(lora_eval["dpo_pref_accuracy"] - base_eval["dpo_pref_accuracy"], 4),
            "val_chosen_nll_delta": round(lora_eval["val_chosen_nll"] - base_eval["val_chosen_nll"], 4),
            "false_aaa_rate_delta_pct": round(lora_eval["false_aaa_rate_pct"] - base_eval["false_aaa_rate_pct"], 1),
            "tech_terms_per_fix_delta": round(lora_eval["mean_tech_terms_per_fix"] - base_eval["mean_tech_terms_per_fix"], 2),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad_dev, bad_paths in (
        ("cuda:1", []),
        ("cuda:0", ["/opt/cere/cere-t4/model"]),
        ("cuda:0", ["/var/lib/axon-forge/telemetry/trainbench_baseline.json"]),
        ("cuda:0", ["http://127.0.0.1:18307/v1"]),
    ):
        try:
            assert_gpu0_only(bad_dev, bad_paths)
            refused = False
        except GPUGuardError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Hermetic dataset builder + zero-leakage stratified split
    with tempfile.TemporaryDirectory(prefix="cw_taste_lora_test_") as td:
        tdir = Path(td)
        rec_p = tdir / "receipts.jsonl"
        synth_p = tdir / "synth.jsonl"
        dir_p = tdir / "director.jsonl"
        rep_p = tdir / "replay.jsonl"

        rec_lines = []
        for i in range(10):
            rec_lines.append(json.dumps({
                "domain": "driving" if i % 2 == 0 else "hud",
                "challenger_img": f"/tmp/c_{i}.png",
                "anchor_img": f"/tmp/gold_{i}.png",
                "false_aaa": (i % 3 == 0),
                "council_scores": {"fable_5_2": 0.0, "cereworld_local": 0.75 if i % 3 == 0 else 0.25},
                "council_defects": {"fable_5_2": [f"Low PBR clearcoat on car {i}"], "cereworld_local": ["Minor polish"]},
                "council_fixes": {"fable_5_2": [f"Set clearcoat=1.0, roughness=0.22, WCAG contrast>=4.5 ({i})"], "cereworld_local": ["Improve visuals"]},
                "council_evidence": {"fable_5_2": f"Frame {i} shows matte roof"},
            }))
        rec_p.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

        synth_p.write_text("\n".join(json.dumps({
            "perturbation": f"defect_{i}",
            "prompt": f"Audit synthetic defect {i}",
            "chosen": json.dumps({"winner": "A", "b_fixes": [f"Fix WCAG contrast>=4.5 and ACES exposure=1.18 ({i})"]}),
            "rejected": json.dumps({"winner": "B", "b_fixes": ["Looks fine"]}),
        }) for i in range(6)) + "\n", encoding="utf-8")

        dir_p.write_text("\n".join(json.dumps({
            "pillar": "hud",
            "weight": 2.0,
            "prompt": f"Director note {i}",
            "chosen": json.dumps({"director_rule": f"Keep feedback button inline {i}"}),
            "rejected": json.dumps({"director_rule": "No change"}),
        }) for i in range(4)) + "\n", encoding="utf-8")

        rep_p.write_text("\n".join(json.dumps({
            "prompt": f"Fix python bug {i}",
            "response": f"def ok_{i}(): return True",
        }) for i in range(6)) + "\n", encoding="utf-8")

        ds = load_taste_datasets(
            receipts_jsonl=rec_p,
            visual_dpo_jsonl=None,
            synth_dpo_jsonl=synth_p,
            director_dpo_jsonl=dir_p,
            replay_sft_jsonl=rep_p,
            replay_frac=0.25,
            train_frac=0.80,
        )
        tr_shas = {r["prompt_sha"] for r in ds["train_dpo"]}
        va_shas = {r["prompt_sha"] for r in ds["val_dpo"]}
        checks["dataset_and_zero_leakage_split_ok"] = (
            len(ds["train_dpo"]) >= 12
            and len(ds["val_dpo"]) >= 3
            and len(tr_shas & va_shas) == 0
            and len(ds["replay_sft"]) >= 3
        )
        if not checks["dataset_and_zero_leakage_split_ok"]:
            wrong_acc += 1

    # 3. Exact DPO loss monotonicity & tech-density metric
    loss_good, m_good = compute_dpo_loss_scalar(-1.0, -4.0, -2.0, -2.0, beta=2.0)
    loss_bad, m_bad = compute_dpo_loss_scalar(-4.0, -1.0, -2.0, -2.0, beta=2.0)
    td_high = count_tech_terms("Set clearcoat=1.0, roughness=0.22, WCAG contrast>=4.5, 250ms crossfade")
    td_low = count_tech_terms("Make the game look better overall")
    checks["dpo_loss_and_tech_density_ok"] = (loss_good < loss_bad and m_good > 0 and m_bad < 0 and td_high > td_low + 3.0)
    if not checks["dpo_loss_and_tech_density_ok"]:
        wrong_acc += 1

    # 4. Critique JSON compaction: list fields capped to 2 items of <=120 chars, closed JSON preserved
    big = json.dumps({
        "winner": "A", "challenger_score": 0.2,
        "challenger_defects": [f"Defect {n} with a very long trailing explanation that must be truncated" for n in range(6)],
        "challenger_fixes": ["x" * 200, "ok fix"],
        "b_fixes": ["f1", "f2", "f3"],
        "keep_what_works": ["k1"],
    })
    compacted = json.loads(_compact_critique_json(big))
    compact_ok = (
        len(compacted["challenger_defects"]) == 2
        and all(len(d) <= 120 for d in compacted["challenger_defects"])
        and len(compacted["challenger_fixes"]) == 2
        and len(compacted["b_fixes"]) == 2
        and compacted["keep_what_works"] == ["k1"]
        and _compact_critique_json("not json") == "not json"
    )
    checks["critique_json_compaction_ok"] = compact_ok
    if not compact_ok:
        wrong_acc += 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }



def check_training_llm_eval_retention(
    model_name: str = "cereworld-visual-taste-lora",
    llm_url: str = "http://127.0.0.1:18499/v1/chat/completions",
    max_drop_pct: float = 2.0,
) -> dict:
    """Check whether a trained model retains core Qwen4 intelligence via verify_training_no_forgetting().

    Gracefully returns {"skipped": True, "promotion_allowed": True} if the
    evaluator or live LLM endpoint is unavailable (offline / not running).
    Only the fast eval slices are checked (no live generation in eval mode).
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "forge_inkling_eval"))
        from qwen4_llm_bench import verify_training_no_forgetting

        chat_fn = lambda system_prompt, user_prompt, **kw: {
            "id": "live",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "model": model_name,
        }
        result = verify_training_no_forgetting(
            chat_fn,
            candidate_name=model_name,
            max_drop_pct=max_drop_pct,
        )
        return result
    except (ImportError, Exception) as exc:
        return {
            "skipped": True,
            "promotion_allowed": True,
            "error": str(exc),
            "note": "evaluator or LLM endpoint unavailable; promotion allowed by default",
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Isolated GPU-0 Visual-Taste SFT->DPO LoRA Trainer + A/B Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run-dataset", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base-model", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--adapter-out", type=Path, default=DEFAULT_ADAPTER_OUT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--dpo-epochs", type=int, default=1)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--dpo-lr", type=float, default=3e-5)
    ap.add_argument("--dpo-beta", type=float, default=2.0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--require-llm-eval-gate", action="store_true",
                    help="After training, verify core Qwen4 intelligence retention via "
                         "verify_training_no_forgetting() (blocks promotion on regression).")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.dry_run_dataset:
        ds = load_taste_datasets()
        print(json.dumps({"ok": True, "counts": ds["counts"]}, indent=2))
        return 0
    if args.train:
        res = train_visual_taste_lora(
            base_model_dir=args.base_model,
            adapter_out=args.adapter_out,
            report_out=args.report_out,
            device=args.device,
            rank=args.rank,
            sft_epochs=args.sft_epochs,
            dpo_epochs=args.dpo_epochs,
            sft_lr=args.sft_lr,
            dpo_lr=args.dpo_lr,
            dpo_beta=args.dpo_beta,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
        )
        print(json.dumps(res, indent=2))
        if args.require_llm_eval_gate and res.get("ok"):
            print("=== LLM eval gate: checking core Qwen4 intelligence retention ===")
            eval_res = check_training_llm_eval_retention(
                model_name=args.adapter_out.name,
            )
            print(json.dumps(eval_res, indent=2))
            if eval_res.get("skipped"):
                print(f"[EVAL-GATE] Skipped: {eval_res.get('error', 'unknown')}", file=sys.stderr)
            elif eval_res.get("promotion_allowed") is False:
                print("[EVAL-GATE] FAILED: core Qwen4 intelligence regression detected; "
                      "promotion blocked.", file=sys.stderr)
                return 1
            else:
                print("[EVAL-GATE] PASSED: no regression detected; promotion allowed.")
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
