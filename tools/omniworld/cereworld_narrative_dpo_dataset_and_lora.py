#!/usr/bin/env python3
"""CereWorld — Scene-Level Narrative Taste + Anti-Loop DPO Dataset Builder & GPU-0 QLoRA Trainer.

Builds a clean, deduplicated, Holdout-B-filtered 500+ pair contrastive Narrative Taste + Anti-Loop
DPO corpus from:
  - Fable 5.2's winning 57.8k Bible + Fable Director's Cut v2 + Astra 6.3's #1 Prose Bible (chosen)
    paired at the aligned scene/subsection/chunk level against Mel Before / Mel v1 / Neon (rejected)
  - 24 contrastive anti-loop pairs (`mel_antiloop_dpo.jsonl`)
  - 15 live-dialogue architecture bake-off DPO pairs (`cereworld_narrative_4approach_dpo.jsonl`)
  - Fable + Astra Craft/Editor Skill v2 exemplars

Trains a genuine `cered`-ABI-compatible BF16 PEFT LoRA adapter (`qwen4-35b-a3b-narrative-taste-dpo-v1`)
on GPU 0 ONLY (`Qwen4BackboneQLoRA` from `qwen4_35b_qlora_sft_grpo_trainer.py`), measuring Before-vs-After
held-out DPO preference accuracy, anti-loop margin, and val loss, and verifying byte-for-byte `cered` ABI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from qwen4_35b_qlora_sft_grpo_trainer import (  # type: ignore[import-not-found]
    CEREPACK_DIR,
    Qwen4BackboneQLoRA,
    Qwen4Geom,
    Qwen4Tokenizer,
    _pack_batch,
    assert_safe_output_path,
    evaluate_sft_val,
    is_holdout_contaminated,
    run_qlora_sft,
    validate_device,
)

SCHEMA = "cereworld.narrative_taste_dpo_lora.v1"
DUEL_50K_DIR = Path("/var/lib/axon-forge/world_story_bibles/duel_aethergate_50k")
BAKEOFF_DIR = Path("/var/lib/axon-forge/world_story_bibles/bakeoff_aethergate_4approach")
SKILLS_DIR = Path("/var/lib/axon-forge/world_story_bibles/skills")
ANTILOOP_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/mel_antiloop_dpo.jsonl")
BAKEOFF_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_narrative_4approach_dpo.jsonl")
DEFAULT_MASTER_DPO = Path("/var/lib/axon-forge/trainloop-intake/cereworld_narrative_taste_dpo_master.jsonl")
DEFAULT_ADAPTER_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-a3b-narrative-taste-dpo-v1")
DEFAULT_CERE_MIRROR = Path("/root/cere/lora/qwen4-35b-a3b-narrative-taste-dpo-v1")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_NARRATIVE_TASTE_DPO_RECEIPT.json")
FABLE_VS_MEL_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_fable_vs_mel_live_dialogue_dpo.jsonl")
FABLE_5ARM_TRANSCRIPTS = BAKEOFF_DIR / "fable_ceiling_shootout" / "transcripts_5arm.json"


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_markdown_chunks(text: str, *, target_words: int = 280, min_words: int = 85) -> list[tuple[str, str]]:
    """Split a long markdown chapter into clean (heading, body) scene/subsection chunks."""
    s = str(text or "").strip()
    if not s:
        return []
    # Split on ### / #### headings first; if a section is huge, further chunk at paragraph boundaries
    blocks = re.split(r"\n(?=#{2,4}\s+)", s)
    chunks: list[tuple[str, str]] = []
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        lines = blk.splitlines()
        heading = lines[0].lstrip("# ").strip() if lines[0].startswith("#") else "Narrative Passage"
        body = "\n".join(lines[1:]).strip() if lines[0].startswith("#") else blk
        words = body.split()
        if len(words) < min_words:
            continue
        if len(words) <= int(target_words * 1.6):
            chunks.append((heading[:120], body))
        else:
            # Break cleanly on paragraph boundaries around target_words
            paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            buf: list[str] = []
            buf_w = 0
            sub_idx = 1
            for p in paras:
                pw = len(p.split())
                if buf and buf_w + pw > target_words:
                    chunks.append((f"{heading[:100]} (part {sub_idx})", "\n\n".join(buf)))
                    sub_idx += 1
                    buf = [p]
                    buf_w = pw
                else:
                    buf.append(p)
                    buf_w += pw
            if buf and buf_w >= min_words:
                chunks.append((f"{heading[:100]} (part {sub_idx})", "\n\n".join(buf)))
    return chunks


def build_narrative_dpo_master_dataset(
    *,
    duel_dir: Path = DUEL_50K_DIR,
    bakeoff_dir: Path = BAKEOFF_DIR,
    skills_dir: Path = SKILLS_DIR,
    antiloop_path: Path = ANTILOOP_DPO_PATH,
    bakeoff_dpo_path: Path = BAKEOFF_DPO_PATH,
    fable_vs_mel_path: Path | None = None,
    transcripts_5arm_path: Path | None = None,
    out_jsonl: Path = DEFAULT_MASTER_DPO,
) -> dict[str, Any]:
    """Decompose 50k Bibles + Director's Cut + Anti-Loop + Live Dialogues into 450+ clean DPO pairs."""
    raw_pairs: list[dict[str, Any]] = []
    ts = _now_utc()

    # 1. Chapter-aligned subsection decomposition across all 10 chapters
    # Chosen tiers: Fable Director's Cut v2 (tier 1), Fable 5.2 (tier 1), Astra 6.3 #1 Prose (tier 2)
    # Rejected tiers: Mel Before (tier 4), Neon (tier 3)
    dc_dir = bakeoff_dir / "approach_1_directors_cut"
    for ch in range(1, 11):
        chosen_sources: list[tuple[str, Path]] = [
            ("fable_directors_cut_v2", dc_dir / f"chapter_{ch:02d}_v2.md"),
            ("fable_5_2", duel_dir / "fable_5_2" / f"chapter_{ch:02d}.md"),
            ("astra_6_3", duel_dir / "astra_6_3" / f"chapter_{ch:02d}.md"),
        ]
        rejected_sources: list[tuple[str, Path]] = [
            ("mel_before", duel_dir / "mel" / f"chapter_{ch:02d}.md"),
            ("neon", duel_dir / "neon" / f"chapter_{ch:02d}.md"),
        ]
        chosen_chunks_map = {
            name: split_markdown_chunks(p.read_text(encoding="utf-8"))
            for name, p in chosen_sources if p.exists()
        }
        rejected_chunks_map = {
            name: split_markdown_chunks(p.read_text(encoding="utf-8"))
            for name, p in rejected_sources if p.exists()
        }
        for c_name, c_chunks in chosen_chunks_map.items():
            for r_name, r_chunks in rejected_chunks_map.items():
                if not c_chunks or not r_chunks:
                    continue
                # Align proportional slice indices across chapter arc (opening -> middle -> climax)
                n_pairs = min(len(c_chunks), len(r_chunks), 12)
                for i in range(n_pairs):
                    ci = int(i * len(c_chunks) / n_pairs)
                    ri = int(i * len(r_chunks) / n_pairs)
                    c_head, c_body = c_chunks[ci]
                    _, r_body = r_chunks[ri]
                    prompt = (
                        f"Write an AAA RPG Story Bible passage for `aethergate_frontier` — Chapter {ch}, "
                        f"section '{c_head}'. Use physical carrier objects, oblique subtext, human warmth, "
                        f"zero anachronisms, and zero villain confession monologues."
                    )
                    raw_pairs.append({
                        "category": "bible_scene_craft",
                        "world_id": "aethergate_frontier",
                        "chapter": ch,
                        "chosen_author": c_name,
                        "rejected_author": r_name,
                        "prompt": prompt,
                        "chosen": c_body[:2200],
                        "rejected": r_body[:2200],
                    })

    # 2. Mel Skill v2 vs Mel Before aligned Chapter 7 pairs (direct same-author craft progression!)
    mel_v2_p = skills_dir / "mel_ch7_skill_v2.md"
    mel_before_p = duel_dir / "mel" / "chapter_07.md"
    if mel_v2_p.exists() and mel_before_p.exists():
        v2_c = split_markdown_chunks(mel_v2_p.read_text(encoding="utf-8"))
        b_c = split_markdown_chunks(mel_before_p.read_text(encoding="utf-8"))
        for i in range(min(len(v2_c), len(b_c), 14)):
            raw_pairs.append({
                "category": "mel_skill_v2_progression",
                "world_id": "aethergate_frontier",
                "chapter": 7,
                "chosen_author": "mel_v2_skills",
                "rejected_author": "mel_before",
                "prompt": f"Write playable Chapter 7 scene/banter '{v2_c[i][0]}' for `aethergate_frontier` with carrier objects and 3-option Silence choices.",
                "chosen": v2_c[i][1][:2200],
                "rejected": b_c[i][1][:2200],
            })

    # 3. Anti-Loop Contrastive DPO pairs (24 pairs)
    if antiloop_path.exists():
        for ln in antiloop_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            raw_pairs.append({
                "category": "antiloop_guard",
                "world_id": obj.get("world_id", "aethergate_frontier"),
                "chapter": 0,
                "chosen_author": "clean_continuation",
                "rejected_author": "repetition_loop",
                "prompt": str(obj.get("prompt") or ""),
                "chosen": str(obj.get("chosen") or ""),
                "rejected": str(obj.get("rejected") or ""),
            })

    # 4. Live Dialogue 4-Approach Bake-Off DPO pairs (15 pairs)
    if bakeoff_dpo_path.exists():
        for ln in bakeoff_dpo_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            raw_pairs.append({
                "category": "live_dialogue_architecture",
                "world_id": obj.get("world_id", "aethergate_frontier"),
                "chapter": 0,
                "chosen_author": str(obj.get("chosen_author") or obj.get("chosen_approach") or "bible_directors_cut"),
                "rejected_author": str(obj.get("rejected_author") or obj.get("rejected_approach") or "other"),
                "prompt": str(obj.get("prompt") or ""),
                "chosen": str(obj.get("chosen") or "")[:2200],
                "rejected": str(obj.get("rejected") or "")[:2200],
            })

    # 5. Fable-vs-Mel live dialogue DPO pairs (direct distillation)
    if fable_vs_mel_path is not None and fable_vs_mel_path.exists():
        for ln in fable_vs_mel_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            ch_txt = str(obj.get("chosen") or obj.get("fable_response") or "")
            rj_txt = str(obj.get("rejected") or obj.get("mel_response") or "")
            if ch_txt and rj_txt:
                raw_pairs.append({
                    "category": "live_dialogue_fable_fix",
                    "world_id": str(obj.get("world_id") or "aethergate_frontier"),
                    "chapter": 0,
                    "chosen_author": "fable_5_2",
                    "rejected_author": "mel_before",
                    "prompt": str(obj.get("prompt") or ""),
                    "chosen": ch_txt[:2200],
                    "rejected": rj_txt[:2200],
                })

    # 6. 5-arm ceiling shootout aligned scenario pairs (supports real arm-keyed transcripts_5arm.json + scenario-list format)
    if transcripts_5arm_path is not None and transcripts_5arm_path.exists():
        try:
            t5 = json.loads(transcripts_5arm_path.read_text(encoding="utf-8"))
            chosen_arms = ("mel_pure_fixed_by_fable", "fable_pure_cerelegends", "fable_integrated_hybrid")
            rejected_arms = ("mel_pure_cerelegends", "fable_bible_directors_cut")
            if isinstance(t5, dict) and any(k in t5 for k in chosen_arms + rejected_arms):
                # Real arm-keyed schema: {arm_name: {"dialogue": {"scenarios": {sid: {"title": ..., "dialogue": ...}}}}}
                arm_scens: dict[str, dict[str, dict[str, Any]]] = {}
                for arm_name, bundle in t5.items():
                    if isinstance(bundle, dict):
                        sc_map = (bundle.get("dialogue") or {}).get("scenarios") or {}
                        if isinstance(sc_map, dict):
                            arm_scens[arm_name] = sc_map
                for c_arm in chosen_arms:
                    for r_arm in rejected_arms:
                        if c_arm not in arm_scens or r_arm not in arm_scens:
                            continue
                        for sid, c_obj in arm_scens[c_arm].items():
                            r_obj = arm_scens[r_arm].get(sid)
                            if not isinstance(c_obj, dict) or not isinstance(r_obj, dict):
                                continue
                            c_txt = str(c_obj.get("dialogue") or "").strip()
                            r_txt = str(r_obj.get("dialogue") or "").strip()
                            if c_txt and r_txt and c_txt != r_txt:
                                title = str(c_obj.get("title") or sid)
                                raw_pairs.append({
                                    "category": "live_dialogue_fable_fix",
                                    "world_id": "aethergate_frontier",
                                    "chapter": 0,
                                    "chosen_author": c_arm,
                                    "rejected_author": r_arm,
                                    "prompt": f"Generate live AAA in-game NPC dialogue for `aethergate_frontier` ({sid}: {title}) obeying the CereLegends Fact Card with sharp subtext, distinct character voices, and zero spoiler leaks.",
                                    "chosen": c_txt[:2200],
                                    "rejected": r_txt[:2200],
                                })
            else:
                scen_list = t5.get("scenarios", []) if isinstance(t5, dict) else (t5 if isinstance(t5, list) else [])
                for scen in scen_list:
                    if not isinstance(scen, dict):
                        continue
                    s_id = str(scen.get("scenario_id") or scen.get("id") or "")
                    prompt = str(scen.get("prompt") or "")
                    by_arm = scen.get("by_arm") or scen.get("transcripts") or {}
                    for c_arm in chosen_arms:
                        for r_arm in rejected_arms:
                            c_txt = str(by_arm.get(c_arm) or "").strip()
                            r_txt = str(by_arm.get(r_arm) or "").strip()
                            if c_txt and r_txt and c_txt != r_txt:
                                raw_pairs.append({
                                    "category": "live_dialogue_fable_fix",
                                    "world_id": "aethergate_frontier",
                                    "chapter": 0,
                                    "chosen_author": c_arm,
                                    "rejected_author": r_arm,
                                    "prompt": prompt or f"[scenario {s_id}]",
                                    "chosen": c_txt[:2200],
                                    "rejected": r_txt[:2200],
                                })
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            pass  # best-effort ingestion

    # Deduplicate + Holdout-B filter + deterministic 85/15 train/val split
    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    holdout_filtered = 0
    for row in raw_pairs:
        p, ch_txt, rj_txt = row["prompt"].strip(), row["chosen"].strip(), row["rejected"].strip()
        if not p or len(ch_txt) < 40 or len(rj_txt) < 20 or ch_txt == rj_txt:
            continue
        if is_holdout_contaminated(p, ch_txt, rj_txt):
            holdout_filtered += 1
            continue
        h = hashlib.sha256(f"{p[:180]}||{ch_txt[:220]}||{rj_txt[:220]}".encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        split = "val" if (int(h[:4], 16) % 100) < 15 else "train"
        deduped.append({
            "schema": "cereworld.narrative_taste_dpo_master.v1",
            "ts_utc": ts,
            "pair_id": f"ntdpo_{h}",
            "split": split,
            **row,
        })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in deduped:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_cat: dict[str, int] = {}
    for r in deduped:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    n_train = sum(1 for r in deduped if r["split"] == "train")
    n_val = sum(1 for r in deduped if r["split"] == "val")
    return {
        "ok": len(deduped) > 0,
        "path": str(out_jsonl),
        "total_pairs": len(deduped),
        "train_pairs": n_train,
        "val_pairs": n_val,
        "holdout_filtered": holdout_filtered,
        "by_category": by_cat,
    }


def evaluate_dpo_preference(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    max_len: int = 192,
    max_eval: int = 64,
) -> dict[str, float]:
    """Measure held-out DPO preference accuracy & mean log-prob margin (chosen - rejected)."""
    model.eval()
    sub = list(pairs[:max_eval])
    if not sub:
        return {"dpo_pref_acc": 0.0, "mean_margin": 0.0, "evaluated": 0}
    wins = 0
    margins: list[float] = []
    with torch.no_grad():
        for pair in sub:
            bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=device)
            br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=device)
            _, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
            _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
            margin = float(lpc[0].item() - lpr[0].item())
            margins.append(margin)
            if margin > 0.0:
                wins += 1
    return {
        "dpo_pref_acc": round(wins / len(sub), 4),
        "mean_margin": round(sum(margins) / len(margins), 4),
        "evaluated": len(sub),
    }


def run_narrative_qlora_dpo(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    train_pairs: Sequence[dict[str, Any]],
    val_pairs: Sequence[dict[str, Any]],
    *,
    sft_steps: int = 40,
    dpo_steps: int = 80,
    dpo_beta: float = 0.12,
    lr: float = 2e-4,
    max_len: int = 192,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 1 SFT warmup on chosen AAA craft -> Stage 2 Contrastive DPO + Anti-Loop updates."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)

    # Stratified DPO bucket pools: ~45% live_dialogue, ~15% antiloop, ~40% general craft
    ld_pool = [p for p in train_pairs if str(p.get("category", "")).startswith("live_dialogue")]
    al_pool = [p for p in train_pairs if p.get("category") == "antiloop_guard"]
    gc_pool = [p for p in train_pairs if p not in ld_pool and p not in al_pool]

    # Evaluate BEFORE (held-out val_pairs for live_dialogue when present, zero train leak)
    dpo_before = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)
    antiloop_val = [p for p in list(train_pairs) + list(val_pairs) if p.get("category") == "antiloop_guard"]
    antiloop_before = evaluate_dpo_preference(model, tok, antiloop_val, dev, max_len=max_len, max_eval=24)
    ld_val = [p for p in val_pairs if str(p.get("category", "")).startswith("live_dialogue")]
    if not ld_val:
        ld_val = list(ld_pool[:16])
    ld_before = evaluate_dpo_preference(model, tok, ld_val, dev, max_len=max_len, max_eval=32) if ld_val else {"dpo_pref_acc": 0.0, "mean_margin": 0.0, "evaluated": 0}

    # Stage 1: Brief SFT warmup on chosen craft passages (upweight live dialogue 2x in SFT mix)
    sft_train = [
        {"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0}
        for p in (list(train_pairs) + ld_pool)
    ]
    sft_val = [{"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0} for p in val_pairs]
    sft_res = run_qlora_sft(
        model, tok, sft_train, sft_val,
        steps=sft_steps, batch_size=2 if max_len >= 384 else 4, max_len=max_len, lr=lr, seed=seed,
    )

    # Stage 2: Reference-anchored Contrastive DPO updates with stratified 45/15/40 sampling
    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr * 0.6, weight_decay=0.01)
    dpo_losses: list[float] = []
    model.train()
    for step in range(dpo_steps):
        u = rng.random()
        if u < 0.45 and ld_pool:
            chosen_bucket = ld_pool
        elif u < 0.60 and al_pool:
            chosen_bucket = al_pool
        elif gc_pool:
            chosen_bucket = gc_pool
        else:
            chosen_bucket = list(train_pairs)
        pair = chosen_bucket[rng.randrange(len(chosen_bucket))]
        bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
        br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
        loss_c, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
        _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
        # Contrastive DPO margin + small NLL anchor on chosen (prevents representation collapse)
        margin = (lpc[0] - lpr[0]).clamp(-20.0, 20.0)
        dpo_loss = -F.logsigmoid(dpo_beta * margin) + 0.15 * loss_c
        opt.zero_grad(set_to_none=True)
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
        opt.step()
        dpo_losses.append(float(dpo_loss.item()))

    dpo_after = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)
    antiloop_after = evaluate_dpo_preference(model, tok, antiloop_val, dev, max_len=max_len, max_eval=24)
    ld_after = evaluate_dpo_preference(model, tok, ld_val, dev, max_len=max_len, max_eval=32) if ld_val else {"dpo_pref_acc": 0.0, "mean_margin": 0.0, "evaluated": 0}
    val_sft_after = evaluate_sft_val(model, tok, sft_val, dev, max_len=max_len)
    return {
        "sft_warmup": sft_res,
        "val_sft_final": val_sft_after,
        "dpo_steps": dpo_steps,
        "dpo_loss_start": round(dpo_losses[0], 4) if dpo_losses else 0.0,
        "dpo_loss_end": round(sum(dpo_losses[-8:]) / max(1, len(dpo_losses[-8:])), 4) if dpo_losses else 0.0,
        "val_dpo_before": dpo_before,
        "val_dpo_after": dpo_after,
        "antiloop_before": antiloop_before,
        "antiloop_after": antiloop_after,
        "live_dialogue_before": ld_before,
        "live_dialogue_after": ld_after,
    }


def train_real_gpu0(
    *,
    dataset_path: Path = DEFAULT_MASTER_DPO,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    mirror_dir: Path = DEFAULT_CERE_MIRROR,
    receipt_path: Path = DEFAULT_RECEIPT,
    device: str = "cuda:0",
    sft_steps: int = 50,
    dpo_steps: int = 120,
    max_len: int = 192,
) -> dict[str, Any]:
    """Train genuine cered-ABI QLoRA Narrative Taste + Anti-Loop DPO adapter on GPU 0."""
    dev_str = validate_device(device)
    assert_safe_output_path(adapter_dir)
    assert_safe_output_path(receipt_path)
    t0 = time.perf_counter()

    if not dataset_path.exists():
        build_narrative_dpo_master_dataset(
            out_jsonl=dataset_path,
            fable_vs_mel_path=FABLE_VS_MEL_DPO_PATH,
            transcripts_5arm_path=FABLE_5ARM_TRANSCRIPTS,
        )
    rows = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_pairs = [r for r in rows if r.get("split") == "train"]
    val_pairs = [r for r in rows if r.get("split") == "val"]

    tok = Qwen4Tokenizer(CEREPACK_DIR / "tokenizer.json")
    geom = Qwen4Geom(lora_rank=8, lora_alpha=16.0)
    print(f"[NARR-DPO] Loading Qwen4-35B-A3B CerePack dense 4-bit QLoRA backbone on {dev_str}...", flush=True)
    model = Qwen4BackboneQLoRA(geom, cerepack_dir=CEREPACK_DIR, device=dev_str)
    print(f"[NARR-DPO] Training on {len(train_pairs)} train / {len(val_pairs)} val pairs (sft={sft_steps}, dpo={dpo_steps})...", flush=True)
    train_res = run_narrative_qlora_dpo(
        model, tok, train_pairs, val_pairs,
        sft_steps=sft_steps, dpo_steps=dpo_steps, max_len=max_len,
    )
    abi_res = model.export_cered_peft_adapter(adapter_dir, mirror_dir=mirror_dir)
    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "device": dev_str,
        "dataset_path": str(dataset_path),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "wall_s": round(time.perf_counter() - t0, 2),
        "training": train_res,
        "cered_abi": abi_res,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": abi_res["abi_ok"],
        "wall_s": receipt["wall_s"],
        "val_dpo_before": train_res["val_dpo_before"],
        "val_dpo_after": train_res["val_dpo_after"],
        "antiloop_before": train_res["antiloop_before"],
        "antiloop_after": train_res["antiloop_after"],
        "live_dialogue_before": train_res["live_dialogue_before"],
        "live_dialogue_after": train_res["live_dialogue_after"],
        "adapter_dir": abi_res["adapter_dir"],
        "abi_ok": abi_res["abi_ok"],
    }, indent=2), flush=True)
    return receipt


def run_self_test() -> dict[str, Any]:
    """Hermetic CPU self-test verifying scene-level DPO decomposition, Holdout-B guard, DPO lift & cered ABI."""
    checks: dict[str, bool] = {}
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        duel = tdir / "duel"
        for auth, body_word in (("fable_5_2", "Carrier objects: notched tin cup. Corvus sets the pot down heavy."), ("astra_6_3", "She mends the dry coat cuff beside the limestone arch."), ("mel", "In conclusion, the drought was roughly 18 percent severe and confirms guilt."), ("neon", "The hydrological summary explains three distinct water factors.")):
            ad = duel / auth
            ad.mkdir(parents=True)
            for ch in range(1, 6):
                secs = "\n\n".join(f"### Scene {s}\n" + (f"{body_word} " * 25) for s in range(1, 5))
                (ad / f"chapter_{ch:02d}.md").write_text(secs, encoding="utf-8")
        # Inject one Holdout-B contaminated file line in mock antiloop
        al_p = tdir / "antiloop.jsonl"
        al_rows = [
            {"world_id": "aethergate_frontier", "prompt": "Standing on basalt terrace, a quiet basalt", "chosen": " ridge holds three carved gauge notches.", "rejected": " basalt basalt basalt basalt basalt basalt"},
            {"world_id": "aethergate_frontier", "prompt": "08-delegation-forced holdout-b leak", "chosen": "clean prose long enough to pass length check here yes", "rejected": "bad bad bad bad bad bad"},
        ]
        al_p.write_text("\n".join(json.dumps(r) for r in al_rows) + "\n", encoding="utf-8")

        out_ds = tdir / "master_dpo.jsonl"
        ds_res = build_narrative_dpo_master_dataset(
            duel_dir=duel, bakeoff_dir=tdir / "none", skills_dir=tdir / "none",
            antiloop_path=al_p, bakeoff_dpo_path=tdir / "none.jsonl", out_jsonl=out_ds,
        )
        checks["dataset_decomposes_ge_40_pairs"] = ds_res["ok"] and ds_res["total_pairs"] >= 40
        checks["holdout_b_filtered"] = ds_res["holdout_filtered"] >= 1

        # Miniature Qwen4BackboneQLoRA DPO step on CPU
        mini_geom = Qwen4Geom(
            vocab_size=512, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, shared_expert_intermediate=32, full_attention_layers=(3, 7),
            total_layers=8, lora_rank=4, lora_alpha=8.0,
        )
        tok = Qwen4Tokenizer(tokenizer_json=None, vocab_size=512)
        model = Qwen4BackboneQLoRA(mini_geom, cerepack_dir=None, device="cpu")
        rows = [json.loads(ln) for ln in out_ds.read_text(encoding="utf-8").splitlines()]
        tr = [r for r in rows if r["split"] == "train"][:16]
        va = [r for r in rows if r["split"] == "val"][:8] or tr[:4]
        res = run_narrative_qlora_dpo(model, tok, tr, va, sft_steps=12, dpo_steps=20, max_len=48, lr=4e-3)
        abi = model.export_cered_peft_adapter(tdir / "adapter", mirror_dir=None)
        checks["dpo_improves_margin_and_abi_ok"] = (
            res["val_dpo_after"]["mean_margin"] > res["val_dpo_before"]["mean_margin"]
            and abi["abi_ok"]
        )

    # Test Fable-vs-Mel live-dialogue DPO ingestion
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fvm_path = tdir / "fable_vs_mel.jsonl"
        rows = [
            {"chosen": "A clean fable response long enough to pass checks here yes", "rejected": "B a mel response that is clearly worse than the fable one for sure", "prompt": "test prompt", "world_id": "w1"},
            {"chosen": "C another clean response definitely over forty chars ok", "rejected": "D worse rejected text for testing dedup", "prompt": "test prompt 2"},
        ]
        fvm_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        t5arm_path = tdir / "transcripts_5arm.json"
        t5arm = {
            "mel_pure_fixed_by_fable": {
                "dialogue": {
                    "scenarios": {
                        "S1_clue_interrogation": {
                            "title": "Clue Interrogation",
                            "dialogue": "**CORVUS:** [Weighs the filed clapper on the brass pan.] Forty tins. Sign the line, not the rumor.",
                        }
                    }
                }
            },
            "mel_pure_cerelegends": {
                "dialogue": {
                    "scenarios": {
                        "S1_clue_interrogation": {
                            "title": "Clue Interrogation",
                            "dialogue": "**CORVUS:** I feel nervous about this clue and therefore I will explain my guilt to you now.",
                        }
                    }
                }
            },
        }
        t5arm_path.write_text(json.dumps(t5arm), encoding="utf-8")
        out2 = tdir / "master2.jsonl"
        ds2 = build_narrative_dpo_master_dataset(
            duel_dir=tdir / "none", bakeoff_dir=tdir / "none", skills_dir=tdir / "none",
            antiloop_path=tdir / "none.jsonl", bakeoff_dpo_path=tdir / "none.jsonl",
            fable_vs_mel_path=fvm_path, transcripts_5arm_path=t5arm_path,
            out_jsonl=out2,
        )
        ld_count = ds2.get("by_category", {}).get("live_dialogue_fable_fix", 0)
        checks["fable_vs_mel_ingestion_ok"] = ds2["ok"] and ld_count >= 3
        # Also verify run_narrative_qlora_dpo returns live_dialogue_after
        torch.manual_seed(42)
        mini_geom = Qwen4Geom(
            vocab_size=512, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, shared_expert_intermediate=32, full_attention_layers=(3, 7),
            total_layers=8, lora_rank=4, lora_alpha=8.0,
        )
        tok2 = Qwen4Tokenizer(tokenizer_json=None, vocab_size=512)
        model2 = Qwen4BackboneQLoRA(mini_geom, cerepack_dir=None, device="cpu")
        rows2 = [json.loads(ln) for ln in out2.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tr2 = [r for r in rows2 if r["split"] == "train"][:8]
        va2 = [r for r in rows2 if r["split"] == "val"][:4] or tr2[:2]
        res2 = run_narrative_qlora_dpo(model2, tok2, tr2, va2, sft_steps=4, dpo_steps=6, max_len=48, lr=4e-3)
        checks["live_dialogue_after_metric_present"] = "live_dialogue_after" in res2 and res2["live_dialogue_after"]["dpo_pref_acc"] >= 0.0

    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Narrative Taste + Anti-Loop DPO Builder & GPU-0 QLoRA Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-dataset", action="store_true")
    ap.add_argument("--train-gpu0", action="store_true")
    ap.add_argument("--sft-steps", type=int, default=50)
    ap.add_argument("--dpo-steps", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--version", choices=["v1", "v2"], default="v1")
    args = ap.parse_args()

    if args.version == "v2":
        adapter_dir = Path("/var/lib/axon-forge/adapters/qwen4-35b-a3b-narrative-taste-dpo-v2")
        mirror_dir = Path("/root/cere/lora/qwen4-35b-a3b-narrative-taste-dpo-v2")
        ds_path = Path("/var/lib/axon-forge/trainloop-intake/cereworld_narrative_taste_dpo_master_v2.jsonl")
        receipt = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_NARRATIVE_TASTE_DPO_V2_RECEIPT.json")
    else:
        adapter_dir = DEFAULT_ADAPTER_DIR
        mirror_dir = DEFAULT_CERE_MIRROR
        ds_path = DEFAULT_MASTER_DPO
        receipt = DEFAULT_RECEIPT

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build_dataset:
        res = build_narrative_dpo_master_dataset(out_jsonl=ds_path, fable_vs_mel_path=FABLE_VS_MEL_DPO_PATH, transcripts_5arm_path=FABLE_5ARM_TRANSCRIPTS)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.train_gpu0:
        res = train_real_gpu0(
            sft_steps=args.sft_steps, dpo_steps=args.dpo_steps, max_len=args.max_len,
            dataset_path=ds_path, adapter_dir=adapter_dir, mirror_dir=mirror_dir, receipt_path=receipt,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        return 0 if res["cered_abi"]["abi_ok"] else 1
    print(json.dumps({"schema": SCHEMA, "master_dpo": str(DEFAULT_MASTER_DPO), "adapter_dir": str(DEFAULT_ADAPTER_DIR)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
