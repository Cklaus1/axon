#!/usr/bin/env python3
"""Isolated GPU-0-only Pixel-Native Multimodal Visual-Taste LoRA v4 Trainer + Strict A/B Gate.

Upgrades Visual-Taste LoRA from text+telemetry (v3) to TRUE PIXEL-NATIVE MULTIMODAL vision+language
on top of frozen `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8` (`Qwen3_5ForConditionalGeneration`
+ `AutoProcessor`, `vision_config: True`) using ONLY GPU-0 (`cuda:0`):
  - Feeds real Challenger + Frozen Gold Anchor RGB images (320x180) straight through Qwen3.5-4B's
    native vision tower (`pixel_values`, `image_grid_thw`, `mm_token_type_ids`).
  - Stage 1 (Multimodal SFT): Distills concise, high-density Frontier critiques (`_compact_critique_json`)
    grounded in actual rendered pixels.
  - Stage 2 (Length-Normalized Multimodal DPO): Calibrates preference margins (`mean_logp`) using
    `model.disable_adapter()` for zero-extra-VRAM reference log-probs.
  - Strict Held-Out Pixel-Native Base vs. LoRA v4 Promotion Gate: Measures held-out multimodal
    DPO preference accuracy, chosen NLL, greedy JSON validity, Frontier Council agreement,
    false-AAA rate, and technical engineering density (`tech_terms/fix`).

Hard Host Safety Invariants:
  - Base model weights are 100% frozen; only the scoped PEFT LoRA adapter is saved.
  - Refuses GPU-1 tokens (`cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`, `prod-t4`) and frozen baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Optional

SCHEMA = "cereworld.visual_taste_lora_v4_multimodal.v1"
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 18501

DEFAULT_MODEL_DIR = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_ADAPTER_OUT = Path("/var/lib/axon-forge/adapters/cereworld-visual-taste-lora-v4")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/benchmarks/gameworldbench/visual_taste_lora_v4_multimodal_eval.json")
DEFAULT_VISUAL_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_visual_taste_dpo.jsonl")
DEFAULT_SYNTH_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_synthetic_contrastive_dpo.jsonl")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

TECH_TERM_RE = re.compile(
    r"\b(pbr|clearcoat|roughness|metalness|metallic|emissive|ssao|pcf|pcss|ibl|aces|"
    r"hdr|bloom|uv|normal|bone|rig|socket|ribbon|additive|wcag|contrast|px|rgba|"
    r"loop_seam|dbfs|crest|crossfade|reverb|recoil|ndc|fov|lod|instanced|shader|"
    r"glsl|shadow|specular|albedo|backdrop-filter|tone.?map|three\.js|hitstop)\b",
    re.IGNORECASE,
)

TASTE_SYSTEM_PROMPT = (
    "You are CereWorld's Pixel-Native AAA 3D Game Art, Lighting, Animation, HUD & Audio Taste Director. "
    "Inspect the actual rendered image pixels closely, never rubber-stamp mid-tier work as AAA, and "
    "output one strict compact JSON object with concrete visual defects and exact engineering fixes."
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_gpu0_only("cpu", [path])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def count_tech_terms(text: str) -> float:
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


def _compact_critique_json(raw_json: str) -> str:
    """Cap list critique fields so multimodal JSON targets close cleanly well inside 260 tokens."""
    s = str(raw_json or "").strip()
    if not s:
        return s
    obj = parse_json_object(s)
    if not obj:
        return s
    out: dict[str, Any] = {}
    for k in ("winner", "margin", "challenger_score", "score"):
        if k in obj:
            out[k] = obj[k]
    for key in ("challenger_defects", "challenger_fixes", "b_defects", "b_fixes", "keep_what_works"):
        val = obj.get(key)
        if isinstance(val, list) and val:
            capped: list[str] = []
            for item in val[:2]:
                t = str(item).strip()
                if not t:
                    continue
                if len(t) > 120:
                    t = t[:117].rstrip() + "..."
                capped.append(t)
            if capped:
                out[key] = capped
    if "reason" in obj and not out.get("challenger_defects"):
        r = str(obj["reason"]).strip()
        if r:
            out["reason"] = r[:140]
    return json.dumps(out if out else obj, ensure_ascii=True)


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


def _sha256_bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % 100


def _extract_teacher_score(chosen_str: str) -> Optional[float]:
    parsed = parse_json_object(chosen_str)
    if not parsed:
        return None
    if "challenger_score" in parsed:
        try:
            return max(0.0, min(1.0, float(parsed["challenger_score"])))
        except Exception:
            pass
    w = str(parsed.get("winner") or "").upper()
    if w == "A":
        return 0.0
    if w == "B":
        return 1.0
    if w == "TIE":
        return 0.5
    return None


def load_multimodal_taste_pairs(
    visual_dpo_path: Path = DEFAULT_VISUAL_DPO_JSONL,
    synth_dpo_path: Path = DEFAULT_SYNTH_DPO_JSONL,
) -> dict[str, Any]:
    """Load real pixel-grounded A/B and contrastive taste pairs with deterministic 80/20 split."""
    all_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    counts = {"visual_2img": 0, "synth_1img": 0, "skipped_missing_img": 0}

    # 1. Two-image Blind A/B visual taste DPO pairs (Image 1 = Frozen Gold Anchor, Image 2 = Challenger)
    for r in _read_jsonl(visual_dpo_path):
        c_img = str(r.get("challenger_img") or "").strip()
        a_img = str(r.get("anchor_img") or "").strip()
        chosen = _compact_critique_json(str(r.get("chosen") or ""))
        rejected = _compact_critique_json(str(r.get("rejected") or ""))
        if not chosen or not rejected or chosen == rejected:
            continue
        if not (c_img and a_img and Path(c_img).is_file() and Path(a_img).is_file()):
            counts["skipped_missing_img"] += 1
            continue
        domain = str(r.get("domain") or "visuals_aethergate")
        criteria = str(r.get("criteria") or "AAA lighting, PBR materials, animation clarity, silhouette, HUD contrast")
        dedup = hashlib.sha256(f"2img|{domain}|{a_img}|{c_img}|{chosen[:160]}".encode("utf-8")).hexdigest()[:20]
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        prompt = (
            f"Blind A/B Pixel Audit — Domain: {domain}\n"
            f"Image A (first image): Frozen Gold Reference | Image B (second image): CereWorld Challenger.\n"
            f"Criteria: {criteria}\n"
            'Inspect actual pixels and return strict compact JSON: '
            '{"winner":"A|B|TIE","margin":"clear|slight|tie","challenger_score":0.0-1.0,'
            '"challenger_defects":[...],"challenger_fixes":[...]}.'
        )
        all_rows.append(
            {
                "id": dedup,
                "source": "visual_taste_2img",
                "domain": domain,
                "images": [a_img, c_img],
                "split_group": f"{domain}|{Path(c_img).name}",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "teacher_score": _extract_teacher_score(chosen),
                "false_aaa": bool(r.get("false_aaa", False)),
                "weight": 1.6 if r.get("false_aaa") else 1.2,
            }
        )
        counts["visual_2img"] += 1

    # 2. Single-image Synthetic Contrastive Defect DPO pairs
    for r in _read_jsonl(synth_dpo_path):
        src_img = str(r.get("source_image") or "").strip()
        chosen = _compact_critique_json(str(r.get("chosen") or ""))
        rejected = _compact_critique_json(str(r.get("rejected") or ""))
        prompt = str(r.get("prompt") or "").strip()
        if not (src_img and Path(src_img).is_file() and prompt and chosen and rejected and chosen != rejected):
            counts["skipped_missing_img"] += 1
            continue
        pert = str(r.get("perturbation") or "synthetic_defect")
        dedup = hashlib.sha256(f"1img|{pert}|{src_img}|{chosen[:160]}".encode("utf-8")).hexdigest()[:20]
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        all_rows.append(
            {
                "id": dedup,
                "source": "synthetic_contrastive_1img",
                "domain": pert,
                "images": [src_img],
                "split_group": f"synth|{Path(src_img).name}|{pert}",
                "prompt": prompt[:520],
                "chosen": chosen,
                "rejected": rejected,
                "teacher_score": _extract_teacher_score(chosen),
                "false_aaa": False,
                "weight": 1.0,
            }
        )
        counts["synth_1img"] += 1

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for row in all_rows:
        if _sha256_bucket(row["split_group"]) < 20:
            val_rows.append(row)
        else:
            train_rows.append(row)
    # Guarantee non-empty val split even on tiny test fixtures
    if not val_rows and len(train_rows) >= 2:
        val_rows.append(train_rows.pop())

    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "counts": {**counts, "total": len(all_rows), "train": len(train_rows), "val": len(val_rows)},
    }


def _load_pil_images(img_paths: list[str], img_size: tuple[int, int] = (320, 180)) -> list[Any]:
    from PIL import Image  # type: ignore

    out = []
    for p in img_paths:
        with Image.open(p) as im:
            out.append(im.convert("RGB").resize(img_size, Image.Resampling.LANCZOS))
    return out


def _apply_mm_template(processor: Any, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> str:
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _build_mm_inputs(
    processor: Any,
    img_paths: list[str],
    prompt: str,
    response: Optional[str] = None,
    *,
    img_size: tuple[int, int] = (320, 180),
) -> tuple[dict[str, Any], int]:
    """Build pixel-native Qwen3.5 multimodal tensors + exact assistant prompt_len."""
    pil_imgs = _load_pil_images(img_paths, img_size=img_size)
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_imgs]
    user_content.append({"type": "text", "text": prompt})
    prompt_msgs = [
        {"role": "system", "content": TASTE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt_text = _apply_mm_template(processor, prompt_msgs, add_generation_prompt=True)
    prompt_enc = processor(text=[prompt_text], images=pil_imgs, return_tensors="pt")
    prompt_len = int(prompt_enc["input_ids"].shape[1])

    if response is None:
        return dict(prompt_enc), prompt_len

    full_msgs = prompt_msgs + [{"role": "assistant", "content": response}]
    full_text = _apply_mm_template(processor, full_msgs, add_generation_prompt=False)
    full_enc = processor(text=[full_text], images=pil_imgs, return_tensors="pt")
    return dict(full_enc), prompt_len


def _move_inputs_to_device(inputs: dict[str, Any], dev: Any) -> dict[str, Any]:
    import torch

    moved: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point() and dev.type == "cuda":
                moved[k] = v.to(device=dev, dtype=torch.bfloat16)
            else:
                moved[k] = v.to(device=dev)
        else:
            moved[k] = v
    return moved


def _mm_seq_logprob_and_nll(
    model: Any,
    inputs: dict[str, Any],
    prompt_len: int,
    dev: Any,
    *,
    require_grad: bool,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    batch = _move_inputs_to_device(inputs, dev)
    input_ids = batch["input_ids"]
    ctx = torch.enable_grad() if require_grad else torch.no_grad()
    with ctx:
        logits = model(**batch).logits  # [1, T, V]
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        start = max(0, min(prompt_len - 1, shift_labels.shape[1] - 1))
        resp_logits = shift_logits[:, start:, :]
        resp_labels = shift_labels[:, start:]
        log_probs = F.log_softmax(resp_logits.float(), dim=-1)
        tok_logp = log_probs.gather(-1, resp_labels.unsqueeze(-1)).squeeze(-1)
        mean_logp = tok_logp.mean()
        nll = -mean_logp
    return mean_logp, nll


def _eval_multimodal_split(
    model: Any,
    processor: Any,
    val_rows: list[dict[str, Any]],
    dev: Any,
    *,
    img_size: tuple[int, int] = (320, 180),
    max_gen_eval: int = 10,
) -> dict[str, Any]:
    """Evaluate held-out pixel-native DPO preference accuracy, NLL, and live greedy generation."""
    import torch

    model.eval()
    pref_ok = 0
    n_pairs = 0
    nll_vals: list[float] = []

    for r in val_rows:
        c_in, c_plen = _build_mm_inputs(processor, r["images"], r["prompt"], r["chosen"], img_size=img_size)
        r_in, r_plen = _build_mm_inputs(processor, r["images"], r["prompt"], r["rejected"], img_size=img_size)
        c_logp, c_nll = _mm_seq_logprob_and_nll(model, c_in, c_plen, dev, require_grad=False)
        r_logp, _ = _mm_seq_logprob_and_nll(model, r_in, r_plen, dev, require_grad=False)
        nll_vals.append(float(c_nll.item()))
        if float(c_logp.item()) > float(r_logp.item()):
            pref_ok += 1
        n_pairs += 1

    gen_subset = [r for r in val_rows if r.get("teacher_score") is not None][:max_gen_eval]
    if not gen_subset:
        gen_subset = val_rows[: min(max_gen_eval, len(val_rows))]

    tok = processor.tokenizer
    eos_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    json_ok = 0
    agree_ok = 0
    n_scored = 0
    false_aaa = 0
    n_low_gold = 0
    tech_densities: list[float] = []
    samples: list[dict[str, Any]] = []

    for r in gen_subset:
        p_in, p_len = _build_mm_inputs(processor, r["images"], r["prompt"], None, img_size=img_size)
        batch = _move_inputs_to_device(p_in, dev)
        with torch.no_grad():
            out_ids = model.generate(
                **batch,
                max_new_tokens=260,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                eos_token_id=eos_ids or None,
            )
        gen_txt = tok.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()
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
            samples.append(
                {
                    "domain": r.get("domain"),
                    "n_images": len(r.get("images", [])),
                    "teacher_score": t_sc,
                    "pred_score": pred_sc,
                    "json_valid": is_valid,
                    "gen_preview": gen_txt[:220],
                }
            )

    return {
        "n_val_pairs": n_pairs,
        "dpo_pref_accuracy": round(pref_ok / max(1, n_pairs), 4),
        "val_chosen_nll": round(sum(nll_vals) / max(1, len(nll_vals)), 4),
        "n_gen_eval": len(gen_subset),
        "json_valid_rate": round(json_ok / max(1, len(gen_subset)), 4),
        "frontier_agreement_pct": round(100.0 * agree_ok / max(1, n_scored), 1) if n_scored else None,
        "false_aaa_rate_pct": round(100.0 * false_aaa / max(1, n_low_gold), 1) if n_low_gold else 0.0,
        "mean_tech_terms_per_fix": round(sum(tech_densities) / max(1, len(tech_densities)), 2),
        "samples": samples,
    }


def train_multimodal_visual_taste_lora_v4(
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
    max_train_pairs: int = 120,
    max_val_pairs: int = 32,
    max_gen_eval: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Train GPU-0 Pixel-Native Multimodal Visual-Taste LoRA v4 + strict Base vs LoRA A/B gate."""
    assert_gpu0_only(device, [base_model_dir, adapter_out, report_out])

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration  # type: ignore

    random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    ds = load_multimodal_taste_pairs()
    train_rows = ds["train_rows"][:max_train_pairs]
    val_rows = ds["val_rows"][:max_val_pairs]
    if len(train_rows) < 6 or len(val_rows) < 2:
        raise ValueError(f"Insufficient multimodal pixel pairs: {ds['counts']}")

    dev = torch.device(device)
    processor = AutoProcessor.from_pretrained(str(base_model_dir), trust_remote_code=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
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

    # --- Pre-Training Baseline Eval (Frozen Base Model with adapter disabled) ---
    with model.disable_adapter():
        base_eval = _eval_multimodal_split(model, processor, val_rows, dev, max_gen_eval=max_gen_eval)

    # --- Stage 1: Pixel-Native Multimodal SFT ---
    model.train()
    opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=sft_lr, weight_decay=0.01)
    sft_losses: list[float] = []
    for _ep in range(sft_epochs):
        order = list(train_rows)
        random.shuffle(order)
        opt_sft.zero_grad(set_to_none=True)
        for idx, r in enumerate(order, 1):
            c_in, c_plen = _build_mm_inputs(processor, r["images"], r["prompt"], r["chosen"])
            _logp, nll = _mm_seq_logprob_and_nll(model, c_in, c_plen, dev, require_grad=True)
            loss = nll / float(grad_accum)
            loss.backward()
            sft_losses.append(float(nll.item()))
            if idx % grad_accum == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                opt_sft.zero_grad(set_to_none=True)

    # --- Stage 2: Length-Normalized Pixel-Native Multimodal DPO ---
    opt_dpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=dpo_lr, weight_decay=0.01)
    dpo_losses: list[float] = []
    for _ep in range(dpo_epochs):
        order = list(train_rows)
        random.shuffle(order)
        opt_dpo.zero_grad(set_to_none=True)
        for idx, r in enumerate(order, 1):
            c_in, c_plen = _build_mm_inputs(processor, r["images"], r["prompt"], r["chosen"])
            r_in, r_plen = _build_mm_inputs(processor, r["images"], r["prompt"], r["rejected"])
            with model.disable_adapter():
                ref_c, _ = _mm_seq_logprob_and_nll(model, c_in, c_plen, dev, require_grad=False)
                ref_r, _ = _mm_seq_logprob_and_nll(model, r_in, r_plen, dev, require_grad=False)
            pol_c, pol_nll = _mm_seq_logprob_and_nll(model, c_in, c_plen, dev, require_grad=True)
            pol_r, _ = _mm_seq_logprob_and_nll(model, r_in, r_plen, dev, require_grad=True)
            margin = dpo_beta * ((pol_c - ref_c.detach()) - (pol_r - ref_r.detach()))
            w = float(r.get("weight", 1.0))
            dpo_loss = w * (-F.logsigmoid(margin) + 0.12 * pol_nll)
            (dpo_loss / float(grad_accum)).backward()
            dpo_losses.append(float(dpo_loss.item()))
            if idx % grad_accum == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_dpo.step()
                opt_dpo.zero_grad(set_to_none=True)

    # --- Post-Training Held-Out Pixel-Native Eval ---
    lora_eval = _eval_multimodal_split(model, processor, val_rows, dev, max_gen_eval=max_gen_eval)

    # Strict Promotion Gate
    promoted = bool(
        lora_eval["dpo_pref_accuracy"] >= base_eval["dpo_pref_accuracy"] + 0.15
        and lora_eval["val_chosen_nll"] < base_eval["val_chosen_nll"]
        and lora_eval["json_valid_rate"] >= 0.80
        and lora_eval["false_aaa_rate_pct"] <= base_eval["false_aaa_rate_pct"]
    )

    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out))
    processor.tokenizer.save_pretrained(str(adapter_out))

    wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 2) if dev.type == "cuda" else 0.0
    report = {
        "ok": True,
        "schema": SCHEMA,
        "base_model_dir": str(base_model_dir),
        "adapter_out": str(adapter_out),
        "device": str(device),
        "pixel_native_multimodal": True,
        "vision_resolution": "320x180",
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "dataset_counts": ds["counts"],
        "used_train_pairs": len(train_rows),
        "used_val_pairs": len(val_rows),
        "sft_mean_loss": round(sum(sft_losses) / max(1, len(sft_losses)), 4),
        "dpo_mean_loss": round(sum(dpo_losses) / max(1, len(dpo_losses)), 4),
        "base_eval": base_eval,
        "lora_v4_eval": lora_eval,
        "promoted": promoted,
        "wall_s": wall_s,
        "peak_vram_gib": peak_vram_gib,
    }
    _atomic_write_json(report_out, report)
    return report


def run_self_test() -> dict[str, Any]:
    """Fast pure-CPU self-test verifying safety guards, JSON compaction, and multimodal loader."""
    checks: dict[str, bool] = {}

    refused_gpu1 = False
    try:
        assert_gpu0_only("cuda:1", [])
    except GPUGuardError:
        refused_gpu1 = True

    refused_base = False
    try:
        assert_gpu0_only("cuda:0", ["/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"])
    except GPUGuardError:
        refused_base = True
    checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base

    raw_long = json.dumps(
        {
            "winner": "A",
            "margin": "clear",
            "challenger_score": 0.25,
            "challenger_defects": ["d1 " + "x" * 160, "d2", "d3"],
            "challenger_fixes": ["Add PBR roughness=0.35 + ACES tone mapping + 14px WCAG contrast", "f2", "f3"],
        }
    )
    comp = _compact_critique_json(raw_long)
    parsed = parse_json_object(comp)
    checks["compact_json_and_tech_terms_ok"] = bool(
        parsed
        and len(parsed.get("challenger_defects", [])) == 2
        and len(parsed["challenger_defects"][0]) <= 120
        and count_tech_terms(parsed["challenger_fixes"][0]) >= 3.0
    )

    with tempfile.TemporaryDirectory(prefix="cw_mm_lora_v4_test_") as td:
        tdir = Path(td)
        img_a = tdir / "gold.png"
        img_b = tdir / "chal.png"
        img_a.write_bytes(b"fake_png_a")
        img_b.write_bytes(b"fake_png_b")
        vis_jsonl = tdir / "vis.jsonl"
        synth_jsonl = tdir / "synth.jsonl"
        rows = []
        for i in range(10):
            rows.append(
                json.dumps(
                    {
                        "domain": f"visuals_test_{i}",
                        "challenger_img": str(img_b),
                        "anchor_img": str(img_a),
                        "chosen": json.dumps({"winner": "A", "challenger_score": 0.0, "challenger_defects": ["flat lighting"], "challenger_fixes": ["Add ACES + rim light"]}),
                        "rejected": json.dumps({"winner": "B", "challenger_score": 1.0, "challenger_defects": [], "challenger_fixes": []}),
                        "false_aaa": True,
                    }
                )
            )
        vis_jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")
        synth_jsonl.write_text("", encoding="utf-8")
        ds = load_multimodal_taste_pairs(vis_jsonl, synth_jsonl)
        checks["multimodal_dataset_loader_ok"] = bool(
            ds["counts"]["visual_2img"] == 10
            and len(ds["train_rows"]) >= 5
            and len(ds["val_rows"]) >= 1
            and all(len(r["images"]) == 2 for r in ds["train_rows"])
        )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def _run_loaded_judge_pair(
    model: Any,
    processor: Any,
    dev: Any,
    c_path: Path,
    a_path: Path,
    *,
    domain: str = "visuals_aethergate",
    criteria: str = "AAA lighting, PBR materials, animation clarity, silhouette, HUD contrast",
) -> dict[str, Any]:
    """Execute pixel-native Blind A/B visual taste audit on an already-loaded GPU-0 model."""
    import torch

    t0 = time.perf_counter()
    prompt = (
        f"Blind A/B Pixel Audit — Domain: {domain}\n"
        f"Image A (first image): Frozen Gold Reference | Image B (second image): CereWorld Challenger.\n"
        f"Criteria: {criteria}\n"
        'Inspect actual pixels and return strict compact JSON: '
        '{"winner":"A|B|TIE","margin":"clear|slight|tie","challenger_score":0.0-1.0,'
        '"challenger_defects":[...],"challenger_fixes":[...]}.'
    )
    p_in, p_len = _build_mm_inputs(processor, [str(a_path), str(c_path)], prompt, None)
    batch = _move_inputs_to_device(p_in, dev)
    tok = processor.tokenizer
    eos_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    with torch.no_grad():
        out_ids = model.generate(
            **batch,
            max_new_tokens=240,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.08,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            eos_token_id=eos_ids or None,
        )
    raw_txt = tok.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()
    parsed = parse_json_object(raw_txt)
    winner = str(parsed.get("winner") or "TIE").strip().upper()
    if winner not in ("A", "B", "TIE"):
        winner = "TIE"
    margin = str(parsed.get("margin") or "slight").strip().lower()
    if margin not in ("clear", "slight", "tie"):
        margin = "slight"
    try:
        ch_score = max(0.0, min(1.0, float(parsed.get("challenger_score"))))
    except Exception:
        ch_score = 0.0 if winner == "A" else (1.0 if winner == "B" else 0.5)
    defects = [str(x).strip() for x in (parsed.get("challenger_defects") or []) if str(x).strip()][:4]
    fixes = [str(x).strip() for x in (parsed.get("challenger_fixes") or []) if str(x).strip()][:4]
    keep = [str(x).strip() for x in (parsed.get("keep_what_works") or []) if str(x).strip()][:3]

    return {
        "ok": bool(parsed),
        "schema": SCHEMA,
        "judge": "pixel_native_lora_v4",
        "domain": domain,
        "challenger_img": str(c_path),
        "anchor_img": str(a_path),
        "winner": winner,
        "margin": margin,
        "challenger_score": round(ch_score, 3),
        "challenger_defects": defects,
        "challenger_fixes": fixes,
        "keep_what_works": keep,
        "raw_text": raw_txt[:600],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def judge_pair_multimodal_lora_v4(
    challenger_img: str | Path,
    anchor_img: str | Path,
    *,
    domain: str = "visuals_aethergate",
    criteria: str = "AAA lighting, PBR materials, animation clarity, silhouette, HUD contrast",
    adapter_dir: Path = DEFAULT_ADAPTER_OUT,
    base_model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run live GPU-0 pixel-native Blind A/B visual taste audit with promoted LoRA v4."""
    c_path = Path(challenger_img)
    a_path = Path(anchor_img)
    assert_gpu0_only(device, [c_path, a_path, adapter_dir, base_model_dir])
    if not c_path.is_file() or not a_path.is_file():
        return {"ok": False, "schema": SCHEMA, "error": "missing challenger_img or anchor_img"}
    if not Path(adapter_dir).is_dir():
        return {"ok": False, "schema": SCHEMA, "error": f"adapter_dir not found: {adapter_dir}"}

    import torch
    from peft import PeftModel  # type: ignore
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration  # type: ignore

    dev = torch.device(device)
    processor = AutoProcessor.from_pretrained(str(base_model_dir), trust_remote_code=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return _run_loaded_judge_pair(model, processor, dev, c_path, a_path, domain=domain, criteria=criteria)


def serve_multimodal_lora_v4(
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_SERVER_PORT,
    adapter_dir: Path = DEFAULT_ADAPTER_OUT,
    base_model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "cuda:0",
) -> None:
    """Serve Pixel-Native Multimodal Visual-Taste LoRA v4 persistently on GPU-0."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    assert_gpu0_only(device, [adapter_dir, base_model_dir])
    if not Path(adapter_dir).is_dir():
        raise FileNotFoundError(f"adapter_dir not found: {adapter_dir}")

    import torch
    from peft import PeftModel  # type: ignore
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration  # type: ignore

    dev = torch.device(device)
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(base_model_dir), trust_remote_code=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    load_s = round(time.perf_counter() - t_load, 2)
    stats = {"requests_served": 0, "load_s": load_s}

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "schema": SCHEMA,
                        "judge": "pixel_native_lora_v4",
                        "adapter_dir": str(adapter_dir),
                        "device": str(device),
                        "load_s": stats["load_s"],
                        "requests_served": stats["requests_served"],
                    },
                )
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/judge-pair":
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0") or 0)
                if clen <= 0 or clen > 262144:
                    self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                    return
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                c_path = Path(str(body.get("challenger_img") or ""))
                a_path = Path(str(body.get("anchor_img") or ""))
                assert_gpu0_only(device, [c_path, a_path])
                if not c_path.is_file() or not a_path.is_file():
                    self._send_json(400, {"ok": False, "error": "image_not_found"})
                    return
                domain = str(body.get("domain") or "visuals_aethergate")
                criteria = str(body.get("criteria") or "AAA lighting, PBR materials, animation clarity, silhouette, HUD contrast")
                res = _run_loaded_judge_pair(model, processor, dev, c_path, a_path, domain=domain, criteria=criteria)
                stats["requests_served"] += 1
                self._send_json(200, res)
            except GPUGuardError as exc:
                self._send_json(403, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)[:300]})

    srv = HTTPServer((host, int(port)), _Handler)
    print(f"[pixel-taste-v4] listening on http://{host}:{port} (load_s={load_s}, device={device})", flush=True)
    srv.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description="Pixel-Native Multimodal Visual-Taste LoRA v4 Trainer & Server (GPU-0 only)")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test (WrongAcc==0)")
    ap.add_argument("--train", action="store_true", help="Train Pixel-Native Multimodal LoRA v4 on GPU-0")
    ap.add_argument("--serve", action="store_true", help="Run persistent GPU-0 HTTP server for <1s warm pixel-native judging")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    ap.add_argument("--judge-pair", nargs=2, metavar=("CHALLENGER_IMG", "ANCHOR_IMG"), help="Run live pixel-native LoRA v4 Blind A/B judge on two images")
    ap.add_argument("--domain", type=str, default="visuals_aethergate")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--dpo-epochs", type=int, default=1)
    ap.add_argument("--max-train-pairs", type=int, default=120)
    ap.add_argument("--max-val-pairs", type=int, default=32)
    ap.add_argument("--max-gen-eval", type=int, default=10)
    ap.add_argument("--adapter-out", type=str, default=str(DEFAULT_ADAPTER_OUT))
    ap.add_argument("--report-out", type=str, default=str(DEFAULT_REPORT_OUT))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.serve:
        serve_multimodal_lora_v4(
            host=args.host,
            port=args.port,
            adapter_dir=Path(args.adapter_out),
            device=args.device,
        )
        return 0

    if args.judge_pair:
        res = judge_pair_multimodal_lora_v4(
            args.judge_pair[0],
            args.judge_pair[1],
            domain=args.domain,
            adapter_dir=Path(args.adapter_out),
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.train:
        res = train_multimodal_visual_taste_lora_v4(
            adapter_out=Path(args.adapter_out),
            report_out=Path(args.report_out),
            device=args.device,
            rank=args.rank,
            sft_epochs=args.sft_epochs,
            dpo_epochs=args.dpo_epochs,
            max_train_pairs=args.max_train_pairs,
            max_val_pairs=args.max_val_pairs,
            max_gen_eval=args.max_gen_eval,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
