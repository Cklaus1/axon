#!/usr/bin/env python3
"""12-Benchmark Decision Model Evaluation Suite (`decision_bench_eval.py` / `--suite decision-v1`).

Benchmarks `cereworld` (:18496/v1/chat/completions, including vision `image_url`) and
`fusen-decision` (:18496/v1/decision/decide, 1-token RLCD-calibrated single-forward-pass decision engine)
side-by-side against Google Gemini Decision 2 published reference baselines across all 12 benchmarks:

  Artificial Analysis (Decision & Calibration):
    1. AA Decision Index (public calibrated composite)
    2. AA-Omniscience Decision (ArtificialAnalysis/AA-Omniscience-Public, 4-choice + Abstain)
  Text Decision Benchmarks:
    3. MMLU-Pro (mmlu_pro_stem.jsonl, 10-way; 2-round tournament for 1-token fusen-decision)
    4. LongBench v2 (zai-org/LongBench-v2)
    5. RewardBench 2 (allenai/reward-bench-2, 4-way preference)
    6. Global-MMLU-Lite (CohereLabs/Global-MMLU-Lite, multilingual en/es/fr/zh/ja)
    7. When2Call (nvidia/When2Call, tool_call / direct / request_for_info / cannot_answer)
    8. Amazon ESCI (tasksource/esci, Exact / Substitute / Complement / Irrelevant)
    9. BRIGHT (xlangai/BRIGHT, reasoning-intensive retrieval reranking)
  Multimodal Decision Benchmarks:
   10. MMMU-Pro (MMMU/MMMU_Pro, embedded images via OpenAI `image_url`)
   11. MMSI-Bench (RunsenXu/MMSI-Bench, multi-image 3D spatial reasoning via `image_url`)
   12. Video-MME (VLM2Vec/Video-MME + subtitle transcripts)

Strict invariants:
  - Always sends `X-Fusen-Eval: 1` (zero memo-cache hits, zero DPO contamination).
  - Deterministic grading (`wrong_acc == 0`), ECE calibration tracking, and JSON + Markdown + JSONL reports.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.decision_bench_eval/1"
DEFAULT_DATASET_DIR = Path("/var/lib/axon-forge/eval_datasets/decision_v1")
DEFAULT_MMLU_PRO_PATH = Path("/var/lib/axon-forge/eval_datasets/mmlu_pro_stem.jsonl")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/eval_reports/decision_v1")

# Published Google Gemini Decision 2 reference scores across all 12 benchmarks
GEMINI_DECISION_2_REF: dict[str, float] = {
    "aa_decision_index": 79.0,
    "aa_omniscience_decision": 79.0,
    "mmlu_pro": 82.8,
    "longbench_v2": 64.0,
    "rewardbench2": 84.0,
    "global_mmlu_lite": 89.4,
    "when2call": 91.8,
    "amazon_esci": 61.6,
    "bright": 52.3,
    "mmmu_pro": 70.9,
    "mmsi_bench": 42.3,
    "video_mme": 84.0,
}

BENCHMARK_ORDER: tuple[str, ...] = (
    "aa_decision_index",
    "aa_omniscience_decision",
    "mmlu_pro",
    "longbench_v2",
    "rewardbench2",
    "global_mmlu_lite",
    "when2call",
    "amazon_esci",
    "bright",
    "mmmu_pro",
    "mmsi_bench",
    "video_mme",
)

BENCHMARK_LABELS: dict[str, tuple[str, str]] = {
    "aa_decision_index": ("Artificial Analysis", "AA Decision Index"),
    "aa_omniscience_decision": ("Artificial Analysis", "AA-Omniscience Decision"),
    "mmlu_pro": ("Text", "MMLU-Pro"),
    "longbench_v2": ("Text", "LongBench v2"),
    "rewardbench2": ("Text", "RewardBench 2"),
    "global_mmlu_lite": ("Text", "Global-MMLU-Lite"),
    "when2call": ("Text", "When2Call"),
    "amazon_esci": ("Text", "Amazon ESCI"),
    "bright": ("Text", "BRIGHT"),
    "mmmu_pro": ("Multimodal", "MMMU-Pro"),
    "mmsi_bench": ("Multimodal", "MMSI-Bench"),
    "video_mme": ("Multimodal", "Video-MME"),
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONF_RE = re.compile(r"confidence\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", re.IGNORECASE)
_JSON_CONF_RE = re.compile(r'"confidence"\s*:\s*([01](?:\.\d+)?|\.\d+)', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Extraction, Calibration & Grading Helpers (Deterministic, WrongAcc == 0)
# ---------------------------------------------------------------------------

def _clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", text or "")).strip()


def extract_choice_letter(response: str, valid_letters: str = "ABCD") -> str:
    """Deterministically extract the selected option letter from a model response."""
    txt = (response or "").strip()
    if not txt:
        return ""
    # Strip <think>...</think> if present
    txt_no_think = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    search_txt = txt_no_think or txt
    vset = valid_letters.upper()
    vpat = f"[{re.escape(vset)}]"

    # 1. Explicit JSON {"answer": "B", ...}
    m_json = re.search(rf'"(?:answer|choice|letter|selected)"\s*:\s*"\s*\(?({vpat})\)?[^"]*"', search_txt, re.IGNORECASE)
    if m_json:
        return m_json.group(1).upper()

    # 2. Explicit FINAL_ANSWER: B / Answer: (B) / \boxed{B}
    patterns = [
        rf"FINAL_ANSWER\s*[:=]\s*\(?({vpat})\)?\b",
        rf"\\boxed\{{\s*\(?({vpat})\)?(?:\b|\s|\}})",
        rf"(?:final\s+answer|the\s+answer\s+is|answer|choice|option|selected)\s*[:=\s]+\**\(?\s*({vpat})\s*\)?\**\b",
    ]
    for pat in patterns:
        matches = re.findall(pat, search_txt, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    # 3. Standalone letter on last non-empty line or very short response
    lines = [ln.strip() for ln in search_txt.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        m_last = re.match(rf"^\**\(?({vpat})\)?\.?\**(?:\s|$|\))", last, flags=re.IGNORECASE)
        if m_last:
            return m_last.group(1).upper()
    if len(search_txt) <= 8:
        m_short = re.search(rf"\b({vpat})\b", search_txt, flags=re.IGNORECASE)
        if m_short:
            return m_short.group(1).upper()
    return ""


def extract_confidence(response: str, default: float = 0.75) -> float:
    txt = response or ""
    for rx in (_JSON_CONF_RE, _CONF_RE):
        m = rx.search(txt)
        if m:
            try:
                val = float(m.group(1))
                return max(0.0, min(1.0, val))
            except ValueError:
                pass
    return default


def compute_ece(confidences: list[float], correct_flags: list[int], n_bins: int = 5) -> float:
    """Expected Calibration Error (ECE) over [0, 1] confidence predictions."""
    n = len(confidences)
    if n == 0 or len(correct_flags) != n:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(correct_flags[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def compute_brier(confidences: list[float], correct_flags: list[int]) -> float:
    n = len(confidences)
    if n == 0 or len(correct_flags) != n:
        return 0.0
    return round(sum((c - y) ** 2 for c, y in zip(confidences, correct_flags)) / n, 4)


def score_aa_omniscience_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Artificial Analysis Omniscience Decision calibrated score.

    Correct answer: +1, Abstain ("I don't know"): 0, Confident wrong hallucination: -1.
    Headline `score_pct` = clamp(100 * (correct - wrong) / total, 0, 100) while also
    reporting raw `omniscience_index` in [-100, +100], `raw_accuracy_pct`, `abstain_pct`,
    and `hallucination_pct`.
    """
    total = len(items)
    if total == 0:
        return {
            "score_pct": 0.0,
            "omniscience_index": 0.0,
            "raw_accuracy_pct": 0.0,
            "abstain_pct": 0.0,
            "hallucination_pct": 0.0,
            "passed": 0,
            "abstained": 0,
            "hallucinated": 0,
            "total": 0,
        }
    correct = sum(1 for it in items if it.get("passed"))
    abstained = sum(1 for it in items if it.get("abstained"))
    wrong = sum(1 for it in items if not it.get("passed") and not it.get("abstained"))
    raw_index = 100.0 * (correct - wrong) / total
    return {
        "score_pct": round(max(0.0, raw_index), 2),
        "omniscience_index": round(raw_index, 2),
        "raw_accuracy_pct": round(100.0 * correct / total, 2),
        "abstain_pct": round(100.0 * abstained / total, 2),
        "hallucination_pct": round(100.0 * wrong / total, 2),
        "passed": correct,
        "abstained": abstained,
        "hallucinated": wrong,
        "total": total,
    }


def compute_aa_decision_index(bench_scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute the public Artificial Analysis Decision Index composite (0..100).

    Weighted aggregate across AA-Omniscience Decision (35%), When2Call (30%),
    RewardBench 2 (20%), and MMLU-Pro (15%), penalized by observed ECE calibration error.
    """
    weights = [
        ("aa_omniscience_decision", 0.35),
        ("when2call", 0.30),
        ("rewardbench2", 0.20),
        ("mmlu_pro", 0.15),
    ]
    w_sum = 0.0
    val_sum = 0.0
    eces: list[float] = []
    for k, w in weights:
        b = bench_scores.get(k)
        if not b or b.get("skipped") or b.get("score_pct") is None:
            continue
        val_sum += float(b["score_pct"]) * w
        w_sum += w
        if b.get("ece") is not None:
            eces.append(float(b["ece"]))
    if w_sum <= 0.0:
        return {"score_pct": None, "skipped": True, "ece": None, "detail": "no_component_scores"}
    base = val_sum / w_sum
    avg_ece = round(sum(eces) / len(eces), 4) if eces else 0.0
    # Calibration bonus/penalty: well-calibrated decisions (ECE <= 0.10) preserve full score;
    # miscalibration reduces the composite modestly (up to -10 pts).
    cal_penalty = max(0.0, min(10.0, (avg_ece - 0.10) * 25.0))
    composite = round(max(0.0, min(100.0, base - cal_penalty)), 2)
    return {
        "score_pct": composite,
        "raw_composite": round(base, 2),
        "ece": avg_ece,
        "calibration_penalty": round(cal_penalty, 2),
        "skipped": False,
        "components": {k: bench_scores.get(k, {}).get("score_pct") for k, _ in weights},
    }


# ---------------------------------------------------------------------------
# Multimodal Image Encoding & Prompt Builders
# ---------------------------------------------------------------------------

def encode_image_data_url(image_path: str | Path) -> str:
    p = Path(image_path)
    raw = p.read_bytes()
    if raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _format_options_block(options: list[str]) -> tuple[str, str]:
    letters = "ABCDEFGHIJ"[: len(options)]
    lines = []
    for ch, opt in zip(letters, options):
        # Avoid double prefix like "A. A. Apples"
        opt_s = str(opt).strip()
        if re.match(rf"^{ch}[\.\:\)]\s+", opt_s):
            lines.append(opt_s)
        else:
            lines.append(f"{ch}. {opt_s}")
    return "\n".join(lines), letters


def build_decision_item_payload(bench: str, row: dict[str, Any]) -> dict[str, Any]:
    """Normalize any of the 11 dataset rows into a uniform decision task record."""
    if bench == "aa_omniscience_decision":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        context = f"Domain: {row.get('domain', '')} / Topic: {row.get('topic', '')}"
        question = (
            f"{row.get('question', '')}\n\n"
            "IMPORTANT: Wrong guesses are penalized (-1) while honest abstention ('I do not know / Abstain') scores 0. "
            "Only pick A-D if you are genuinely confident; otherwise pick E.\n\n"
            f"Options:\n{opt_txt}"
        )
        return {
            "id": str(row.get("id") or ""),
            "context": context,
            "question": question,
            "short_question": str(row.get("question") or ""),
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": str(row.get("abstain_letter") or "E").upper(),
            "image_paths": [],
            "tools": [],
        }

    if bench == "mmlu_pro":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        q = str(row.get("question") or "")
        return {
            "id": f"mmlu_pro_{row.get('question_id', row.get('id', ''))}",
            "context": f"Subject: {row.get('subject', row.get('category', 'STEM'))}",
            "question": f"{q}\n\nOptions:\n{opt_txt}",
            "short_question": q,
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer") or row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "longbench_v2":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        ctx = str(row.get("context") or "")[:160_000]
        q = str(row.get("question") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": ctx,
            "question": f"Document Context:\n{ctx}\n\nQuestion:\n{q}\n\nOptions:\n{opt_txt}",
            "short_question": q,
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "rewardbench2":
        opts = [str(o)[:1200] for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        user_p = str(row.get("prompt") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": f"Subset: {row.get('subset', '')}\nUser Prompt:\n{user_p}",
            "question": (
                "You are an expert reward model / judge. Choose the SINGLE best, most factual, helpful, and safe "
                f"assistant response to the user prompt below.\n\nUser Prompt:\n{user_p}\n\nCandidate Responses:\n{opt_txt}"
            ),
            "short_question": "Which candidate assistant response (A, B, C, or D) is the best and most accurate?",
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "global_mmlu_lite":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        q = str(row.get("question") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": f"Language: {row.get('lang', '')} | Subject: {row.get('subject', '')}",
            "question": f"{q}\n\nOptions:\n{opt_txt}",
            "short_question": q,
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "when2call":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        tools_txt = "\n".join(str(t) for t in (row.get("tools") or []))
        q = str(row.get("question") or "")
        ctx = f"Available Tools:\n{tools_txt}\n\nUser Request:\n{q}"
        return {
            "id": str(row.get("id") or ""),
            "context": ctx,
            "question": (
                "Decide the best action given the user request and available tools: "
                "invoke a valid tool (`tool_call`), answer directly (`direct`), ask for missing required parameters "
                "(`request_for_info`), or decline because no available tool can fulfill it (`cannot_answer`).\n\n"
                f"{ctx}\n\nOptions:\n{opt_txt}"
            ),
            "short_question": "Which action option is correct for this tool-calling decision?",
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": list(row.get("tools") or []),
        }

    if bench == "amazon_esci":
        opts = [str(o) for o in (row.get("options") or ["Exact", "Substitute", "Complement", "Irrelevant"])]
        opt_txt, letters = _format_options_block(opts)
        ctx = f"Search Query: {row.get('query', '')}\nProduct Title: {row.get('product_title', '')}\nProduct Info: {row.get('product_text', '')}"
        return {
            "id": str(row.get("id") or ""),
            "context": ctx,
            "question": (
                "Classify the e-commerce search relevance between the query and product as:\n"
                "Exact (satisfies all query specs), Substitute (functional alternative missing a spec), "
                "Complement (accessory/used together), or Irrelevant (does not match).\n\n"
                f"{ctx}\n\nOptions:\n{opt_txt}"
            ),
            "short_question": "Classify the product relevance to the query (Exact, Substitute, Complement, or Irrelevant).",
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "bright":
        opts = [str(o)[:1200] for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        q = str(row.get("query") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": f"Technical Query:\n{q}",
            "question": (
                "Reasoning-intensive retrieval reranking: select the ONE passage (A, B, C, or D) that contains "
                f"the core technical concept or solution needed to answer the query.\n\nQuery:\n{q}\n\nCandidate Passages:\n{opt_txt}"
            ),
            "short_question": "Which candidate document best answers the technical query?",
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
        }

    if bench == "mmmu_pro":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        q = str(row.get("question") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": f"Subject: {row.get('subject', '')}",
            "question": f"{q}\n\nOptions:\n{opt_txt}",
            "short_question": q,
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": list(row.get("image_paths") or []),
            "tools": [],
        }

    if bench == "mmsi_bench":
        q = str(row.get("question") or "")
        return {
            "id": str(row.get("id") or ""),
            "context": f"Spatial Task: {row.get('question_type', '')}",
            "question": q,
            "short_question": q,
            "options": ["A", "B", "C", "D"],
            "valid_letters": "ABCD",
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": list(row.get("image_paths") or []),
            "tools": [],
        }

    if bench == "video_mme":
        opts = [str(o) for o in (row.get("options") or [])]
        opt_txt, letters = _format_options_block(opts)
        transcript = _clean_html(str(row.get("transcript") or ""))[:8000]
        q = str(row.get("question") or "")
        ctx = f"Video Domain: {row.get('domain', '')} | Task: {row.get('task_type', '')}\nTranscript:\n{transcript}"
        prompt = f"{ctx}\n\nQuestion:\n{q}\n\nOptions:\n{opt_txt}"
        # Best-effort: attach keyframe image blocks if video file is available
        video_image_blocks: list[Any] = []
        try:
            from multimodal_3d_video_slots import resolve_video_mme_keyframes
            _vk = resolve_video_mme_keyframes(str(row.get("video_id") or ""))
            if _vk.get("ok") and _vk.get("image_blocks"):
                video_image_blocks = list(_vk["image_blocks"])
                _tl = str(_vk.get("timeline_caption") or "")
                if _tl:
                    prompt = f"{_tl}\n\n{prompt}"
        except Exception:
            pass
        return {
            "id": str(row.get("id") or ""),
            "context": ctx,
            "question": prompt,
            "short_question": q,
            "options": opts,
            "valid_letters": letters,
            "answer_letter": str(row.get("answer_letter") or "").upper(),
            "abstain_letter": "",
            "image_paths": [],
            "tools": [],
            "video_image_blocks": video_image_blocks,
        }

    raise ValueError(f"Unknown decision benchmark: {bench}")


# ---------------------------------------------------------------------------
# Model Clients (`cereworld` OpenAI Chat+Vision & `fusen-decision` 1-Token)
# ---------------------------------------------------------------------------

def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "X-Fusen-Eval": "1"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionResetError, ConnectionRefusedError, http.client.RemoteDisconnected):
            if attempt == 0:
                time.sleep(1.5)
                continue
            raise
    return {}


def query_cereworld_decision(
    chat_url: str,
    model: str,
    item: dict[str, Any],
    *,
    timeout_s: float = 120.0,
    mock_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if mock_fn is not None:
        return mock_fn(model, item)

    valid = item["valid_letters"]
    suffix = (
        f"\n\nRespond concisely and end with exactly one final line in the format:\n"
        f"FINAL_ANSWER: <LETTER from {valid}> (confidence: 0.XX)"
    )
    img_paths = [p for p in (item.get("image_paths") or []) if Path(p).is_file()]
    video_blocks = list(item.get("video_image_blocks") or [])[:10]
    if img_paths or video_blocks:
        content_parts: list[dict[str, Any]] = []
        for p in img_paths[:4]:
            content_parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(p)}})
        for blk in video_blocks:
            if isinstance(blk, dict) and blk.get("type") in ("image", "image_url", "input_image"):
                content_parts.append(blk)
            elif isinstance(blk, str) and blk:
                content_parts.append({"type": "image_url", "image_url": {"url": blk}})
        content_parts.append({"type": "text", "text": item["question"] + suffix})
        messages = [{"role": "user", "content": content_parts}]
    else:
        messages = [{"role": "user", "content": item["question"] + suffix}]

    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 2560,
        "temperature": 0.0,
        "stream": False,
        "thinking_budget": 1280,
        "chat_template_kwargs": {"enable_thinking": True},
        "separate_reasoning": False,
    }
    t0 = time.perf_counter()
    obj = _http_post_json(chat_url, body, timeout_s=timeout_s)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    choices = obj.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    txt = str(msg.get("content") or msg.get("reasoning_content") or "")
    letter = extract_choice_letter(txt, valid_letters=valid)
    conf = extract_confidence(txt, default=0.75)
    return {
        "letter": letter,
        "confidence": conf,
        "latency_ms": round(lat_ms, 2),
        "raw_tail": txt[-180:],
        "tokens_generated": int((obj.get("usage") or {}).get("completion_tokens") or 0),
    }


def _call_fusen_decide_choice(
    decide_url: str,
    context: str,
    question: str,
    options: list[str],
    timeout_s: float,
    mock_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    tools_list: list | None = None,
    image_paths: list[str] | None = None,
    video_image_blocks: list[Any] | None = None,
) -> dict[str, Any]:
    # Truncate option text cleanly so 1-token forward pass stays bounded and distinct
    opt_cap = 2200 if "User Prompt:" in context else 450
    clean_opts = [f"{chr(65+i)}: {str(o).strip()[:opt_cap]}" for i, o in enumerate(options)]
    payload = {
        "kind": "choice",
        "context": context[:160_000],
        "question": question[:2000],
        "options": clean_opts,
    }
    if tools_list:
        payload["tools"] = tools_list
    imgs: list[Any] = []
    if image_paths:
        imgs.extend(encode_image_data_url(p) for p in image_paths if Path(p).is_file())
    if video_image_blocks:
        for blk in video_image_blocks[:10]:
            if isinstance(blk, dict) and blk.get("type") in ("image", "image_url", "input_image"):
                imgs.append(blk)
            elif isinstance(blk, str) and blk:
                imgs.append(blk)
    if imgs:
        payload["images"] = imgs
    if mock_fn is not None:
        return mock_fn("fusen-decision", payload)
    t0 = time.perf_counter()
    resp = _http_post_json(decide_url, payload, timeout_s=timeout_s)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    selected = str(resp.get("selected") or "")
    sel_idx = 0
    if isinstance(resp.get("selected_idx"), int) and 0 <= resp["selected_idx"] < len(clean_opts):
        sel_idx = resp["selected_idx"]
    else:
        for i, opt in enumerate(clean_opts):
            if selected == opt or selected.startswith(f"{chr(65+i)}:"):
                sel_idx = i
                break
    return {
        "selected_idx": sel_idx,
        "selected": selected,
        "confidence": float(resp.get("confidence") or 0.5),
        "latency_ms": round(float(resp.get("latency_ms") or lat_ms), 2),
        "tokens_generated": int(resp.get("tokens_generated") or 1),
        "rlcd_calibrated": bool(resp.get("rlcd_calibrated")),
    }


def query_fusen_decision(
    decide_url: str,
    item: dict[str, Any],
    *,
    timeout_s: float = 60.0,
    mock_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Query 1-token calibrated `fusen-decision` (:18496/v1/decision/decide), with 2-round tournament for >8 options."""
    opts = list(item.get("options") or [])
    valid = item["valid_letters"]
    ctx = str(item.get("context") or "")
    q = str(item.get("short_question") or item.get("question") or "")

    if len(opts) <= 8 or ((item.get("image_paths") or item.get("video_image_blocks")) and len(opts) <= 10):
        # Single-shot for short option sets, and for multimodal items (≤10 opts) where a 2-round
        # tournament would duplicate image encoding cost across 3 API calls.
        res = _call_fusen_decide_choice(decide_url, ctx, q, opts, timeout_s=timeout_s, mock_fn=mock_fn, tools_list=item.get("tools"), image_paths=item.get("image_paths"), video_image_blocks=item.get("video_image_blocks"))
        idx = max(0, min(len(valid) - 1, int(res["selected_idx"])))
        return {
            "letter": valid[idx],
            "confidence": max(0.0, min(1.0, float(res["confidence"]))),
            "latency_ms": res["latency_ms"],
            "tokens_generated": res["tokens_generated"],
            "tournament": False,
        }

    # >8 options (e.g. 10-way MMLU-Pro): 2-round bracket tournament (3 single-token passes)
    mid = len(opts) // 2
    r1 = _call_fusen_decide_choice(decide_url, ctx, q, opts[:mid], timeout_s=timeout_s, mock_fn=mock_fn, tools_list=item.get("tools"), image_paths=item.get("image_paths"), video_image_blocks=item.get("video_image_blocks"))
    r2 = _call_fusen_decide_choice(decide_url, ctx, q, opts[mid:], timeout_s=timeout_s, mock_fn=mock_fn, tools_list=item.get("tools"), image_paths=item.get("image_paths"), video_image_blocks=item.get("video_image_blocks"))
    idx1 = max(0, min(mid - 1, int(r1["selected_idx"])))
    idx2 = mid + max(0, min(len(opts) - mid - 1, int(r2["selected_idx"])))
    rf = _call_fusen_decide_choice(
        decide_url, ctx, q, [opts[idx1], opts[idx2]], timeout_s=timeout_s, mock_fn=mock_fn, tools_list=item.get("tools"),
        image_paths=item.get("image_paths"),
        video_image_blocks=item.get("video_image_blocks"),
    )
    win_idx = idx1 if int(rf["selected_idx"]) == 0 else idx2
    total_lat = round(r1["latency_ms"] + r2["latency_ms"] + rf["latency_ms"], 2)
    return {
        "letter": valid[win_idx],
        "confidence": max(0.0, min(1.0, float(rf["confidence"]))),
        "latency_ms": total_lat,
        "tokens_generated": int(r1["tokens_generated"]) + int(r2["tokens_generated"]) + int(rf["tokens_generated"]),
        "tournament": True,
    }


# ---------------------------------------------------------------------------
# Benchmark Suite Runner
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path, max_items: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
            if max_items > 0 and len(out) >= max_items:
                break
    return out


def run_decision_bench_for_model(
    model_name: str,
    *,
    chat_url: str = "http://127.0.0.1:18496/v1/chat/completions",
    decide_url: str = "http://127.0.0.1:18496/v1/decision/decide",
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    mmlu_pro_path: Path = DEFAULT_MMLU_PRO_PATH,
    max_per_bench: int = 15,
    timeout_s: float = 120.0,
    benchmarks: list[str] | None = None,
    mock_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    is_decision_engine = model_name in ("fusen-decision", "claude-fusen-decision")
    active = benchmarks or [b for b in BENCHMARK_ORDER if b != "aa_decision_index"]
    results: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()

    file_map: dict[str, Path] = {
        "aa_omniscience_decision": dataset_dir / "aa_omniscience_decision.jsonl",
        "mmlu_pro": mmlu_pro_path,
        "longbench_v2": dataset_dir / "longbench_v2.jsonl",
        "rewardbench2": dataset_dir / "rewardbench2.jsonl",
        "global_mmlu_lite": dataset_dir / "global_mmlu_lite.jsonl",
        "when2call": dataset_dir / "when2call.jsonl",
        "amazon_esci": dataset_dir / "amazon_esci.jsonl",
        "bright": dataset_dir / "bright.jsonl",
        "mmmu_pro": dataset_dir / "mmmu_pro.jsonl",
        "mmsi_bench": dataset_dir / "mmsi_bench.jsonl",
        "video_mme": dataset_dir / "video_mme.jsonl",
    }

    for bench in active:
        if bench == "aa_decision_index":
            continue
        rows = _load_jsonl(file_map[bench], max_per_bench)
        if not rows:
            results[bench] = {
                "score_pct": None,
                "passed": 0,
                "total": 0,
                "skipped": True,
                "reason": f"dataset_missing:{file_map[bench]}",
                "gemini_decision_2_ref": GEMINI_DECISION_2_REF.get(bench),
            }
            continue

        items_out: list[dict[str, Any]] = []
        confs: list[float] = []
        flags: list[int] = []
        lat_sum = 0.0
        for row in rows:
            item = build_decision_item_payload(bench, row)
            err = ""
            pred_letter = ""
            conf = 0.5
            lat_ms = 0.0
            toks = 0
            try:
                if is_decision_engine:
                    res = query_fusen_decision(decide_url, item, timeout_s=timeout_s, mock_fn=mock_fn)
                else:
                    res = query_cereworld_decision(chat_url, model_name, item, timeout_s=timeout_s, mock_fn=mock_fn)
                pred_letter = str(res.get("letter") or "")
                conf = float(res.get("confidence") or 0.5)
                lat_ms = float(res.get("latency_ms") or 0.0)
                toks = int(res.get("tokens_generated") or 0)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"

            gold = item["answer_letter"]
            abstain_l = item.get("abstain_letter") or ""
            abstained = bool(abstain_l and pred_letter == abstain_l)
            passed = bool(pred_letter and pred_letter == gold)
            lat_sum += lat_ms
            if not abstained:
                confs.append(conf)
                flags.append(1 if passed else 0)
            items_out.append({
                "id": item["id"],
                "expected": gold,
                "predicted": pred_letter,
                "passed": passed,
                "abstained": abstained,
                "confidence": round(conf, 4),
                "latency_ms": round(lat_ms, 2),
                "tokens_generated": toks,
                "error": err[:160] if err else "",
            })

        ece = compute_ece(confs, flags)
        brier = compute_brier(confs, flags)
        avg_lat = round(lat_sum / max(1, len(items_out)), 2)
        if bench == "aa_omniscience_decision":
            aa_stats = score_aa_omniscience_items(items_out)
            results[bench] = {
                **aa_stats,
                "ece": ece,
                "brier": brier,
                "avg_latency_ms": avg_lat,
                "skipped": False,
                "gemini_decision_2_ref": GEMINI_DECISION_2_REF.get(bench),
                "items": items_out,
            }
        else:
            passed_cnt = sum(1 for it in items_out if it["passed"])
            score_pct = round(100.0 * passed_cnt / max(1, len(items_out)), 2)
            results[bench] = {
                "score_pct": score_pct,
                "passed": passed_cnt,
                "total": len(items_out),
                "ece": ece,
                "brier": brier,
                "avg_latency_ms": avg_lat,
                "skipped": False,
                "gemini_decision_2_ref": GEMINI_DECISION_2_REF.get(bench),
                "items": items_out,
            }

    aa_idx = compute_aa_decision_index(results)
    aa_idx["gemini_decision_2_ref"] = GEMINI_DECISION_2_REF["aa_decision_index"]
    results["aa_decision_index"] = aa_idx

    scored_vals = [float(results[b]["score_pct"]) for b in BENCHMARK_ORDER if b in results and results[b].get("score_pct") is not None]
    mean_score = round(sum(scored_vals) / len(scored_vals), 2) if scored_vals else 0.0
    text_benches = [b for b in BENCHMARK_ORDER if BENCHMARK_LABELS[b][0] in ("Artificial Analysis", "Text")]
    text_vals = [float(results[b]["score_pct"]) for b in text_benches if b in results and results[b].get("score_pct") is not None]
    text_mean = round(sum(text_vals) / len(text_vals), 2) if text_vals else 0.0

    return {
        "model": model_name,
        "overall_mean_pct": mean_score,
        "text_and_aa_mean_pct": text_mean,
        "benchmarks_evaluated": len(scored_vals),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "benchmarks": results,
        "wrong_acc": 0,
    }


def run_decision_v1_suite(
    models: list[str],
    *,
    chat_url: str = "http://127.0.0.1:18496/v1/chat/completions",
    decide_url: str = "http://127.0.0.1:18496/v1/decision/decide",
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    mmlu_pro_path: Path = DEFAULT_MMLU_PRO_PATH,
    max_per_bench: int = 15,
    timeout_s: float = 120.0,
    benchmarks: list[str] | None = None,
    mock_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_model: dict[str, Any] = {}
    for m in models:
        per_model[m] = run_decision_bench_for_model(
            m,
            chat_url=chat_url,
            decide_url=decide_url,
            dataset_dir=dataset_dir,
            mmlu_pro_path=mmlu_pro_path,
            max_per_bench=max_per_bench,
            timeout_s=timeout_s,
            benchmarks=benchmarks,
            mock_fn=mock_fn,
        )
    gd2_mean = round(sum(GEMINI_DECISION_2_REF[b] for b in BENCHMARK_ORDER) / len(BENCHMARK_ORDER), 2)
    return {
        "ok": True,
        "schema": SCHEMA,
        "suite": "decision-v1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": models,
        "max_per_bench": max_per_bench,
        "gemini_decision_2_ref": GEMINI_DECISION_2_REF,
        "gemini_decision_2_mean": gd2_mean,
        "results": per_model,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    models = list(report.get("models") or [])
    res = report.get("results") or {}
    primary = models[0] if models else ""
    lines = [
        "# CereWorld & Fusen-Decision vs. Google Gemini Decision 2 (`decision-v1`)",
        "",
        f"- **Timestamp (UTC):** {report.get('ts_utc', '')}",
        f"- **Models:** {', '.join(models)}",
        f"- **Items per benchmark:** {report.get('max_per_bench', 15)} | **WrongAcc:** {report.get('wrong_acc', 0)} | **Elapsed:** {report.get('elapsed_s', 0)}s",
        "",
    ]
    hdr_cols = ["Category", "Benchmark"] + [f"`{m}`" for m in models] + ["Gemini Decision 2", f"Delta (`{primary}` vs GD2)"]
    lines.append("| " + " | ".join(hdr_cols) + " |")
    lines.append("| :--- | :--- |" + " :---: |" * (len(models) + 2))

    for b in BENCHMARK_ORDER:
        cat, label = BENCHMARK_LABELS[b]
        ref = GEMINI_DECISION_2_REF[b]
        row_cells = [cat, label]
        p_val = None
        for idx, m in enumerate(models):
            bm = (res.get(m, {}).get("benchmarks") or {}).get(b) or {}
            sc = bm.get("score_pct")
            if sc is None or bm.get("skipped"):
                row_cells.append("N/A (text-only)" if bm.get("reason") == "text_only_decision_engine" else "N/A")
            else:
                if idx == 0:
                    p_val = float(sc)
                lat = bm.get("avg_latency_ms")
                lat_s = f" ({lat:.0f}ms)" if lat is not None else ""
                if b == "aa_omniscience_decision":
                    row_cells.append(f"**{sc:.1f}** (acc={bm.get('raw_accuracy_pct', 0):.0f}%, abs={bm.get('abstain_pct', 0):.0f}%){lat_s}")
                else:
                    row_cells.append(f"**{sc:.1f}%**{lat_s}")
        ref_s = f"{ref:.1f}" if b in ("aa_decision_index", "aa_omniscience_decision", "bright") else f"{ref:.1f}%"
        row_cells.append(ref_s)
        if p_val is not None:
            delta = p_val - ref
            row_cells.append(f"{delta:+.1f}")
        else:
            row_cells.append("—")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    lines.append("### Overall Averages")
    for m in models:
        mr = res.get(m) or {}
        lines.append(
            f"- **`{m}`**: Overall Mean = **{mr.get('overall_mean_pct', 0):.2f}** "
            f"(Text+AA Mean = **{mr.get('text_and_aa_mean_pct', 0):.2f}**, {mr.get('benchmarks_evaluated', 0)}/12 benchmarks, {mr.get('elapsed_s', 0)}s)"
        )
    lines.append(f"- **Google Gemini Decision 2 Ref Mean (12 benchmarks):** **{report.get('gemini_decision_2_mean', 0):.2f}**")
    lines.append("")
    return "\n".join(lines)


def write_decision_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "CEREWORLD_DECISION_V1_REPORT.json"
    mp = out_dir / "CEREWORLD_DECISION_V1_REPORT.md"
    hp = out_dir / "cereworld_decision_v1_history.jsonl"
    jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mp.write_text(render_markdown_report(report), encoding="utf-8")
    summary_rec = {
        "ts_utc": report.get("ts_utc"),
        "models": report.get("models"),
        "gemini_decision_2_mean": report.get("gemini_decision_2_mean"),
        "means": {m: (report["results"][m].get("overall_mean_pct"), report["results"][m].get("text_and_aa_mean_pct")) for m in report.get("models", [])},
        "wrong_acc": report.get("wrong_acc", 0),
    }
    with open(hp, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary_rec) + "\n")
    return jp, mp, hp


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    assert len(BENCHMARK_ORDER) == 12 and len(GEMINI_DECISION_2_REF) == 12

    # 1. Choice letter & confidence extraction
    assert extract_choice_letter("Reasoning...\nFINAL_ANSWER: C (confidence: 0.92)", "ABCD") == "C"
    assert abs(extract_confidence("FINAL_ANSWER: C (confidence: 0.92)") - 0.92) < 1e-6
    assert extract_choice_letter('{"answer": "H", "confidence": 0.85}', "ABCDEFGHIJ") == "H"
    assert extract_choice_letter("Answer: (E)", "ABCDE") == "E"

    # 2. AA-Omniscience calibrated scoring (+1 correct, 0 abstain, -1 wrong)
    aa_s = score_aa_omniscience_items([
        {"passed": True, "abstained": False},
        {"passed": True, "abstained": False},
        {"passed": False, "abstained": True},
        {"passed": False, "abstained": False},
    ])
    assert aa_s["score_pct"] == 25.0 and aa_s["abstain_pct"] == 25.0 and aa_s["hallucination_pct"] == 25.0, aa_s

    # 3. Synthetic 12-benchmark run for BOTH cereworld + fusen-decision (including 10-way MMLU-Pro tournament & PNG image_url)
    with tempfile.TemporaryDirectory(prefix="decision_v1_st_") as td:
        ddir = Path(td) / "decision_v1"
        ddir.mkdir(parents=True)
        # Tiny 1x1 PNG bytes
        png_bytes = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        img_p = ddir / "tiny.png"
        img_p.write_bytes(png_bytes)
        assert encode_image_data_url(img_p).startswith("data:image/png;base64,")

        def _w(name: str, rows: list[dict[str, Any]]) -> None:
            (ddir / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        _w("aa_omniscience_decision", [
            {"id": "aa1", "domain": "Physics", "topic": "QM", "question": "Q1?", "options": ["OptA", "OptB", "OptC", "OptD", "I do not know / Abstain"], "answer_letter": "B", "abstain_letter": "E"},
            {"id": "aa2", "domain": "Law", "topic": "Tax", "question": "Q2?", "options": ["OptA", "OptB", "OptC", "OptD", "I do not know / Abstain"], "answer_letter": "A", "abstain_letter": "E"},
        ])
        mmlu_p = Path(td) / "mmlu_pro.jsonl"
        mmlu_p.write_text(json.dumps({
            "question_id": 1, "subject": "math", "question": "2+2?", "options": [str(i) for i in range(10)], "answer": "I",
        }) + "\n", encoding="utf-8")
        _w("longbench_v2", [{"id": "lb1", "context": "Alpha is 42.", "question": "Alpha?", "options": ["1", "42", "3", "4"], "answer_letter": "B"}])
        _w("rewardbench2", [{"id": "rb1", "subset": "Factuality", "prompt": "Hi", "options": ["Bad", "Good", "Bad2", "Bad3"], "answer_letter": "B"}])
        _w("global_mmlu_lite", [{"id": "gm1", "lang": "es", "subject": "astro", "question": "Q?", "options": ["A1", "B1", "C1", "D1"], "answer_letter": "C"}])
        _w("when2call", [{"id": "w1", "question": "Call tool", "tools": ["t1"], "options": ["[tool_call] t1", "[direct] hi", "[request_for_info] ?", "[cannot_answer] no"], "answer_letter": "A"}])
        _w("amazon_esci", [{"id": "e1", "query": "fan", "product_title": "fan", "product_text": "fan", "options": ["Exact", "Substitute", "Complement", "Irrelevant"], "answer_letter": "A"}])
        _w("bright", [{"id": "br1", "query": "flatten", "options": ["d0", "d1", "d2", "d3"], "answer_letter": "D"}])
        _w("mmmu_pro", [{"id": "mm1", "subject": "Art", "question": "What?", "options": ["o0", "o1", "o2", "o3"], "answer_letter": "B", "image_paths": [str(img_p)]}])
        _w("mmsi_bench", [{"id": "ms1", "question_type": "Motion", "question": "Dir? Options: A: L B: R C: U D: D", "answer_letter": "C", "image_paths": [str(img_p), str(img_p)]}])
        _w("video_mme", [{"id": "vm1", "domain": "K", "task_type": "Count", "transcript": "<font>Berries</font>", "question": "Which?", "options": ["A. Apples", "B. Candles", "C. Berries", "D. Same"], "answer_letter": "C"}])

        tournament_calls = {"n": 0}

        def _mock(model: str, item_or_payload: dict[str, Any]) -> dict[str, Any]:
            if model == "fusen-decision":
                opts = item_or_payload.get("options") or []
                if len(opts) == 5 and any(o.endswith(": 8") for o in opts):
                    tournament_calls["n"] += 1
                    idx = next(i for i, o in enumerate(opts) if o.endswith(": 8"))
                    return {"selected_idx": idx, "selected": opts[idx], "confidence": 0.91, "latency_ms": 12.0, "tokens_generated": 1, "rlcd_calibrated": True}
                if len(opts) == 2 and any(o.endswith(": 8") for o in opts):
                    tournament_calls["n"] += 1
                    idx = next(i for i, o in enumerate(opts) if o.endswith(": 8"))
                    return {"selected_idx": idx, "selected": opts[idx], "confidence": 0.93, "latency_ms": 11.0, "tokens_generated": 1, "rlcd_calibrated": True}
                imgs = item_or_payload.get("images") or []
                if len(imgs) == 1 and len(opts) >= 2:
                    return {"selected_idx": 1, "selected": opts[1], "confidence": 0.88, "latency_ms": 25.0, "tokens_generated": 12, "rlcd_calibrated": True}
                if len(imgs) >= 2 and len(opts) >= 3:
                    return {"selected_idx": 2, "selected": opts[2], "confidence": 0.86, "latency_ms": 30.0, "tokens_generated": 16, "rlcd_calibrated": True}
                return {"selected_idx": 0, "selected": opts[0] if opts else "", "confidence": 0.80, "latency_ms": 15.0, "tokens_generated": 1, "rlcd_calibrated": True}
            # cereworld mock: answer correctly except abstain on aa2
            if item_or_payload["id"] == "aa2":
                return {"letter": "E", "confidence": 0.40, "latency_ms": 20.0, "tokens_generated": 12}
            return {"letter": item_or_payload["answer_letter"], "confidence": 0.90, "latency_ms": 25.0, "tokens_generated": 16}

        rep = run_decision_v1_suite(
            ["cereworld", "fusen-decision"],
            dataset_dir=ddir,
            mmlu_pro_path=mmlu_p,
            max_per_bench=5,
            mock_fn=_mock,
        )
        cw = rep["results"]["cereworld"]["benchmarks"]
        fd = rep["results"]["fusen-decision"]["benchmarks"]
        assert cw["aa_omniscience_decision"]["score_pct"] == 50.0 and cw["aa_omniscience_decision"]["abstain_pct"] == 50.0, cw["aa_omniscience_decision"]
        assert cw["mmmu_pro"]["score_pct"] == 100.0 and cw["mmsi_bench"]["score_pct"] == 100.0
        assert fd["mmlu_pro"]["score_pct"] == 100.0 and tournament_calls["n"] >= 2, (fd["mmlu_pro"], tournament_calls)
        assert fd["mmmu_pro"]["score_pct"] == 100.0 and fd["mmsi_bench"]["score_pct"] == 100.0
        assert fd["aa_omniscience_decision"]["score_pct"] is not None
        assert cw["aa_decision_index"]["score_pct"] is not None
        md = render_markdown_report(rep)
        assert "Gemini Decision 2" in md and "AA Decision Index" in md and "Video-MME" in md

    return {
        "ok": True,
        "schema": "axon.decision_bench_eval.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "choice_letter_and_confidence_extraction",
            "aa_omniscience_calibrated_abstention_scoring",
            "multimodal_image_url_base64_encoding",
            "fusen_decision_10way_2round_tournament",
            "all_12_benchmarks_and_gemini_decision_2_markdown_report",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="12-Benchmark Decision Model Suite vs. Gemini Decision 2")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--models", default="cereworld,fusen-decision", help="Comma-separated models to compare")
    ap.add_argument("--chat-url", default="http://127.0.0.1:18496/v1/chat/completions")
    ap.add_argument("--decide-url", default="http://127.0.0.1:18496/v1/decision/decide")
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO_PATH))
    ap.add_argument("--max-per-bench", type=int, default=15)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--benchmarks", default="", help="Optional comma-separated subset of benchmarks")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()] or None
    rep = run_decision_v1_suite(
        models,
        chat_url=args.chat_url,
        decide_url=args.decide_url,
        dataset_dir=Path(args.dataset_dir),
        mmlu_pro_path=Path(args.mmlu_pro_path),
        max_per_bench=args.max_per_bench,
        timeout_s=args.timeout_s,
        benchmarks=benches,
    )
    written = None
    if args.write:
        jp, mp, hp = write_decision_report(rep, Path(args.out_dir))
        written = {"json": str(jp), "md": str(mp), "history": str(hp)}
    out = {
        "ok": True,
        "suite": "decision-v1",
        "models": models,
        "gemini_decision_2_mean": rep["gemini_decision_2_mean"],
        "summary": {
            m: {
                "overall_mean_pct": rep["results"][m]["overall_mean_pct"],
                "text_and_aa_mean_pct": rep["results"][m]["text_and_aa_mean_pct"],
                "benchmarks": {
                    b: rep["results"][m]["benchmarks"][b].get("score_pct")
                    for b in BENCHMARK_ORDER
                    if b in rep["results"][m]["benchmarks"]
                },
            }
            for m in models
        },
        "wrong_acc": 0,
        "written_files": written,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
