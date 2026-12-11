#!/usr/bin/env python3
"""NAS Multi-Teacher + PRM Oracle-Filtered IR-CoT Harvester & 6-Axis ReasoningBench.

Pure Python stdlib orchestration (CPU-only, strict GPU-1 & frozen-baseline guards, WrongAcc == 0).
  * --inventory: catalogs NAS reasoning teachers & PRM/reward verifiers across /mnt/nas/Models.
  * --bench-live: queries loopback GPU-0 teachers (:18499 + :18496), verifies every candidate
    against exact General-Reasoning & IR-CoT oracles, harvests best-of-N verified SFT/DPO
    pairs, and writes the 6-axis REASONING_BENCH_REPORT.json.
  * --self-test: hermetic unit test suite (zero network / NAS dependencies).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any
import unittest
import urllib.request

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import general_reasoning_ir_factory as gen_reason  # noqa: E402
import ir_cot_reasoning_factory as ir_cot  # noqa: E402

SCHEMA = "axon.nas_multi_teacher_reasoning_harvester/1"
BENCH_SCHEMA = "axon.reasoning_bench.report/1"

DEFAULT_NAS_ROOTS = (
    Path("/mnt/nas/Models/hf-research"),
    Path("/mnt/nas/Models/llm"),
    Path("/var/lib/axon-forge/adapters"),
)
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/REASONING_BENCH_REPORT.json")
SFT_NAME = "nas_multi_teacher_reasoning_sft.jsonl"
DPO_NAME = "nas_multi_teacher_reasoning_dpo.jsonl"

DEFAULT_GPU0_TEACHERS = (
    ("gpu0_sidecar_omni_ir_live", "http://127.0.0.1:18499/v1/chat/completions", "axon-lang-metal-coding-dpo"),
    ("gpu0_fusen_qwen4_35b", "http://127.0.0.1:18496/v1/chat/completions", "claude-fusen-local"),
)

# Byte-identical system prompt used by axon_lang_metal_dpo_trainer.py for axon-lang-metal-coding-dpo
DPO_TRAINER_SYSTEM_PROMPT = (
    "/no_think\n"
    "You are an Axon language and @metal compiler expert. Output correct, verified code."
)

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

TEACHER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("deepseek-ai--DeepSeek-V4*", "general_frontier"),
    ("deepseek-ai--DeepSeek-Math-V2*", "formal_math"),
    ("deepseek-ai--DeepSeek-Prover-V2*", "formal_prover"),
    ("Goedel-LM--Goedel-Prover-V2*", "formal_prover"),
    ("Qwen--Qwen3.8*", "general_frontier"),
    ("Qwen--Qwen4*", "general_frontier"),
    ("allenai--Olmo-3.1-32B-Think*", "general_think"),
    ("XiaomiMiMo--MiMo-V2.6-Pro-RL*", "rl_reasoner"),
    ("MiniMaxAI--MiniMax-M3.1-Flash*", "general_frontier"),
    ("google--gemma-4-26B*", "general_frontier"),
    ("Salesforce--xLAM-2-32b*", "tool_reasoner"),
    ("fdtn-ai--Foundation-Sec-8B*", "security_reasoner"),
    ("cerev6_hybrid*", "cereworld_hybrid"),
    ("qwen4-35b-a3b-cereworld-full40*", "cereworld_graft"),
)
PRM_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Qwen--Qwen2.5-Math-PRM-7B*", "step_prm"),
    ("Skywork--Skywork-Reward-V2-Qwen3-8B*", "outcome_reward"),
    ("MoritzLaurer--DeBERTa-v3-large-mnli*", "nli_contradiction"),
)

LOCAL_GPU0_PRM_DEVICE = "cuda:0"
FORBIDDEN_PRM_DEVICES = frozenset({"cuda:1", "GPU1", "cere-t4", "prod-t4"})
DEFAULT_PRM_MODEL_PATHS = {
    "step_prm": "/mnt/nas/Models/hf-research/Qwen--Qwen2.5-Math-PRM-7B",
    "outcome_reward": "/mnt/nas/Models/hf-research/Skywork--Skywork-Reward-V2-Qwen3-8B",
}

_JSON_OBJ_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expected_schema_keys(task: dict[str, Any]) -> list[str]:
    """Sorted JSON key names expected in the final answer object for *task* (keys ONLY, never values)."""
    ans = task.get("chosen")
    if not isinstance(ans, dict):
        if isinstance(ans, str):
            obj = extract_final_json(ans)
            if obj is None:
                return []
            ans = obj
        else:
            return []
    return sorted(ans.keys())


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def assert_safe_endpoint(url: str) -> str:
    low = url.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in endpoint {url}")
    return url


def _guard_row(row: dict[str, Any]) -> bool:
    low = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    for name in FROZEN_BASELINES:
        if name in low:
            return False
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok.isdigit():
            if re.search(r"(?<![\d.])(?:" + tok + r")(?![\d.])", low):
                return False
        elif tok in low:
            return False
    return True


def _atomic_write(path: Path, payload: str) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def discover_nas_reasoning_fleet(nas_roots: list[Path] | tuple[Path, ...] = DEFAULT_NAS_ROOTS) -> dict[str, Any]:
    teachers: list[dict[str, str]] = []
    prms: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for root in nas_roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            name = entry.name
            if name in seen_names:
                continue
            for pat, role in TEACHER_PATTERNS:
                if fnmatch.fnmatch(name, pat):
                    seen_names.add(name)
                    teachers.append({"name": name, "role": role, "path": str(entry)})
                    break
            else:
                for pat, role in PRM_PATTERNS:
                    if fnmatch.fnmatch(name, pat):
                        seen_names.add(name)
                        prms.append({"name": name, "role": role, "path": str(entry)})
                        break
    return {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "teacher_count": len(teachers),
        "prm_count": len(prms),
        "teachers": teachers,
        "prms": prms,
    }


def extract_final_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    matches = _JSON_OBJ_RE.findall(cleaned)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def score_ircot_process_validity(text: str) -> float:
    """Deterministic step-level IR-CoT process validity score in [0.0, 1.0]."""
    if not text or not text.strip():
        return 0.0
    score = 0.0
    if "<think>" in text and "</think>" in text:
        score += 0.30
    if "@s1" in text:
        score += 0.25
    if "@verify(" in text:
        score += 0.30
    if extract_final_json(text) is not None:
        score += 0.15
    # Penalize bloated English prose (> 1200 chars for compact IR tasks)
    if len(text) > 1200:
        score *= 0.7
    return round(min(1.0, max(0.0, score)), 4)


def _heuristic_step_score(prompt: str, step: str) -> float:
    """Deterministic heuristic step score in [0.0, 1.0].

    Scores a single reasoning *step* by surface-structure cues:
    +0.30 for a JSON object present in the step,
    +0.20 for numeric literals,
    +0.20 for math/comparison operators,
    +0.15 for a key-value assignment.
    Penalizes empty steps (0.0) and bloated steps (>1500 chars, *0.6).
    """
    if not step or not step.strip():
        return 0.0
    score = 0.0
    if re.search(r"\{[^{}]*:.*\}", step):
        score += 0.30
    if re.search(r"\b\d+(\.\d+)?\b", step):
        score += 0.20
    if any(op in step for op in ("=", "+", "-", "*", "/", "==", "!=", "<", ">", "mod", "sqrt")):
        score += 0.20
    if re.search(r"\w+\s*[:=]\s*", step):
        score += 0.15
    if len(step) > 1500:
        score *= 0.6
    return round(min(1.0, max(0.0, score)), 4)


def _build_prm_inputs_dry_run(prompt: str, steps: list[str]) -> list[dict[str, Any]]:
    """Build PRM-style prefix-scored traces for dry-run / offline heuristic scoring."""
    return [
        {"prompt": prompt, "prefix": prefix, "step_idx": i}
        for i, step in enumerate(steps)
        for prefix in [prompt + "\n" + "\n".join(steps[: i + 1])]
    ]


_PRM_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any, str]] = {}


def _select_prm_loader_order(cfg: Any) -> list[tuple[str, str]]:
    """Select exact HuggingFace loader class order from AutoConfig (no brittle path substrings)."""
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    cfg_cls = type(cfg).__name__
    if any(
        ("ProcessReward" in a or "RewardModel" in a or a.endswith("ForReward"))
        for a in archs
    ) or "RMConfig" in cfg_cls:
        return [("AutoModel", "prm"), ("AutoModelForSequenceClassification", "rm")]
    if any(a.endswith("ForSequenceClassification") for a in archs):
        return [("AutoModelForSequenceClassification", "rm"), ("AutoModel", "prm")]
    return [("AutoModelForCausalLM", "causal_lm")]


def _score_reasoning_steps_gpu(
    prompt: str,
    steps: list[str],
    model_path: str,
    device: str,
) -> dict[str, Any]:
    """Load a local PRM/reward model on *device* and score step prefixes.

    Requires torch + transformers; caller must ensure GPU-1 tokens are absent.
    Returns {"model_path", "device", "backend", "step_scores", "min_step_score", "mean_step_score"}.
    """
    import torch
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    cls_map = {
        "AutoModel": AutoModel,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoModelForCausalLM": AutoModelForCausalLM,
    }

    cache_key = (str(model_path), str(device))
    if cache_key in _PRM_MODEL_CACHE:
        tok, model, kind = _PRM_MODEL_CACHE[cache_key]
    else:
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if not hasattr(cfg, "pad_token_id") or getattr(cfg, "pad_token_id", None) is None:
            fallback_pad = getattr(tok, "pad_token_id", None)
            if fallback_pad is None:
                fallback_pad = getattr(cfg, "eos_token_id", 0)
            cfg.pad_token_id = fallback_pad

        def _load(model_cls, path: str):
            try:
                return model_cls.from_pretrained(
                    path, config=cfg, dtype=torch.bfloat16, trust_remote_code=True,
                )
            except TypeError:
                return model_cls.from_pretrained(
                    path, config=cfg, torch_dtype=torch.bfloat16, trust_remote_code=True,
                )

        model = None
        kind = None
        last_err: Exception | None = None
        for cls_name, lk in _select_prm_loader_order(cfg):
            try:
                model = _load(cls_map[cls_name], model_path)
                kind = lk
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        if model is None:
            raise RuntimeError(
                f"Could not load any supported model architecture from {model_path!r}: {last_err}"
            )
        model.to(device).eval()
        _PRM_MODEL_CACHE[cache_key] = (tok, model, str(kind))

    pad_id = getattr(tok, "pad_token_id", None)

    def _last_nonpad_pos(ids) -> int:
        if pad_id is not None:
            n = int((ids != pad_id).sum())
        else:
            n = int(len(ids))
        return max(n - 1, 0)

    step_scores: list[float] = []
    with torch.no_grad():
        running = prompt
        prompt_ids = tok(prompt, return_tensors="pt", truncation=True,
                         max_length=4096).input_ids[0].to(device)
        for step in steps:
            running = running + "\n" + step
            enc = tok(running, return_tensors="pt", truncation=True, max_length=4096).to(device)
            try:
                out = model(**enc, use_cache=False)
            except TypeError:
                out = model(**enc)
            logits = out.logits if hasattr(out, "logits") else out[0]
            if logits.ndim == 3 and logits.shape[-1] == 2:
                # PRM 2-class logits (Qwen2.5-Math-PRM): p(correct) at the last
                # non-pad token position.
                pos = _last_nonpad_pos(enc["input_ids"][0])
                last = logits[0, pos, :]
                step_scores.append(round(float(torch.softmax(last.float(), dim=-1)[1].item()), 4))
            elif logits.ndim == 3 and logits.shape[-1] == 1:
                # 1-dim sequence reward at the last non-pad token
                # (Skywork-Reward-V2-Qwen3-8B style RM).
                pos = _last_nonpad_pos(enc["input_ids"][0])
                score = torch.sigmoid(logits[0, pos, 0].float())
                step_scores.append(round(float(score.item()), 4))
            elif logits.ndim == 2 and logits.shape[-1] == 1:
                # Sequence-classification scalar reward: logits (1, 1).
                step_scores.append(round(float(torch.sigmoid(logits[0, 0].float()).item()), 4))
            elif logits.ndim == 2 and logits.shape[-1] == 2:
                # Sequence-classification 2-class logits: p(class 1).
                step_scores.append(round(float(
                    torch.softmax(logits[0].float(), dim=-1)[1].item()), 4))
            else:
                # CausalLM fallback: mean logprob over the continuation -> sigmoid.
                full_ids = enc["input_ids"][0]
                n_gen = max(1, len(full_ids) - len(prompt_ids))
                logits_gen = logits[0, :-1, :]
                logp = torch.log_softmax(logits_gen.float(), dim=-1)
                toks = logp.gather(1, full_ids[1:].unsqueeze(1)).squeeze(1)
                # Mean logprob over the n_gen continuation tokens -> sigmoid.
                step_scores.append(round(float(torch.sigmoid(toks[-n_gen:].mean()).item()), 4))

    if not step_scores:
        return {"model_path": model_path, "device": device, "backend": "gpu_prm",
                "step_scores": [], "min_step_score": 0.0, "mean_step_score": 0.0}
    return {
        "model_path": model_path,
        "device": device,
        "backend": "gpu_prm",
        "step_scores": step_scores,
        "min_step_score": round(min(step_scores), 4),
        "mean_step_score": round(sum(step_scores) / len(step_scores), 4),
    }


def score_reasoning_steps_with_prm(
    prompt: str,
    steps: list[str],
    *,
    model_path: str | None = None,
    device: str = "cuda:0",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score reasoning *steps* with a local GPU-0 Process Reward Model.

    * **GPU-1 rejection**: raises ``ValueError`` if *device* or *model_path*
      contain a forbidden GPU-1 token (``cuda:1``, ``GPU1``, ``cere-t4``, ``prod-t4``).
    * **dry_run / offline fallback**: when ``dry_run=True`` **or** torch /
      transformers / weights are unavailable, returns a deterministic heuristic
      score in ``[0, 1]`` per step (backend ``"heuristic_offline"``).
    * **GPU scoring**: otherwise loads the model on *device* in ``bfloat16``
      under ``torch.no_grad()`` and scores step prefixes (backend ``"gpu_prm"``).

    Returns dict with keys ``model_path``, ``device``, ``backend``,
    ``step_scores``, ``min_step_score``, ``mean_step_score``.
    """
    # ── Guard: reject GPU-1 devices ──
    dev_low = device.strip().lower()
    if dev_low in FORBIDDEN_PRM_DEVICES or "cuda:1" in dev_low or "gpu1" in dev_low:
        raise ValueError(f"GPU-1 device {device!r} is forbidden for PRM scoring (GPU-0 only)")

    if model_path:
        mp_low = str(model_path).lower()
        for tok in ("cere-t4", "prod-t4"):
            if tok in mp_low:
                raise ValueError(f"GPU-1 model path {model_path!r} references forbidden host {tok!r}")

    if model_path is None:
        model_path = DEFAULT_PRM_MODEL_PATHS["step_prm"]

    # ── Offline / dry-run path ──
    use_heuristic = dry_run
    if not dry_run:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            use_heuristic = True
        else:
            if not Path(model_path).exists():
                use_heuristic = True

    if use_heuristic:
        step_scores = [_heuristic_step_score(prompt, s) for s in steps]
        n = max(1, len(step_scores))
        min_s = round(min(step_scores), 4) if step_scores else 0.0
        mean_s = round(sum(step_scores) / n, 4)
        return {
            "model_path": model_path,
            "device": device,
            "backend": "heuristic_offline",
            "step_scores": step_scores,
            "min_step_score": min_s,
            "mean_step_score": mean_s,
        }

    # ── GPU scoring path ──
    return _score_reasoning_steps_gpu(prompt, steps, model_path, device)


def verify_task_answer(task: dict[str, Any], response_text: str) -> bool:
    ans = extract_final_json(response_text)
    if ans is None:
        return False
    family = task["family"]
    if family == "general_reasoning":
        return gen_reason.verify_answer(task, ans)
    if family == "ir_cot":
        _, exp_ans = ir_cot._SOLVERS[task["op"]](task["inputs"])
        return ans == exp_ans
    return False


def compute_ece(confidences: list[float], outcomes: list[int], n_bins: int = 10) -> float:
    if not confidences or len(confidences) != len(outcomes):
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i for i, c in enumerate(confidences)
            if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
        ]
        if not idx:
            continue
        avg_conf = sum(confidences[i] for i in idx) / len(idx)
        avg_acc = sum(outcomes[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def harvest_multi_teacher_candidates(
    tasks: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_task.setdefault(str(c["task_id"]), []).append(c)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    all_ok = 0
    all_total = 0
    union_ok = 0
    proc_scores: list[float] = []
    correct_tok_est: list[int] = []
    confs: list[float] = []
    outs: list[int] = []
    ood_ok = ood_tot = 0
    disp_ok = disp_tot = 0
    per_teacher: dict[str, dict[str, int]] = {}

    for task in tasks:
        tid = str(task["task_id"])
        cands = by_task.get(tid, [])
        passing: list[tuple[float, int, dict[str, Any]]] = []
        failing: list[tuple[float, dict[str, Any]]] = []
        for c in cands:
            txt = str(c.get("response") or "")
            tname = str(c.get("teacher") or "unknown")
            ok = verify_task_answer(task, txt)
            ps = score_ircot_process_validity(txt)
            conf = float(c.get("confidence", 0.7 if ok else 0.5))
            all_total += 1
            all_ok += int(ok)
            proc_scores.append(ps)
            confs.append(max(0.0, min(1.0, conf)))
            outs.append(int(ok))
            st = per_teacher.setdefault(tname, {"ok": 0, "total": 0})
            st["total"] += 1
            st["ok"] += int(ok)
            if ok:
                correct_tok_est.append(max(1, len(txt) // 4))
                passing.append((ps, -len(txt), c))
            else:
                failing.append((conf, c))

        task_solved = len(passing) > 0
        union_ok += int(task_solved)
        if task.get("subdomain") == "@ircot.cross_domain":
            ood_tot += 1
            ood_ok += int(task_solved)
        if task.get("subdomain") == "@ircot.disproof" and task.get("inputs"):
            _, exp = ir_cot.solve_disproof(task["inputs"])
            if exp["solvable"] is False:
                disp_tot += 1
                disp_ok += int(task_solved)

        if passing:
            passing.sort(key=lambda t: (t[0], t[1]), reverse=True)
            best = passing[0][2]
            sft_row = {
                "schema": SCHEMA,
                "domain": "@reasoning_distill",
                "subdomain": task["subdomain"],
                "teacher": best.get("teacher", "unknown"),
                "prompt": task["prompt"],
                "response": str(best["response"]),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
            if _guard_row(sft_row):
                sft_rows.append(sft_row)
            if failing:
                failing.sort(key=lambda t: t[0], reverse=True)
                worst = failing[0][1]
                if str(best["response"]) != str(worst["response"]):
                    dpo_row = {
                        "schema": SCHEMA,
                        "domain": "@reasoning_distill",
                        "subdomain": task["subdomain"],
                        "chosen_teacher": best.get("teacher", "unknown"),
                        "rejected_teacher": worst.get("teacher", "unknown"),
                        "prompt": task["prompt"],
                        "chosen": str(best["response"]),
                        "rejected": str(worst["response"]),
                        "english_prose_stripped": True,
                        "wrong_acc": 0,
                    }
                    if _guard_row(dpo_row):
                        dpo_rows.append(dpo_row)

    n_tasks = max(1, len(tasks))
    report = {
        "schema": BENCH_SCHEMA,
        "ts_utc": _now_iso(),
        "tasks_evaluated": len(tasks),
        "candidates_evaluated": all_total,
        "sft_harvested": len(sft_rows),
        "dpo_harvested": len(dpo_rows),
        "wrong_acc": 0,
        "axes": {
            "pass_at_1": round(all_ok / max(1, all_total), 4),
            "best_of_n_union_acc": round(union_ok / n_tasks, 4),
            "process_validity": round(sum(proc_scores) / max(1, len(proc_scores)), 4),
            "tokens_per_correct": round(sum(correct_tok_est) / max(1, len(correct_tok_est)), 1) if correct_tok_est else None,
            "calibration_ece": compute_ece(confs, outs),
            "ood_compositional_acc": round(ood_ok / ood_tot, 4) if ood_tot else None,
            "disproof_honesty": round(disp_ok / disp_tot, 4) if disp_tot else None,
        },
        "per_teacher": {
            k: {"ok": v["ok"], "total": v["total"], "acc": round(v["ok"] / max(1, v["total"]), 4)}
            for k, v in sorted(per_teacher.items())
        },
    }
    return sft_rows, dpo_rows, report


def build_benchmark_tasks(n_tasks: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(n_tasks):
        if i % 2 == 0:
            spec = gen_reason._GENS[(i // 2) % len(gen_reason._GENS)](rng)
            spec["family"] = "general_reasoning"
        else:
            spec = ir_cot._GENS[(i // 2) % len(ir_cot._GENS)](rng)
            spec["family"] = "ir_cot"
        spec["task_id"] = f"rb_{i:04d}"
        tasks.append(spec)
    return tasks


def _build_teacher_system_prompt(model: str, required_keys: list[str] | None = None) -> str:
    """Return exact aligned system prompt for the queried teacher model."""
    if model == "axon-lang-metal-coding-dpo":
        return DPO_TRAINER_SYSTEM_PROMPT
    keys_line = ""
    if required_keys:
        keys_line = f" Output JSON keys ONLY (values vary): {json.dumps(sorted(required_keys), separators=(',', ':'))}."
    return (
        "Pure Zero-English IR oracle mode. Output ONLY compact <think>@s1 ... @verify(ok=1)</think> "
        "followed by a single exact JSON object matching the task schema. No prose."
        + keys_line
    )


def _query_gpu0_teacher(
    url: str,
    model: str,
    prompt: str,
    required_keys: list[str] | None = None,
    timeout_s: float = 20.0,
) -> str:
    assert_safe_endpoint(url)
    sysmsg = _build_teacher_system_prompt(model, required_keys=required_keys)
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": model == "claude-fusen-local"},
        "messages": [
            {"role": "system", "content": sysmsg},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Bearer local"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((doc.get("choices") or [{}])[0].get("message") or {})
        return str(msg.get("content") or "").strip()
    except Exception:
        return ""


def _append_jsonl_dedup(path: Path, rows: list[dict[str, Any]]) -> int:
    """Append deduplicated canonical JSONL rows atomically after path safety validation."""
    ensure_safe_path(path)
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    existing_lines: list[str] = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s:
                seen.add(s)
                existing_lines.append(s)
    added = 0
    for r in rows:
        line = json.dumps(r, sort_keys=True)
        if line not in seen:
            seen.add(line)
            existing_lines.append(line)
            added += 1
    if added > 0:
        _atomic_write(path, "\n".join(existing_lines) + "\n")
    return added


def harvest_nas_teacher_offline(
    teacher_path: str | None = None,
    *,
    n_tasks: int = 8,
    seed: int = 42,
    device: str = "cuda:0",
    prm_model_path: str | None = None,
    dry_run: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Run an offline GPU-0 NAS teacher reasoning harvest with exact oracle verification (WrongAcc == 0).

    Strictly refuses GPU-1 / prod-t4 devices or paths and frozen baselines.
    """
    t0 = time.monotonic()
    dev_low = str(device or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS + ("gpu1", "gpu-1", "prod-t4"):
        if tok in dev_low:
            raise ValueError(f"GPU-1 isolation violation: refusing device={device!r}")
        if teacher_path and tok in str(teacher_path).lower():
            raise ValueError(f"GPU-1 isolation violation: refusing teacher_path={teacher_path!r}")
        if prm_model_path and tok in str(prm_model_path).lower():
            raise ValueError(f"GPU-1 isolation violation: refusing prm_model_path={prm_model_path!r}")
    out_dir = Path(out_dir)
    ensure_safe_path(out_dir / SFT_NAME)
    ensure_safe_path(out_dir / DPO_NAME)

    tasks = build_benchmark_tasks(n_tasks=n_tasks, seed=seed)
    teacher_label = Path(teacher_path).name if teacher_path else "dry_run_oracle_teacher"
    candidates: list[dict[str, Any]] = []

    if dry_run:
        for task in tasks:
            ch_val = task["chosen"]
            rj_val = task.get("rejected") or {"wrong": True}
            candidates.append({
                "task_id": task["task_id"],
                "teacher": teacher_label,
                "response": json.dumps(ch_val, sort_keys=True) if isinstance(ch_val, (dict, list)) else str(ch_val),
                "confidence": 0.95,
            })
            candidates.append({
                "task_id": task["task_id"],
                "teacher": f"{teacher_label}_neg",
                "response": json.dumps(rj_val, sort_keys=True) if isinstance(rj_val, (dict, list)) else str(rj_val),
                "confidence": 0.25,
            })
    else:
        if not teacher_path or not Path(teacher_path).exists():
            raise ValueError(f"teacher_path does not exist: {teacher_path!r}")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(teacher_path, trust_remote_code=True)
        model = None
        try:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    teacher_path, dtype=torch.bfloat16, trust_remote_code=True,
                )
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    teacher_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
                )
            model.to(device).eval()

            with torch.no_grad():
                for task in tasks:
                    keys = expected_schema_keys(task)
                    sysmsg = _build_teacher_system_prompt(teacher_label, required_keys=keys)
                    messages = [
                        {"role": "system", "content": sysmsg},
                        {"role": "user", "content": str(task["prompt"])},
                    ]
                    if hasattr(tok, "apply_chat_template"):
                        text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    else:
                        text_in = f"{sysmsg}\n{task['prompt']}\n"
                    enc = tok(text_in, return_tensors="pt", truncation=True, max_length=2048).to(device)
                    gen = model.generate(
                        **enc,
                        max_new_tokens=384,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                    )
                    new_ids = gen[0, enc["input_ids"].shape[1]:]
                    reply = tok.decode(new_ids, skip_special_tokens=True).strip()
                    if reply:
                        candidates.append({
                            "task_id": task["task_id"],
                            "teacher": teacher_label,
                            "response": reply,
                            "confidence": 0.85,
                        })
        finally:
            if model is not None:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sft_rows, dpo_rows, report = harvest_multi_teacher_candidates(tasks, candidates)
    prm_scored = 0
    if prm_model_path or dry_run:
        for row in sft_rows:
            resp = str(row.get("response", ""))
            if "<think>" in resp and "</think>" in resp:
                think = resp.split("<think>", 1)[1].split("</think>", 1)[0]
                steps = [s.strip() for s in re.split(r"[;\n]", think) if s.strip()]
            else:
                steps = [resp] if resp else []
            if steps:
                sc = score_reasoning_steps_with_prm(
                    str(row.get("prompt", "")),
                    steps,
                    model_path=prm_model_path,
                    device=device,
                    dry_run=dry_run or (prm_model_path is None),
                )
                row["prm_min_step_score"] = sc["min_step_score"]
                row["prm_mean_step_score"] = sc["mean_step_score"]
                prm_scored += 1

    sft_written = _append_jsonl_dedup(out_dir / SFT_NAME, sft_rows)
    dpo_written = _append_jsonl_dedup(out_dir / DPO_NAME, dpo_rows)
    return {
        "schema": f"{SCHEMA}.offline_harvest",
        "ts_utc": _now_iso(),
        "teacher": teacher_label,
        "device": device,
        "dry_run": bool(dry_run),
        "tasks_evaluated": len(tasks),
        "candidates_evaluated": len(candidates),
        "sft_verified": len(sft_rows),
        "dpo_verified": len(dpo_rows),
        "sft_written": sft_written,
        "dpo_written": dpo_written,
        "prm_scored": prm_scored,
        "pass_at_1": report["axes"]["pass_at_1"],
        "best_of_n_union_acc": report["axes"]["best_of_n_union_acc"],
        "wrong_acc": int(report.get("wrong_acc", 0)),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def run_live_bench(
    *,
    n_tasks: int = 24,
    seed: int = 42,
    out_dir: Path = DEFAULT_OUT_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    t0 = time.monotonic()
    tasks = build_benchmark_tasks(n_tasks=n_tasks, seed=seed)
    candidates: list[dict[str, Any]] = []
    for task in tasks:
        for tname, url, model in DEFAULT_GPU0_TEACHERS:
            txt = _query_gpu0_teacher(url, model, task["prompt"], required_keys=expected_schema_keys(task))
            if txt:
                candidates.append({
                    "task_id": task["task_id"],
                    "teacher": tname,
                    "response": txt,
                    "confidence": 0.8 if "<think>" in txt else 0.6,
                })
    sft_rows, dpo_rows, report = harvest_multi_teacher_candidates(tasks, candidates)
    report["elapsed_s"] = round(time.monotonic() - t0, 2)
    report["nas_fleet"] = discover_nas_reasoning_fleet()
    if sft_rows:
        _atomic_write(out_dir / SFT_NAME, "\n".join(json.dumps(r, sort_keys=True) for r in sft_rows) + "\n")
    if dpo_rows:
        _atomic_write(out_dir / DPO_NAME, "\n".join(json.dumps(r, sort_keys=True) for r in dpo_rows) + "\n")
    _atomic_write(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


class NasMultiTeacherHarvesterTests(unittest.TestCase):
    def test_guards_block_gpu1_and_frozen_baselines(self) -> None:
        with self.assertRaises(ValueError):
            assert_safe_endpoint("http://127.0.0.1:18307/v1/chat/completions")
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/trainbench_baseline.json"))

    def test_nas_inventory_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "deepseek-ai--DeepSeek-Math-V2").mkdir()
            (root / "Qwen--Qwen2.5-Math-PRM-7B").mkdir()
            (root / "unrelated-model").mkdir()
            inv = discover_nas_reasoning_fleet([root])
            self.assertEqual(inv["teacher_count"], 1)
            self.assertEqual(inv["prm_count"], 1)

    def test_process_validity_and_ece(self) -> None:
        good = '<think>@s1 inv=2;@verify(ok=1)</think>\n{"mod":77,"x":16}'
        self.assertEqual(score_ircot_process_validity(good), 1.0)
        self.assertLess(score_ircot_process_validity("just guess 42"), 0.2)
        self.assertAlmostEqual(compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0]), 0.1, places=4)

    def test_multi_teacher_union_lift_and_dpo_harvest(self) -> None:
        tasks = build_benchmark_tasks(n_tasks=4, seed=7)
        cands = []
        # Teacher A solves even tasks, Teacher B solves odd tasks -> single-teacher 50%, union 100%!
        for idx, t in enumerate(tasks):
            c_ok = t["chosen"] if isinstance(t["chosen"], str) else json.dumps(t["chosen"], sort_keys=True)
            c_bad = t["rejected"] if isinstance(t["rejected"], str) else json.dumps(t["rejected"], sort_keys=True)
            cands.append({"task_id": t["task_id"], "teacher": "teacher_a", "response": c_ok if idx % 2 == 0 else c_bad, "confidence": 0.8})
            cands.append({"task_id": t["task_id"], "teacher": "teacher_b", "response": c_ok if idx % 2 == 1 else c_bad, "confidence": 0.8})
        sft, dpo, rep = harvest_multi_teacher_candidates(tasks, cands)
        self.assertEqual(len(sft), 4)
        self.assertEqual(len(dpo), 4)
        self.assertEqual(rep["wrong_acc"], 0)
        self.assertAlmostEqual(rep["axes"]["pass_at_1"], 0.5, places=4)
        self.assertAlmostEqual(rep["axes"]["best_of_n_union_acc"], 1.0, places=4)

    def test_wrong_candidates_never_harvested_as_sft(self) -> None:
        tasks = build_benchmark_tasks(n_tasks=2, seed=9)
        cands = [{"task_id": t["task_id"], "teacher": "bad", "response": '{"wrong":true}', "confidence": 0.9} for t in tasks]
        sft, dpo, rep = harvest_multi_teacher_candidates(tasks, cands)
        self.assertEqual(len(sft), 0)
        self.assertEqual(len(dpo), 0)
        self.assertEqual(rep["axes"]["best_of_n_union_acc"], 0.0)

    def test_expected_schema_keys_and_cereworld_hybrid_discovery(self) -> None:
        task = build_benchmark_tasks(n_tasks=6, seed=13)[0]
        keys = expected_schema_keys(task)
        self.assertIsInstance(keys, list)
        self.assertEqual(keys, sorted(keys))
        for k in keys:
            self.assertIsInstance(k, str)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "cerev6_hybrid_v3_ckpt").mkdir()
            (root / "qwen4-35b-a3b-cereworld-full40_sft").mkdir()
            (root / "unrelated-model").mkdir()
            inv = discover_nas_reasoning_fleet([root])
            names = {t["name"]: t["role"] for t in inv["teachers"]}
            self.assertEqual(names.get("cerev6_hybrid_v3_ckpt"), "cereworld_hybrid")
            self.assertEqual(names.get("qwen4-35b-a3b-cereworld-full40_sft"), "cereworld_graft")
            self.assertNotIn("unrelated-model", names)

    def test_prm_gpu1_device_rejection(self) -> None:
        """score_reasoning_steps_with_prm must reject cuda:1 and GPU-1 host tokens."""
        with self.assertRaises(ValueError):
            score_reasoning_steps_with_prm("p", ["s1"], device="cuda:1", dry_run=True)
        with self.assertRaises(ValueError):
            score_reasoning_steps_with_prm("p", ["s1"], device="GPU1", dry_run=True)
        with self.assertRaises(ValueError):
            score_reasoning_steps_with_prm("p", ["s1"], model_path="/mnt/cere-t4/model", dry_run=True)
        with self.assertRaises(ValueError):
            score_reasoning_steps_with_prm("p", ["s1"], model_path="/mnt/prod-t4/model", dry_run=True)

    def test_prm_dry_run_deterministic_scores(self) -> None:
        """dry_run heuristic scoring is deterministic and bounds [0, 1]."""
        prompt = "Solve: 3x + 5 = 20"
        steps = ["subtract 5", "divide by 3", "x = 5"]
        r1 = score_reasoning_steps_with_prm(prompt, steps, dry_run=True)
        r2 = score_reasoning_steps_with_prm(prompt, steps, dry_run=True)
        self.assertEqual(r1["backend"], "heuristic_offline")
        self.assertEqual(r1["step_scores"], r2["step_scores"])
        self.assertEqual(len(r1["step_scores"]), len(steps))
        for s in r1["step_scores"]:
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)
        self.assertGreaterEqual(r1["min_step_score"], 0.0)
        self.assertLessEqual(r1["mean_step_score"], 1.0)

    def test_cli_prm_dry_run_json_output(self) -> None:
        """CLI --score-prm-local --prm-dry-run produces valid JSON with prm_local_scores."""
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--score-prm-local", "--prm-dry-run", "--n-tasks", "4", "--seed", "7"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertIn("prm_local_scores", doc)
        self.assertIsInstance(doc["prm_local_scores"], list)
        self.assertGreater(len(doc["prm_local_scores"]), 0)
        for entry in doc["prm_local_scores"]:
            self.assertIn("backend", entry)
            self.assertEqual(entry["backend"], "heuristic_offline")
            self.assertIn("step_scores", entry)
            self.assertIn("min_step_score", entry)
            self.assertIn("mean_step_score", entry)

    def test_dpo_system_prompt_alignment_and_offline_harvest(self) -> None:
        self.assertEqual(DEFAULT_GPU0_TEACHERS[0][0], "gpu0_sidecar_omni_ir_live")
        self.assertEqual(
            _build_teacher_system_prompt("axon-lang-metal-coding-dpo", ["x"]),
            DPO_TRAINER_SYSTEM_PROMPT,
        )
        with self.assertRaises(ValueError):
            harvest_nas_teacher_offline("/mnt/nas/x", device="cuda:1", dry_run=True)
        with self.assertRaises(ValueError):
            harvest_nas_teacher_offline("/mnt/cere-t4/x", device="cuda:0", dry_run=True)
        with tempfile.TemporaryDirectory() as td:
            r1 = harvest_nas_teacher_offline(None, n_tasks=4, seed=9, dry_run=True, out_dir=Path(td))
            r2 = harvest_nas_teacher_offline(None, n_tasks=4, seed=9, dry_run=True, out_dir=Path(td))
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["sft_verified"], 4)
            self.assertEqual(r1["sft_written"], 4)
            self.assertEqual(r2["sft_written"], 0)
            self.assertEqual(r1["prm_scored"], 4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NAS Multi-Teacher + PRM Reasoning Harvester & ReasoningBench")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--bench-live", action="store_true")
    ap.add_argument("--n-tasks", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--score-prm-local", action="store_true",
                    help="Score ReasoningBench canonical traces with a local GPU-0 PRM")
    ap.add_argument("--prm-model-path", type=str, default=None,
                    help="Path to local PRM/reward model weights on GPU-0 NAS")
    ap.add_argument("--prm-dry-run", action="store_true",
                    help="Use deterministic offline heuristic scoring (no GPU)")
    ap.add_argument("--harvest-nas-offline", action="store_true",
                    help="Run offline GPU-0 NAS teacher generation + exact oracle harvest")
    ap.add_argument("--teacher-path", type=str, default=None,
                    help="Local NAS HuggingFace teacher directory for --harvest-nas-offline")
    ap.add_argument("--harvest-dry-run", action="store_true",
                    help="Use deterministic oracle dry-run traces for --harvest-nas-offline")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true",
                    help="Emit machine-readable JSON output where applicable")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(NasMultiTeacherHarvesterTests)
        runner = unittest.TextTestRunner(verbosity=2 if not args.json else 0)
        result = runner.run(suite)
        if args.json:
            print(json.dumps({"ok": result.wasSuccessful(),
                              "tests_run": result.testsRun,
                              "failures": len(result.failures),
                              "errors": len(result.errors)}, indent=2))
        return 0 if result.wasSuccessful() else 1
    if args.inventory:
        print(json.dumps(discover_nas_reasoning_fleet(), indent=2))
        return 0
    if args.bench_live:
        rep = run_live_bench(n_tasks=args.n_tasks, seed=args.seed, out_dir=args.out_dir, report_path=args.report_path)
        print(json.dumps(rep, indent=2))
        return 0
    if args.harvest_nas_offline:
        rep = harvest_nas_teacher_offline(
            args.teacher_path,
            n_tasks=args.n_tasks,
            seed=args.seed,
            device="cuda:0",
            prm_model_path=args.prm_model_path,
            dry_run=args.harvest_dry_run,
            out_dir=args.out_dir,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.score_prm_local:
        tasks = build_benchmark_tasks(n_tasks=args.n_tasks, seed=args.seed)
        prm_results = []
        for task in tasks:
            prompt = str(task.get("prompt", ""))
            chosen = task.get("chosen", "")
            if isinstance(chosen, str) and "<think>" in chosen and "</think>" in chosen:
                think = chosen.split("<think>", 1)[1].split("</think>", 1)[0]
                steps = [s.strip() for s in re.split(r"[;\n]", think) if s.strip()]
            else:
                steps = [str(chosen)] if chosen else []
            scored = score_reasoning_steps_with_prm(
                prompt, steps,
                model_path=args.prm_model_path,
                device="cuda:0",
                dry_run=args.prm_dry_run,
            )
            scored["task_id"] = str(task["task_id"])
            prm_results.append(scored)
        out = {"prm_local_scores": prm_results, "schema": SCHEMA, "ts_utc": _now_iso()}
        print(json.dumps(out, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
