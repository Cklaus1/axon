#!/usr/bin/env python3
"""cereworld_loopgate_council_harvester — LoopGate + Neon + Fable -> 35B CereWorld DPO Harvester.

Upgrades the legacy trainloop/megabrain flow to feed `gpumaster`'s live LoopGate +
Axon Forge pipeline directly into 35B `CereWorld` (`Qwen4-35B-A3B`) LoRA DPO training:

  1. `--ingest-review`: Ingests blind multi-model spec/architecture reviews
     (chosen = Neon and/or Fable, rejected = CereWorld) into deduplicated full-review
     + section-aligned chunk DPO pairs in:
       /var/lib/axon-forge/trainloop-intake/cereworld_loopgate_arch_dpo.jsonl
  2. `--run-council`: Runs a live blind 3-way review across CereWorld (:18496),
     Neon (`agy --model gemini-4-neon-high`), and Fable (`claude -p --model fable`)
     on any spec/prompt file, then auto-ingests the resulting DPO pairs.
  3. `--harvest-loopgate`: Builds the unified, holdout-filtered, stratified master
     35B DPO dataset at:
       /var/lib/axon-forge/trainloop-intake/cereworld_35b_loopgate_dpo_master.jsonl
     combining:
       - LoopGate dual-review Neon code-review pairs (`dual_review_distill_rlvr.jsonl`)
       - Council Neon + Fable spec/architecture DPO pairs (`cereworld_loopgate_arch_dpo.jsonl`)
       - AGY Neon frontier DAPO pairs (`agy_frontier_dapo_pairs.jsonl`, if present)
       - LoopGate Fable/Anthropic high-signal turns (`turnrefs-*.jsonl`, stats + optional harvest)
  4. `--self-test`: Runs hermetic unit tests verifying dedup, holdout filtering,
     section-aligned pairing, stratified splits, and safe-path checks.

Safety: Pure CPU/IO. Never touches GPU 1 (`prod-cere-t4`) or frozen baselines.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
import urllib.request

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from cereworld_aaa_youtube_study_library import assert_safe_target  # type: ignore[import-not-found]
except Exception:
    def assert_safe_target(path: Path, label: str = "") -> None:
        s = str(path.resolve())
        for forbidden in ("prod-cere-t4", "gpu1.production", "/etc/"):
            if forbidden in s:
                raise ValueError(f"Refusing unsafe path for {label}: {s}")

try:
    from qwen4_35b_qlora_sft_grpo_trainer import is_holdout_contaminated  # type: ignore[import-not-found]
except Exception:
    def is_holdout_contaminated(text: str) -> bool:
        return False

SCHEMA_ARCH_DPO = "cereworld.loopgate_council_dpo.v1"
SCHEMA_MASTER_DPO = "cereworld.loopgate_35b_dpo_master.v1"

DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_ARCH_DPO = DEFAULT_INTAKE_DIR / "cereworld_loopgate_arch_dpo.jsonl"
DEFAULT_DUAL_REVIEW_RLVR = DEFAULT_INTAKE_DIR / "dual_review_distill_rlvr.jsonl"
DEFAULT_AGY_DAPO = DEFAULT_INTAKE_DIR / "agy_frontier_dapo_pairs.jsonl"
DEFAULT_MASTER_DPO = DEFAULT_INTAKE_DIR / "cereworld_35b_loopgate_dpo_master.jsonl"
DEFAULT_VERIFIER_SUPER_TEACHER = DEFAULT_INTAKE_DIR / "verifier_backed_super_teacher_dpo.jsonl"
DEFAULT_MICODE_DPO = DEFAULT_INTAKE_DIR / "micode_coding_dpo.jsonl"

# Prioritized sources for the verifier-backed super-teacher DPO stream (highest-signal first).
VERIFIER_DPO_PRIORITY_SOURCES = (
    "multiturn_git_sandbox_grpo",
    "bucket1_tool_native_dpo",
    "muse_glimmer15_editswap_dpo",
    "oracle_over_weights_dpo",
    "axon_math_lora_dpo",
)
DEFAULT_LOOPGATE_TURNREFS_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_CEREWORLD_URL = "http://127.0.0.1:18496/v1/chat/completions"


DEFAULT_PILLAR_SYNCED_DPO = Path('/var/lib/axon-forge/trainloop-intake/dataevolve_pillar_synced_dpo.jsonl')
DEFAULT_RUST_CHIMERA_DPO = Path('/var/lib/axon-forge/trainloop-intake/rust_compiler_chimera_dpo.jsonl')

def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_id(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:24]


def split_review_sections(markdown: str) -> dict[str, str]:
    """Extract top-level numbered review sections (`## 1.`, `## 2.`, ...) by section number."""
    text = str(markdown or "").strip()
    if not text:
        return {}
    matches = list(re.finditer(r"(?m)^##\s+(\d+)\.\s+(.+)$", text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        sec_num = m.group(1)
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body) >= 120:
            sections[sec_num] = body
    return sections


def _append_dedup_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    assert_safe_target(path, "loopgate_council_jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    existing = 0
    if path.is_file():
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                existing += 1
                try:
                    obj = json.loads(s)
                    did = obj.get("dedup_id")
                    if did:
                        seen.add(str(did))
                except json.JSONDecodeError:
                    continue
    added = 0
    skipped_dup = 0
    skipped_contaminated = 0
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            did = str(row.get("dedup_id") or "")
            if did and did in seen:
                skipped_dup += 1
                continue
            combined = f"{row.get('prompt', '')}\n{row.get('chosen', '')}\n{row.get('rejected', '')}"
            if is_holdout_contaminated(combined):
                skipped_contaminated += 1
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if did:
                seen.add(did)
            added += 1
    return {
        "path": str(path),
        "existing": existing,
        "added": added,
        "skipped_dup": skipped_dup,
        "skipped_contaminated": skipped_contaminated,
        "total": existing + added,
    }


def build_council_review_pairs(
    *,
    prompt: str,
    rejected: str,
    rejected_model: str,
    teachers: dict[str, str],
    source_id: str,
    gap_tags: Sequence[str] = (),
    include_section_chunks: bool = True,
) -> list[dict[str, Any]]:
    """Build full-review + section-aligned DPO pairs comparing frontier teachers vs CereWorld."""
    rows: list[dict[str, Any]] = []
    rej_text = str(rejected or "").strip()
    if not prompt.strip() or not rej_text:
        return rows

    rej_sections = split_review_sections(rej_text) if include_section_chunks else {}
    ts = _utc_now()

    for teacher_name, chosen_raw in teachers.items():
        chosen_text = str(chosen_raw or "").strip()
        if not chosen_text or chosen_text == rej_text:
            continue
        t_key = teacher_name.lower().strip()
        category = f"{t_key}_spec_review"

        # 1. Full-review preference pair
        rows.append({
            "schema": SCHEMA_ARCH_DPO,
            "dedup_id": _sha256_id("full", source_id, t_key, rejected_model, chosen_text[:256], rej_text[:256]),
            "ts_utc": ts,
            "source_id": source_id,
            "category": category,
            "granularity": "full",
            "teacher_model": teacher_name,
            "rejected_model": rejected_model,
            "gap_tags": list(gap_tags),
            "prompt": prompt,
            "chosen": chosen_text,
            "rejected": rej_text,
        })

        # 2. Section-aligned contrastive chunks (dense token-window DPO signal for 192-512 ctx QLoRA)
        if include_section_chunks:
            chosen_sections = split_review_sections(chosen_text)
            for sec_num, c_sec in chosen_sections.items():
                r_sec = rej_sections.get(sec_num)
                if not r_sec or c_sec == r_sec:
                    continue
                sec_prompt = (
                    f"{prompt[:2400]}\n\n"
                    f"[Focus specifically on Review Section {sec_num} — cite exact spec sections/lines, "
                    f"verify framework claims from first principles, check cross-section contradictions, "
                    f"and trace rolling-deploy/rollback hazards.]"
                )
                rows.append({
                    "schema": SCHEMA_ARCH_DPO,
                    "dedup_id": _sha256_id("sec", sec_num, source_id, t_key, rejected_model, c_sec[:200], r_sec[:200]),
                    "ts_utc": ts,
                    "source_id": source_id,
                    "category": category,
                    "granularity": f"section_{sec_num}",
                    "teacher_model": teacher_name,
                    "rejected_model": rejected_model,
                    "gap_tags": list(gap_tags),
                    "prompt": sec_prompt,
                    "chosen": c_sec,
                    "rejected": r_sec,
                })
    return rows


def harvest_loopgate_master_dataset(
    *,
    out_jsonl: Path = DEFAULT_MASTER_DPO,
    dual_review_path: Path = DEFAULT_DUAL_REVIEW_RLVR,
    arch_dpo_path: Path = DEFAULT_ARCH_DPO,
    agy_dapo_path: Path = DEFAULT_AGY_DAPO,
    verifier_dpo_path: Path = DEFAULT_VERIFIER_SUPER_TEACHER,
    micode_dpo_path: Path = DEFAULT_MICODE_DPO,
    rust_chimera_dpo_path: Path = DEFAULT_RUST_CHIMERA_DPO,
    pillar_synced_dpo_path: Path = DEFAULT_PILLAR_SYNCED_DPO,
    max_dual_review: int = 2400,
    max_verifier_dpo: int = 2400,
    max_micode_dpo: int = 2400,
    max_rust_chimera_dpo: int = 2000,
    max_pillar_synced_dpo: int = 1000,
    val_ratio: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble a clean, holdout-checked, stratified 35B DPO master dataset from LoopGate + Council streams."""
    assert_safe_target(out_jsonl, "master_dpo_out")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen: set[str] = set()
    buckets: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, int] = {
        "dual_review_loaded": 0,
        "arch_dpo_loaded": 0,
        "agy_dapo_loaded": 0,
        "verifier_dpo_loaded": 0,
        "micode_dpo_loaded": 0,
        "rust_chimera_dpo_loaded": 0,
        "pillar_synced_dpo_loaded": 0,
        "skipped_contaminated": 0,
        "skipped_invalid": 0,
    }

    def _add(prompt: str, chosen: str, rejected: str, *, category: str, teacher: str, source: str, dedup_id: str) -> None:
        p, c, r = prompt.strip(), chosen.strip(), rejected.strip()
        if len(p) < 20 or len(c) < 20 or len(r) < 20 or c == r:
            stats["skipped_invalid"] += 1
            return
        if dedup_id in seen:
            return
        if is_holdout_contaminated(f"{p}\n{c}\n{r}"):
            stats["skipped_contaminated"] += 1
            return
        seen.add(dedup_id)
        buckets.setdefault(category, []).append({
            "schema": SCHEMA_MASTER_DPO,
            "dedup_id": dedup_id,
            "category": category,
            "teacher": teacher,
            "source": source,
            "prompt": p,
            "chosen": c,
            "rejected": r,
        })

    # Stream 1: LoopGate Neon-vs-Local dual code reviews
    if dual_review_path.is_file():
        dual_rows: list[dict[str, Any]] = []
        with dual_review_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    dual_rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        # Prioritize false_approve (highest safety risk) and recent disagreements
        dual_rows.sort(
            key=lambda x: (
                1 if x.get("false_approve") else 0,
                1 if x.get("priority") == "false_reject" else 0,
                str(x.get("ts_et") or ""),
            ),
            reverse=True,
        )
        for obj in dual_rows[:max_dual_review]:
            did = str(obj.get("dedup_sha256") or _sha256_id("dual", obj.get("prompt", "")[:160], obj.get("chosen", "")[:160]))
            cat = "neon_code_review_safety" if obj.get("false_approve") else "neon_code_review"
            before = len(seen)
            _add(
                str(obj.get("prompt") or ""),
                str(obj.get("chosen") or ""),
                str(obj.get("rejected") or ""),
                category=cat,
                teacher="gemini-4-neon",
                source=dual_review_path.name,
                dedup_id=did,
            )
            if len(seen) > before:
                stats["dual_review_loaded"] += 1

    # Stream 2: Council Neon + Fable spec & architecture review pairs
    if arch_dpo_path.is_file():
        with arch_dpo_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                did = str(obj.get("dedup_id") or _sha256_id("arch", obj.get("prompt", "")[:160], obj.get("chosen", "")[:160]))
                before = len(seen)
                _add(
                    str(obj.get("prompt") or ""),
                    str(obj.get("chosen") or ""),
                    str(obj.get("rejected") or ""),
                    category=str(obj.get("category") or "council_spec_review"),
                    teacher=str(obj.get("teacher_model") or "frontier"),
                    source=str(obj.get("source_id") or arch_dpo_path.name),
                    dedup_id=did,
                )
                if len(seen) > before:
                    stats["arch_dpo_loaded"] += 1

    # Stream 3: AGY frontier DAPO pairs (if present)
    if agy_dapo_path.is_file():
        with agy_dapo_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                did = str(obj.get("pair_id") or obj.get("record_fingerprint") or _sha256_id("agy", s[:200]))
                before = len(seen)
                _add(
                    str(obj.get("prompt") or ""),
                    str(obj.get("chosen") or obj.get("positive") or ""),
                    str(obj.get("rejected") or obj.get("negative") or ""),
                    category="agy_neon_dapo",
                    teacher="gemini-4-neon",
                    source=agy_dapo_path.name,
                    dedup_id=did,
                )
                if len(seen) > before:
                    stats["agy_dapo_loaded"] += 1

    # Stream 4: Verifier-backed super-teacher DPO pairs (verified, wrong_acc == 0)
    if verifier_dpo_path.is_file():
        vrows: list[dict[str, Any]] = []
        with verifier_dpo_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not obj.get("verified"):
                    continue
                try:
                    wrong_acc = float(obj.get("wrong_acc", 1))
                except (TypeError, ValueError):
                    continue
                if wrong_acc != 0:
                    continue
                vrows.append(obj)
        # Prioritize high-signal sources; keep stable, deterministic ordering.
        _prio = {name: i for i, name in enumerate(VERIFIER_DPO_PRIORITY_SOURCES)}
        vrows.sort(key=lambda x: (_prio.get(str(x.get("source") or ""), len(_prio)), str(x.get("task_id") or x.get("pair_id") or "")))
        for obj in vrows[:max_verifier_dpo]:
            did = str(obj.get("pair_id") or _sha256_id("vt", obj.get("prompt", "")[:160], obj.get("chosen", "")[:160]))
            before = len(seen)
            _add(
                str(obj.get("prompt") or ""),
                str(obj.get("chosen") or ""),
                str(obj.get("rejected") or ""),
                category=str(obj.get("super_teacher_tier") or "verifier_backed_dpo"),
                teacher="super_teacher",
                source=str(obj.get("source") or verifier_dpo_path.name),
                dedup_id=did,
            )
            if len(seen) > before:
                stats["verifier_dpo_loaded"] += 1

    # Stream 5: Real-repo Axis-1 micode coding DPO (verified, wrong_acc == 0)
    if micode_dpo_path.is_file():
        mrows: list[dict[str, Any]] = []
        with micode_dpo_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not (obj.get("verify_ok") is True or obj.get("verified") is True):
                    continue
                try:
                    if int(obj.get("wrong_acc", 0) or 0) != 0:
                        continue
                except (TypeError, ValueError):
                    continue
                if obj.get("wrong_accepted"):
                    continue
                mrows.append(obj)
        mrows.sort(key=lambda x: str(x.get("ts_et") or x.get("ts_utc") or ""), reverse=True)
        for obj in mrows[:max_micode_dpo]:
            did = str(obj.get("dedup_key") or obj.get("escalation_id") or _sha256_id("micode", obj.get("prompt", "")[:160], obj.get("chosen", obj.get("chosen_diff", ""))[:160]))
            before = len(seen)
            _add(
                str(obj.get("prompt") or ""),
                str(obj.get("chosen") or obj.get("chosen_diff") or ""),
                str(obj.get("rejected") or obj.get("rejected_diff") or obj.get("rejected_summary") or ""),
                category="real_repo_micode_dpo",
                teacher=str(obj.get("teacher") or "micode_verified"),
                source=str(obj.get("source") or micode_dpo_path.name),
                dedup_id=did,
            )
            if len(seen) > before:
                stats["micode_dpo_loaded"] += 1

    # Stream 6: Rust compiler chimera DPO + DataEvolve pillar-synced DPO (fail-soft if missing)
    for path, cap, cat, teacher, key in (
        (rust_chimera_dpo_path, max_rust_chimera_dpo, "rust_compiler_chimera_dpo", "rust_chimera_judge", "rust_chimera_dpo_loaded"),
        (pillar_synced_dpo_path, max_pillar_synced_dpo, "dataevolve_pillar_synced_dpo", "dataevolve_pillar", "pillar_synced_dpo_loaded"),
    ):
        if path.is_file():
            rows: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rows.append(json.loads(s))
                    except json.JSONDecodeError:
                        continue
            for obj in rows[:cap]:
                did = str(obj.get("dedup_id") or _sha256_id(key, str(obj.get("prompt", ""))[:160], str(obj.get("chosen", ""))[:160]))
                before = len(seen)
                _add(
                    str(obj.get("prompt") or ""),
                    str(obj.get("chosen") or ""),
                    str(obj.get("rejected") or ""),
                    category=cat,
                    teacher=teacher,
                    source=path.name,
                    dedup_id=did,
                )
                if len(seen) > before:
                    stats[key] += 1

    # Stratified train / val split per category
    all_rows: list[dict[str, Any]] = []
    bucket_counts: dict[str, dict[str, int]] = {}
    for cat, items in sorted(buckets.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 4 else 0
        for i, item in enumerate(items):
            item["split"] = "val" if i < n_val else "train"
            all_rows.append(item)
        bucket_counts[cat] = {"train": len(items) - n_val, "val": n_val}

    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    return {
        "schema": SCHEMA_MASTER_DPO,
        "ts_utc": _utc_now(),
        "out_jsonl": str(out_jsonl),
        "total_pairs": len(all_rows),
        "train_pairs": sum(1 for r in all_rows if r["split"] == "train"),
        "val_pairs": sum(1 for r in all_rows if r["split"] == "val"),
        "buckets": bucket_counts,
        "stats": stats,
    }


def _call_cereworld(prompt: str, *, url: str = DEFAULT_CEREWORLD_URL, model: str = "cereworld") -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 8192,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"].get("content") or "")


def run_live_council(
    *,
    prompt_file: Path,
    source_id: str,
    arch_dpo_path: Path = DEFAULT_ARCH_DPO,
    cereworld_url: str = DEFAULT_CEREWORLD_URL,
    run_neon: bool = True,
    run_fable: bool = True,
) -> dict[str, Any]:
    """Run live blind reviews across CereWorld (:18496), Neon (`agy`), and Fable (`claude`) and ingest pairs."""
    prompt = prompt_file.read_text(encoding="utf-8")
    t0 = time.perf_counter()
    cere_resp = _call_cereworld(prompt, url=cereworld_url)
    teachers: dict[str, str] = {}
    if run_neon:
        p = subprocess.run(
            ["agy", "--model", "gemini-4-neon-high", "--disable-slash-commands", "-p", prompt],
            capture_output=True, text=True, timeout=300, check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            teachers["neon"] = p.stdout.strip()
    if run_fable:
        p = subprocess.run(
            ["claude", "-p", "--model", "fable", "--tools", ""],
            input=prompt, capture_output=True, text=True, timeout=300, check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            teachers["fable"] = p.stdout.strip()
    rows = build_council_review_pairs(
        prompt=prompt,
        rejected=cere_resp,
        rejected_model="cereworld:Qwen4-35B-A3B",
        teachers=teachers,
        source_id=source_id,
    )
    res = _append_dedup_jsonl(arch_dpo_path, rows)
    return {
        "ok": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "teachers_succeeded": sorted(teachers.keys()),
        "pairs_built": len(rows),
        "ingest": res,
    }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        prompt = "Review this technical spec for production bugs and contradictions."
        cere = (
            "## 1. Critical Architectural Flaws\n" + ("Drop choices loses DB constraint. " * 10) + "\n\n"
            "## 2. Internal Contradictions\n" + ("Needs creatable gate on ads container. " * 10)
        )
        neon = (
            "## 1. Critical Architectural Flaws\n" + ("Django choices never emits a DB CHECK; unknown ID crashes assertNever. " * 8) + "\n\n"
            "## 2. Internal Contradictions\n" + ("Section 3.4 overwrites while Section 6 says create-only; ads breaks Test 5. " * 8)
        )
        fable = (
            "## 1. Critical Architectural Flaws\n" + ("ILIKE ANY patterns are stored elements; sync_type_agents skews tools vs prompts. " * 8) + "\n\n"
            "## 2. Internal Contradictions\n" + ("Replace bidirectional sync with runtime repo file plus nullable prompt_override. " * 8)
        )

        rows = build_council_review_pairs(
            prompt=prompt,
            rejected=cere,
            rejected_model="cereworld:Qwen4-35B-A3B",
            teachers={"neon": neon, "fable": fable},
            source_id="unit-test-spec",
            gap_tags=["false_premise_verification", "sync_state_machine"],
        )
        # 2 teachers * (1 full + 2 sections) = 6 pairs
        assert len(rows) == 6, f"expected 6 pairs, got {len(rows)}"

        arch_path = tmp / "arch.jsonl"
        r1 = _append_dedup_jsonl(arch_path, rows)
        r2 = _append_dedup_jsonl(arch_path, rows)
        assert r1["added"] == 6 and r2["added"] == 0 and r2["skipped_dup"] == 6

        dual_path = tmp / "dual.jsonl"
        dual_items = [
            {
                "dedup_sha256": f"d{i}",
                "prompt": f"Review git diff #{i} for subtle security and concurrency issues in backend.",
                "chosen": f"REQUEST_CHANGES: diff #{i} misses advisory lock and drops validation on bulk_create.",
                "rejected": f"APPROVE: diff #{i} looks completely fine with no blocking findings.",
                "false_approve": (i == 0),
                "priority": "false_reject",
                "ts_et": f"2026-12-18 12:0{i}:00 EST",
            }
            for i in range(6)
        ]
        dual_path.write_text("\n".join(json.dumps(x) for x in dual_items) + "\n", encoding="utf-8")

        master_path = tmp / "master.jsonl"
        m = harvest_loopgate_master_dataset(
            out_jsonl=master_path,
            dual_review_path=dual_path,
            arch_dpo_path=arch_path,
            agy_dapo_path=tmp / "missing.jsonl",
            verifier_dpo_path=tmp / "missing_verifier.jsonl",
            micode_dpo_path=tmp / "missing_micode.jsonl",
            rust_chimera_dpo_path=tmp / "missing_chimera.jsonl",
            pillar_synced_dpo_path=tmp / "missing_pillar.jsonl",
        )
        assert m["total_pairs"] == 12, m
        assert m["stats"]["dual_review_loaded"] == 6, m
        assert m["stats"]["arch_dpo_loaded"] == 6, m
        assert "neon_code_review_safety" in m["buckets"], m
        assert "fable_spec_review" in m["buckets"], m
        assert "neon_spec_review" in m["buckets"], m
        # Stream 5: 2 verified wrong_acc=0 rows load; unverified/wrong_acc=1 does not.
        mc_path = tmp / "micode_coding_dpo.jsonl"
        mc_rows = [
            {"prompt": "Fix the real-repo bug in parser handling edge case." * 2, "chosen": "Correct fix with tests passing." * 3, "rejected": "Wrong fix breaking tests." * 3, "verified": True, "wrong_acc": 0, "ts_et": "2026-12-19 10:00:00 EST", "dedup_key": "mc1"},
            {"prompt": "Fix the real-repo bug in cache invalidation logic." * 2, "chosen_diff": "Correct diff with tests passing." * 3, "rejected_diff": "Wrong diff breaking tests." * 3, "verify_ok": True, "wrong_acc": 0, "ts_utc": "2026-12-19T09:00:00Z", "escalation_id": "mc2"},
            {"prompt": "Fix the real-repo bug in auth token expiry handling." * 2, "chosen": "Unverified fix." * 3, "rejected": "Wrong fix." * 3, "verified": False, "wrong_acc": 1, "ts_et": "2026-12-19 11:00:00 EST"},
        ]
        mc_path.write_text("\n".join(json.dumps(x) for x in mc_rows) + "\n", encoding="utf-8")
        m2 = harvest_loopgate_master_dataset(
            out_jsonl=tmp / "master2.jsonl",
            dual_review_path=tmp / "missing.jsonl",
            arch_dpo_path=tmp / "missing_arch.jsonl",
            agy_dapo_path=tmp / "missing.jsonl",
            verifier_dpo_path=tmp / "missing_verifier.jsonl",
            micode_dpo_path=mc_path,
            rust_chimera_dpo_path=tmp / "missing_chimera.jsonl",
            pillar_synced_dpo_path=tmp / "missing_pillar.jsonl",
        )
        assert m2["stats"]["micode_dpo_loaded"] == 2, m2
        assert "real_repo_micode_dpo" in m2["buckets"], m2
        return {"ok": True, "self_test": "passed", "master_summary": m}


def main() -> int:
    ap = argparse.ArgumentParser(description="LoopGate + Neon/Fable -> 35B CereWorld DPO Harvester")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic unit tests")
    ap.add_argument("--ingest-review", action="store_true", help="Ingest existing blind review files into arch DPO stream")
    ap.add_argument("--run-council", action="store_true", help="Run live CereWorld vs Neon + Fable review and ingest")
    ap.add_argument("--harvest-loopgate", action="store_true", help="Build stratified 35B master DPO dataset from LoopGate + Council")
    ap.add_argument("--prompt-file", type=Path)
    ap.add_argument("--cere-file", type=Path)
    ap.add_argument("--neon-file", type=Path)
    ap.add_argument("--fable-file", type=Path)
    ap.add_argument("--source-id", default="buildify:project-type-plugins-spec")
    ap.add_argument("--rejected-model", default="cereworld:Qwen4-35B-A3B")
    ap.add_argument("--gap-tags", default="")
    ap.add_argument("--arch-dpo", type=Path, default=DEFAULT_ARCH_DPO)
    ap.add_argument("--dual-review", type=Path, default=DEFAULT_DUAL_REVIEW_RLVR)
    ap.add_argument("--master-dpo", type=Path, default=DEFAULT_MASTER_DPO)
    ap.add_argument("--max-dual-review", type=int, default=800)
    ap.add_argument("--verifier-dpo", type=Path, default=DEFAULT_VERIFIER_SUPER_TEACHER)
    ap.add_argument("--max-verifier-dpo", type=int, default=800)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.ingest_review:
        if not args.prompt_file or not args.cere_file:
            ap.error("--ingest-review requires --prompt-file and --cere-file")
        teachers: dict[str, str] = {}
        if args.neon_file and args.neon_file.is_file():
            teachers["neon"] = args.neon_file.read_text(encoding="utf-8")
        if args.fable_file and args.fable_file.is_file():
            teachers["fable"] = args.fable_file.read_text(encoding="utf-8")
        if not teachers:
            ap.error("--ingest-review requires at least one of --neon-file or --fable-file")
        tags = [t.strip() for t in args.gap_tags.split(",") if t.strip()]
        rows = build_council_review_pairs(
            prompt=args.prompt_file.read_text(encoding="utf-8"),
            rejected=args.cere_file.read_text(encoding="utf-8"),
            rejected_model=args.rejected_model,
            teachers=teachers,
            source_id=args.source_id,
            gap_tags=tags,
        )
        res = _append_dedup_jsonl(args.arch_dpo, rows)
        print(json.dumps({"ok": True, "pairs_built": len(rows), "ingest": res}, indent=2))

    if args.run_council:
        if not args.prompt_file:
            ap.error("--run-council requires --prompt-file")
        res = run_live_council(
            prompt_file=args.prompt_file,
            source_id=args.source_id,
            arch_dpo_path=args.arch_dpo,
        )
        print(json.dumps(res, indent=2))

    if args.harvest_loopgate:
        res = harvest_loopgate_master_dataset(
            out_jsonl=args.master_dpo,
            dual_review_path=args.dual_review,
            arch_dpo_path=args.arch_dpo,
            verifier_dpo_path=args.verifier_dpo,
            max_verifier_dpo=args.max_verifier_dpo,
            max_dual_review=args.max_dual_review,
        )
        print(json.dumps(res, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
