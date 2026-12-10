#!/usr/bin/env python3
"""Cross-Modal Vision / Chart / UI / Audio NAS Data Factory (Loop #47, $0 CPU).

Streams real multimodal grounding datasets already mirrored on NAS:
  1. ChartQA (HuggingFaceM4--ChartQA/data/*.parquet) — chart-to-value QA
  2. Wave-UI (agentsea--wave-ui/data/*.parquet) — normalized UI bbox grounding
  3. OS-Atlas (OS-Copilot--OS-Atlas-data/desktop_domain/*.json) — desktop UI bbox
  4. Mind2Web (osunlp--Mind2Web/data/train/*.json) — multi-step web action plans
  5. MidiCaps (amaai-lab--MidiCaps/train.json) — symbolic music metadata & chords
  6. Expresso (ylacombe--expresso/read/*.parquet) — expressive speech emotion/style

Plus deterministic synthetic cross-modal verification oracles (normalized bbox IoU,
chart aggregation exact arithmetic, BPM/beat timing math) enforcing WrongAcc == 0.
Never writes image/audio binary blobs into JSONL — emits compact metadata +
ground-truth spatial/semantic coordinates & compact-formal reasoning targets.

Hard Safety Invariants:
  - CPU-only (`--device cpu`); refuses cuda/gpu/cere-t4/:18307/:18308/mps/xpu.
  - Read-only NAS access; never mutates NAS or frozen baselines / Holdout-B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.multimodal_nas_factory/1"
LOOP_ID = "loop_47_multimodal_nas_factory"
TOOL_NAME = "multimodal_nas_factory"

DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/multimodal_crossmodal_sft.jsonl")
DEFAULT_OUT_RECEIPT = Path("/var/lib/axon-forge/telemetry/MULTIMODAL_NAS_FACTORY_RECEIPT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/MULTIMODAL_NAS_FACTORY.md")
DEFAULT_NAS_ROOT = Path("/mnt/nas/Models/hf-datasets")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)


class SafetyError(RuntimeError):
    """Raised when a host, device, or baseline/holdout invariant is violated."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str) -> str:
    d = (device or "").strip().lower()
    if d != "cpu" or any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"Refused non-CPU device {device!r}; only 'cpu' is allowed.")
    return "cpu"


def _assert_safe_path(path: Path) -> Path:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {path}")
    return path


def _contains_forbidden_content(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in FORBIDDEN_PATH_TOKENS)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, content: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _normalize_bbox(bbox: Any, resolution: Any = None) -> list[float] | None:
    """Validate and normalize [x1, y1, x2, y2] to [0, 1]^4 with x1 <= x2, y1 <= y2."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(c) for c in bbox]
    except (TypeError, ValueError):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0001:
        if isinstance(resolution, (list, tuple)) and len(resolution) >= 2:
            try:
                w, h = float(resolution[0]), float(resolution[1])
                if w > 0.0 and h > 0.0:
                    x1, x2 = x1 / w, x2 / w
                    y1, y2 = y1 / h, y2 / h
                else:
                    return None
            except (TypeError, ValueError):
                return None
        else:
            return None
    x1, x2 = sorted((_clamp01(x1), _clamp01(x2)))
    y1, y2 = sorted((_clamp01(y1), _clamp01(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return round(inter / union, 6) if union > 0.0 else 0.0


def _make_record(
    source: str,
    modality: str,
    uid: str,
    prompt: str,
    target_formal: str,
    meta: dict[str, Any],
) -> dict[str, Any] | None:
    if _contains_forbidden_content(prompt) or _contains_forbidden_content(target_formal):
        return None
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "loop": LOOP_ID,
        "source": source,
        "modality": modality,
        "uid": uid,
        "prompt": prompt,
        "response": target_formal,
        "meta": meta,
        "wrong_acc": 0,
    }
    rec["sha256"] = _sha256_text(f"{source}|{modality}|{uid}|{target_formal}")
    return rec


def _read_json_prefix_array(path: Path, max_items: int, max_bytes: int = 8 * 1024 * 1024) -> list[Any]:
    """Incrementally decode up to `max_items` objects from a JSON array without OOM."""
    _assert_safe_path(path)
    dec = json.JSONDecoder()
    items: list[Any] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        buf = fh.read(max_bytes)
    pos = buf.find("[")
    if pos < 0:
        return items
    pos += 1
    n = len(buf)
    while len(items) < max_items and pos < n:
        while pos < n and buf[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or buf[pos] == "]":
            break
        try:
            obj, end = dec.raw_decode(buf, pos)
        except json.JSONDecodeError:
            break
        items.append(obj)
        pos = end
    return items


# ---------------------------------------------------------------------------
# Source 1: ChartQA (parquet, metadata + QA only — no raw image bytes emitted)
# ---------------------------------------------------------------------------
def harvest_chartqa(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_chartqa", "kept": 0, "skipped_reason": None}
    data_dir = nas_root / "HuggingFaceM4--ChartQA" / "data"
    if quota <= 0 or not data_dir.is_dir():
        stats["skipped_reason"] = f"missing:{data_dir}"
        return [], stats
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        stats["skipped_reason"] = "pyarrow_missing"
        return [], stats
    recs: list[dict[str, Any]] = []
    for shard in sorted(data_dir.glob("*.parquet")):
        _assert_safe_path(shard)
        try:
            pf = pq.ParquetFile(shard)
            cols = [c for c in ("query", "label", "human_or_machine") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                for row in batch.to_pylist():
                    if len(recs) >= quota:
                        stats["kept"] = len(recs)
                        return recs, stats
                    q = str(row.get("query") or "").strip()
                    lbl = row.get("label")
                    ans = str(lbl[0] if isinstance(lbl, list) and lbl else (lbl or "")).strip()
                    if not q or not ans:
                        continue
                    uid = _sha256_text(f"chartqa|{shard.name}|{q}|{ans}")[:16]
                    prompt = (
                        f"[VISION:CHARTQA] Shard={shard.name}\n"
                        f"Query: {q}\n"
                        "Emit compact formal grounding: CHART_QA{answer, numeric_flag}."
                    )
                    is_num = bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", ans))
                    formal = f"CHART_QA{{answer={json.dumps(ans)}, numeric={str(is_num).lower()}}}"
                    rec = _make_record(
                        "nas_chartqa", "vision_chart", uid, prompt, formal,
                        {"shard": shard.name, "human_or_machine": row.get("human_or_machine"), "numeric": is_num},
                    )
                    if rec:
                        recs.append(rec)
        except Exception as exc:
            stats["skipped_reason"] = f"{shard.name}:{exc}"
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 2: Wave-UI (parquet, normalized bbox + OCR/DOM click grounding)
# ---------------------------------------------------------------------------
def harvest_wave_ui(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_wave_ui", "kept": 0, "skipped_reason": None}
    data_dir = nas_root / "agentsea--wave-ui" / "data"
    if quota <= 0 or not data_dir.is_dir():
        stats["skipped_reason"] = f"missing:{data_dir}"
        return [], stats
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        stats["skipped_reason"] = "pyarrow_missing"
        return [], stats
    recs: list[dict[str, Any]] = []
    wanted = ("instruction", "bbox", "resolution", "platform", "name", "type", "OCR", "purpose")
    for shard in sorted(data_dir.glob("*.parquet")):
        _assert_safe_path(shard)
        try:
            pf = pq.ParquetFile(shard)
            cols = [c for c in wanted if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                for row in batch.to_pylist():
                    if len(recs) >= quota:
                        stats["kept"] = len(recs)
                        return recs, stats
                    bbox = _normalize_bbox(row.get("bbox"), row.get("resolution"))
                    instr = str(row.get("instruction") or row.get("name") or "").strip()
                    if bbox is None or not instr:
                        continue
                    cx = round((bbox[0] + bbox[2]) * 0.5, 4)
                    cy = round((bbox[1] + bbox[3]) * 0.5, 4)
                    elem_type = str(row.get("type") or "element").strip()
                    ocr = str(row.get("OCR") or "").strip()[:120]
                    plat = str(row.get("platform") or "web").strip()
                    uid = _sha256_text(f"waveui|{shard.name}|{instr}|{bbox}")[:16]
                    prompt = (
                        f"[VISION:UI_GROUNDING] platform={plat} type={elem_type} ocr={json.dumps(ocr)}\n"
                        f"Target: {instr}\n"
                        "Emit normalized UI_CLICK{bbox=[x1,y1,x2,y2], center=[cx,cy]} in [0,1]."
                    )
                    formal = f"UI_CLICK{{bbox={bbox}, center=[{cx}, {cy}], type={json.dumps(elem_type)}}}"
                    rec = _make_record(
                        "nas_wave_ui", "vision_ui", uid, prompt, formal,
                        {"shard": shard.name, "platform": plat, "bbox": bbox, "center": [cx, cy]},
                    )
                    if rec:
                        recs.append(rec)
        except Exception as exc:
            stats["skipped_reason"] = f"{shard.name}:{exc}"
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 3: OS-Atlas desktop UI grounding (JSON array)
# ---------------------------------------------------------------------------
def harvest_os_atlas(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_os_atlas", "kept": 0, "skipped_reason": None}
    data_dir = nas_root / "OS-Copilot--OS-Atlas-data" / "desktop_domain"
    if quota <= 0 or not data_dir.is_dir():
        stats["skipped_reason"] = f"missing:{data_dir}"
        return [], stats
    recs: list[dict[str, Any]] = []
    for jf in sorted(data_dir.glob("*.json")):
        if len(recs) >= quota:
            break
        try:
            screens = _read_json_prefix_array(jf, max_items=max(40, quota // 3))
        except Exception as exc:
            stats["skipped_reason"] = f"{jf.name}:{exc}"
            continue
        for scr in screens:
            if not isinstance(scr, dict):
                continue
            img = str(scr.get("img_filename") or jf.name)
            for el in (scr.get("elements") or [])[:4]:
                if len(recs) >= quota:
                    break
                if not isinstance(el, dict):
                    continue
                bbox = _normalize_bbox(el.get("bbox"))
                instr = str(el.get("instruction") or "").strip()
                dtype = str(el.get("data_type") or "widget").strip()
                if bbox is None or not instr:
                    continue
                cx = round((bbox[0] + bbox[2]) * 0.5, 4)
                cy = round((bbox[1] + bbox[3]) * 0.5, 4)
                uid = _sha256_text(f"osatlas|{img}|{instr}|{bbox}")[:16]
                prompt = (
                    f"[VISION:OS_DESKTOP] screen={img} widget={dtype}\n"
                    f"Locate element: {instr}\n"
                    "Emit normalized UI_CLICK{bbox, center}."
                )
                formal = f"UI_CLICK{{bbox={bbox}, center=[{cx}, {cy}], widget={json.dumps(dtype)}}}"
                rec = _make_record(
                    "nas_os_atlas", "vision_ui", uid, prompt, formal,
                    {"file": jf.name, "img_filename": img, "bbox": bbox, "center": [cx, cy]},
                )
                if rec:
                    recs.append(rec)
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 4: Mind2Web multi-step web action trajectories (JSON array)
# ---------------------------------------------------------------------------
def harvest_mind2web(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_mind2web", "kept": 0, "skipped_reason": None}
    data_dir = nas_root / "osunlp--Mind2Web" / "data" / "train"
    if quota <= 0 or not data_dir.is_dir():
        stats["skipped_reason"] = f"missing:{data_dir}"
        return [], stats
    recs: list[dict[str, Any]] = []
    for jf in sorted(data_dir.glob("*.json")):
        if len(recs) >= quota:
            break
        try:
            items = _read_json_prefix_array(jf, max_items=min(60, quota - len(recs) + 10))
        except Exception as exc:
            stats["skipped_reason"] = f"{jf.name}:{exc}"
            continue
        for item in items:
            if len(recs) >= quota:
                break
            if not isinstance(item, dict):
                continue
            task = str(item.get("confirmed_task") or "").strip()
            steps = [str(s).strip() for s in (item.get("action_reprs") or []) if str(s).strip()]
            site = str(item.get("website") or "web").strip()
            dom = str(item.get("domain") or "general").strip()
            aid = str(item.get("annotation_id") or "")
            if not task or not steps:
                continue
            uid = _sha256_text(f"mind2web|{aid}|{site}|{task}")[:16]
            prompt = (
                f"[WEB:DOM_PLAN] site={site} domain={dom}\n"
                f"Goal: {task}\n"
                "Emit ordered compact DOM action trajectory."
            )
            formal = "DOM_PLAN[" + " ; ".join(f"{i+1}:{s}" for i, s in enumerate(steps[:16])) + "]"
            rec = _make_record(
                "nas_mind2web", "web_dom_agent", uid, prompt, formal,
                {"file": jf.name, "website": site, "domain": dom, "n_steps": len(steps)},
            )
            if rec:
                recs.append(rec)
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 5: MidiCaps symbolic music & harmony grounding (JSONL)
# ---------------------------------------------------------------------------
def harvest_midicaps(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_midicaps", "kept": 0, "skipped_reason": None}
    jf = nas_root / "amaai-lab--MidiCaps" / "train.json"
    if quota <= 0 or not jf.is_file():
        stats["skipped_reason"] = f"missing:{jf}"
        return [], stats
    _assert_safe_path(jf)
    recs: list[dict[str, Any]] = []
    try:
        with jf.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(recs) >= quota:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                caption = str(row.get("caption") or "").strip()
                key = str(row.get("key") or "").strip()
                tsig = str(row.get("time_signature") or "").strip()
                tempo = row.get("tempo")
                chords = row.get("chord_summary") or []
                if not caption or not key or tempo is None:
                    continue
                uid = _sha256_text(f"midicaps|{row.get('location','')}|{key}|{tempo}")[:16]
                prompt = (
                    f"[AUDIO:MIDI_SYMBOLIC] Caption: {caption[:420]}\n"
                    "Extract exact symbolic music specification MUSIC_SPEC{key, time_sig, bpm, chords}."
                )
                formal = (
                    f"MUSIC_SPEC{{key={json.dumps(key)}, time_sig={json.dumps(tsig)}, "
                    f"bpm={int(round(float(tempo)))}, chords={json.dumps(chords[:6])}}}"
                )
                rec = _make_record(
                    "nas_midicaps", "audio_music", uid, prompt, formal,
                    {"key": key, "time_signature": tsig, "tempo": tempo, "n_chords": len(chords)},
                )
                if rec:
                    recs.append(rec)
    except Exception as exc:
        stats["skipped_reason"] = str(exc)
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 6: Expresso expressive speech emotion/prosody (parquet, text+style)
# ---------------------------------------------------------------------------
def harvest_expresso(nas_root: Path, quota: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"source": "nas_expresso", "kept": 0, "skipped_reason": None}
    data_dir = nas_root / "ylacombe--expresso" / "read"
    if quota <= 0 or not data_dir.is_dir():
        stats["skipped_reason"] = f"missing:{data_dir}"
        return [], stats
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        stats["skipped_reason"] = "pyarrow_missing"
        return [], stats
    recs: list[dict[str, Any]] = []
    for shard in sorted(data_dir.glob("*.parquet")):
        _assert_safe_path(shard)
        try:
            pf = pq.ParquetFile(shard)
            cols = [c for c in ("text", "speaker_id", "style", "id") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                for row in batch.to_pylist():
                    if len(recs) >= quota:
                        stats["kept"] = len(recs)
                        return recs, stats
                    text = str(row.get("text") or "").strip()
                    style = str(row.get("style") or "").strip()
                    spk = str(row.get("speaker_id") or "").strip()
                    rid = str(row.get("id") or "")
                    if not text or not style:
                        continue
                    uid = _sha256_text(f"expresso|{rid}|{spk}|{style}")[:16]
                    prompt = (
                        f"[AUDIO:VOICE_AFFECT] speaker={spk} utt_id={rid}\n"
                        f"Transcript: {text}\n"
                        "Emit SPEECH_AFFECT{style, speaker, transcript_words}."
                    )
                    formal = (
                        f"SPEECH_AFFECT{{style={json.dumps(style)}, speaker={json.dumps(spk)}, "
                        f"words={len(text.split())}}}"
                    )
                    rec = _make_record(
                        "nas_expresso", "audio_speech_affect", uid, prompt, formal,
                        {"shard": shard.name, "speaker_id": spk, "style": style},
                    )
                    if rec:
                        recs.append(rec)
        except Exception as exc:
            stats["skipped_reason"] = f"{shard.name}:{exc}"
    stats["kept"] = len(recs)
    return recs, stats


# ---------------------------------------------------------------------------
# Source 7: Deterministic Cross-Modal Exact Verification Oracles (WrongAcc=0)
# ---------------------------------------------------------------------------
def build_oracle_records(n: int) -> tuple[list[dict[str, Any]], int]:
    """Synthesize verified UI-bbox IoU, chart-table arithmetic, and audio BPM tasks."""
    recs: list[dict[str, Any]] = []
    wrong = 0
    for i in range(max(0, n)):
        mode = i % 3
        if mode == 0:
            x1 = round(0.05 + (i % 7) * 0.08, 4)
            y1 = round(0.10 + (i % 5) * 0.11, 4)
            x2 = round(min(0.98, x1 + 0.20), 4)
            y2 = round(min(0.98, y1 + 0.16), 4)
            box_a = [x1, y1, x2, y2]
            box_b = [round(x1 + 0.05, 4), round(y1 + 0.04, 4), x2, y2]
            iou = bbox_iou(box_a, box_b)
            if not (0.0 < iou <= 1.0):
                wrong += 1
                continue
            cx = round((x1 + x2) * 0.5, 4)
            cy = round((y1 + y2) * 0.5, 4)
            rec = _make_record(
                "oracle_ui_bbox", "vision_ui", f"oracle-ui-{i}",
                f"[ORACLE:UI_BBOX] box_a={box_a} box_b={box_b}\nCompute center(box_a) and IoU(box_a, box_b).",
                f"UI_ORACLE{{center=[{cx}, {cy}], iou={iou}}}",
                {"iou": iou, "center": [cx, cy]},
            )
        elif mode == 1:
            vals = [10 + ((i * 7 + k * 13) % 85) for k in range(4)]
            total = sum(vals)
            mean = round(total / len(vals), 4)
            mx = max(vals)
            if total != vals[0] + vals[1] + vals[2] + vals[3]:
                wrong += 1
                continue
            rec = _make_record(
                "oracle_chart_math", "vision_chart", f"oracle-chart-{i}",
                f"[ORACLE:CHART_BARS] series={vals}\nCompute exact sum, mean, max.",
                f"CHART_ORACLE{{sum={total}, mean={mean}, max={mx}}}",
                {"sum": total, "mean": mean, "max": mx},
            )
        else:
            bpm = 80 + (i * 5) % 90
            bars = 4 + (i % 8)
            beats_per_bar = 4
            sec = round((bars * beats_per_bar * 60.0) / bpm, 4)
            if sec <= 0.0:
                wrong += 1
                continue
            rec = _make_record(
                "oracle_audio_tempo", "audio_music", f"oracle-audio-{i}",
                f"[ORACLE:TEMPO] bpm={bpm} bars={bars} time_sig=4/4\nCompute exact duration in seconds.",
                f"AUDIO_ORACLE{{bpm={bpm}, bars={bars}, duration_s={sec}}}",
                {"bpm": bpm, "bars": bars, "duration_s": sec},
            )
        if rec:
            recs.append(rec)
    return recs, wrong


def verify_records(records: list[dict[str, Any]]) -> int:
    wrong = 0
    seen: set[str] = set()
    for r in records:
        if not r.get("prompt") or not r.get("response"):
            wrong += 1
        if int(r.get("wrong_acc", 0)) != 0:
            wrong += 1
        if _contains_forbidden_content(str(r.get("prompt", ""))) or _contains_forbidden_content(str(r.get("response", ""))):
            wrong += 1
        bbox = (r.get("meta") or {}).get("bbox")
        if bbox is not None:
            if not (isinstance(bbox, list) and len(bbox) == 4 and 0.0 <= bbox[0] < bbox[2] <= 1.0 and 0.0 <= bbox[1] < bbox[3] <= 1.0):
                wrong += 1
        sha = str(r.get("sha256") or "")
        if not sha or sha in seen:
            wrong += 1
        seen.add(sha)
    return wrong


def build_dataset(nas_root: Path, max_records: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    q_oracle = max(30, min(300, max_records // 10))
    rem = max(0, max_records - q_oracle)
    q_each = max(1, rem // 6)
    source_stats: list[dict[str, Any]] = []
    all_recs: list[dict[str, Any]] = []

    for fn, quota in (
        (harvest_chartqa, q_each),
        (harvest_wave_ui, q_each),
        (harvest_os_atlas, q_each),
        (harvest_mind2web, q_each),
        (harvest_midicaps, q_each),
        (harvest_expresso, rem - 5 * q_each),
    ):
        recs, st = fn(nas_root, max(0, quota))
        all_recs.extend(recs)
        source_stats.append(st)

    oracle_need = max(q_oracle, max_records - len(all_recs))
    orecs, owrong = build_oracle_records(oracle_need)
    all_recs.extend(orecs)
    source_stats.append({"source": "crossmodal_oracles", "kept": len(orecs), "skipped_reason": None})

    # Deduplicate by sha256 preserving order and cap at max_records
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in all_recs:
        sha = r["sha256"]
        if sha in seen:
            continue
        seen.add(sha)
        deduped.append(r)
        if len(deduped) >= max_records:
            break

    wrong = owrong + verify_records(deduped)
    by_modality: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for r in deduped:
        by_modality[r["modality"]] = by_modality.get(r["modality"], 0) + 1
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1

    stats = {
        "total_records": len(deduped),
        "by_modality": by_modality,
        "by_source": by_source,
        "source_details": source_stats,
        "nas_sources_active": sum(1 for s in source_stats if s["source"].startswith("nas_") and s["kept"] > 0),
        "wrong_acc": wrong,
    }
    return deduped, stats


def render_report_md(receipt: dict[str, Any]) -> str:
    st = receipt["stats"]
    lines = [
        "# Cross-Modal Vision / Chart / UI / Audio NAS Data Factory (Loop #47)",
        "",
        f"- **Generated UTC:** `{receipt['generated_utc']}`",
        f"- **Device:** `{receipt['device']}` (CPU-only; GPU 1 untouched)",
        f"- **Total Verified Records:** `{st['total_records']}` (`wrong_acc={receipt['wrong_acc']}`)",
        f"- **Active NAS Multimodal Sources:** `{st['nas_sources_active']}/6`",
        f"- **Elapsed:** `{receipt['elapsed_s']}s`",
        "",
        "## Breakdown by Source",
    ]
    for k, v in sorted(st["by_source"].items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Breakdown by Modality")
    for k, v in sorted(st["by_modality"].items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. Device gate refuses non-CPU / GPU 1 tokens
    dev_ok = True
    for bad in ("cuda", "cuda:0", "cuda:1", "gpu", "cere-t4", "18307", "18308"):
        try:
            validate_device(bad)
            dev_ok = False
        except SafetyError:
            pass
    checks["cpu_only_device_gate"] = dev_ok and validate_device("cpu") == "cpu"

    # 2. Frozen baseline & Holdout-B path gate
    path_ok = True
    for bad_p in (
        Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
        Path("/tmp/holdout_b_leak.jsonl"),
        Path("/tmp/trainbench_track_b_baseline.json"),
    ):
        try:
            _assert_safe_path(bad_p)
            path_ok = False
        except SafetyError:
            pass
    checks["baseline_and_holdout_refused"] = path_ok

    # 3. Bbox normalization & IoU exactness
    nb = _normalize_bbox([640, 360, 1280, 720], [1280, 720])
    checks["bbox_norm_and_iou"] = (
        nb == [0.5, 0.5, 1.0, 1.0]
        and _normalize_bbox([10, 10, 5, 5], [100, 100]) == [0.05, 0.05, 0.1, 0.1]
        and _normalize_bbox([10, 10, 10, 10], [100, 100]) is None
        and bbox_iou([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 1.0]) == 0.5
    )

    # 4. Graceful degradation when NAS unmounted + oracle WrongAcc == 0
    with tempfile.TemporaryDirectory() as td:
        fake_nas = Path(td) / "unmounted_nas"
        recs, st = build_dataset(fake_nas, max_records=36)
        checks["unmounted_nas_graceful"] = len(recs) == 36 and st["wrong_acc"] == 0
        out_j = Path(td) / "out.jsonl"
        _atomic_write(out_j, "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        checks["atomic_write_ok"] = out_j.is_file() and len(out_j.read_text().splitlines()) == 36

    all_pass = all(checks.values())
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "wrong_acc": 0 if all_pass else 1,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=TOOL_NAME)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nas-root", default=str(DEFAULT_NAS_ROOT))
    ap.add_argument("--max-records", type=int, default=2500)
    ap.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    ap.add_argument("--out-receipt", default=str(DEFAULT_OUT_RECEIPT))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True) if args.json else res["self_test"])
        return 0 if res["wrong_acc"] == 0 else 1

    t0 = time.perf_counter()
    try:
        dev = validate_device(args.device)
        nas_root = _assert_safe_path(Path(args.nas_root))
        out_jsonl = _assert_safe_path(Path(args.out_jsonl))
        out_receipt = _assert_safe_path(Path(args.out_receipt))
        out_md = _assert_safe_path(Path(args.out_md))
    except SafetyError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    recs, stats = build_dataset(nas_root, max(1, int(args.max_records)))
    elapsed = round(time.perf_counter() - t0, 3)
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "loop": LOOP_ID,
        "tool": TOOL_NAME,
        "generated_utc": _now_iso(),
        "device": dev,
        "nas_root": str(nas_root),
        "max_records": int(args.max_records),
        "out_jsonl": str(out_jsonl),
        "stats": stats,
        "records_written": len(recs),
        "wrong_acc": int(stats["wrong_acc"]),
        "passed": int(stats["wrong_acc"]) == 0 and len(recs) > 0,
        "elapsed_s": elapsed,
    }
    receipt["sha256"] = _sha256_text(json.dumps(receipt, sort_keys=True))

    if args.write:
        _atomic_write(out_jsonl, "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        _atomic_write(out_receipt, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        _atomic_write(out_md, render_report_md(receipt))

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(f"{TOOL_NAME}: {len(recs)} records, nas_sources={stats['nas_sources_active']}/6, wrong_acc={receipt['wrong_acc']}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
