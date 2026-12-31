#!/usr/bin/env python3
"""Daily Hugging Face Model Scout -> NAS -> Upgrade-Path -> A/B -> Lessons RSI Loop.

Queries HF trending models across Axon/CereWorld's 5 stack slots:
  - coding_moe       -> teacher_distill
  - reviewer_judge   -> dropin_ab
  - reranker_embed   -> dropin_ab
  - 3d_video_sensory -> dropin_ab
  - looped_arch      -> archevolve_seed

Respects Blackwell VRAM caps (<= 64 GiB default). Daily NAS downloads are
unlimited by default (max_gb_per_day <= 0 = unlimited; a positive value caps
the daily budget), and NEVER bypasses gated model license checks — unapproved
gated models are written to `HF_GATED_APPROVAL_QUEUE.md` with direct 1-click URLs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.hf_model_scout_rsi/1"
DEFAULT_NAS_DIR = Path("/mnt/nas/Models/hf-scout")
DEFAULT_HF_CACHE_DIR = Path("/mnt/nas/Models/.hf_cache")
DEFAULT_LEDGER_PATH = Path("/var/lib/axon-forge/telemetry/HF_MODEL_SCOUT_LEDGER.jsonl")
DEFAULT_GATED_QUEUE_PATH = Path("/var/lib/axon-forge/telemetry/HF_GATED_APPROVAL_QUEUE.md")
DEFAULT_GIANT_MOE_QUEUE_PATH = Path("/var/lib/axon-forge/telemetry/HF_GIANT_FRONTIER_MOE_QUEUE.jsonl")

SLOT_UPGRADE_PATH: dict[str, str] = {
    "coding_moe": "teacher_distill",
    "reviewer_judge": "dropin_ab",
    "reranker_embed": "dropin_ab",
    "3d_video_sensory": "dropin_ab",
    "looped_arch": "archevolve_seed",
    "other": "skip",
}

SLOT_PRIORITY_BONUS: dict[str, float] = {
    "reviewer_judge": 40.0,
    "coding_moe": 35.0,
    "reranker_embed": 30.0,
    "3d_video_sensory": 30.0,
    "looped_arch": 25.0,
    "other": 0.0,
}

_SENSORY_PIPELINES = frozenset({
    "image-to-3d",
    "text-to-3d",
    "image-to-video",
    "text-to-video",
    "image-to-image",
    "text-to-image",
    "text-to-speech",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_hf_candidate(meta: dict[str, Any], *, max_vram_gb: float = 64.0) -> dict[str, Any]:
    """Classify an HF model dict into (slot, upgrade_path, vram_ok, score)."""
    repo_id = str(meta.get("id") or meta.get("repo_id") or "").strip()
    pipe = str(meta.get("pipeline_tag") or "").strip().lower()
    tags = [str(t).lower() for t in (meta.get("tags") or [])]
    hay = " ".join([repo_id.lower(), pipe, *tags])
    size_gb = max(0.0, float(meta.get("size_gb") or 0.0))
    likes = max(0, int(meta.get("likes") or 0))
    trending = max(0.0, float(meta.get("trendingScore") or meta.get("trending_score") or 0.0))
    gated = bool(meta.get("gated", False))
    approved = bool(meta.get("approved", not gated))

    # Deterministic priority order matching our stack slots
    if any(k in hay for k in ("decision-model", "decision", "reward", "verifier", "judge", "critic", "prm")):
        slot = "reviewer_judge"
    elif any(k in hay for k in ("rerank", "embedding", "embed")) or pipe == "feature-extraction":
        slot = "reranker_embed"
    elif pipe in _SENSORY_PIPELINES or any(
        k in hay for k in ("image-to-3d", "gaussian-splatting", "flito", "flux", "ltx-", "minimax-h3", "streamrender")
    ):
        slot = "3d_video_sensory"
    elif any(k in hay for k in ("looped", "glm_loop", "dory", "neutrino", "fermion-kv", "elastic-latent", "deltaproduct")):
        slot = "looped_arch"
    elif (
        any(k in hay for k in ("mixture-of-experts", "moe", "a3b", "a7b", "cascade", "nemochonk", "deepseek", "qwen4", "coding", "swe", "agent"))
        and pipe in ("text-generation", "image-text-to-text", "")
    ):
        slot = "coding_moe"
    else:
        slot = "other"

    upgrade_path = SLOT_UPGRADE_PATH[slot]
    vram_ok = (size_gb <= float(max_vram_gb)) if size_gb > 0.0 else (slot == "looped_arch")
    score = round(
        SLOT_PRIORITY_BONUS[slot]
        + min(trending, 2000.0) * 0.1
        + math.log1p(likes) * 5.0
        + (15.0 if vram_ok else -50.0),
        3,
    )
    return {
        "repo_id": repo_id,
        "pipeline_tag": pipe,
        "slot": slot,
        "upgrade_path": upgrade_path,
        "size_gb": round(size_gb, 2),
        "likes": likes,
        "trending_score": round(trending, 2),
        "gated": gated,
        "approved": approved,
        "vram_ok": vram_ok,
        "score": score,
        "approval_url": f"https://huggingface.co/{repo_id}" if repo_id else "",
    }


def load_seen_repo_ids(ledger_path: Path | str = DEFAULT_LEDGER_PATH) -> set[str]:
    """Load previously scouted/recorded repo_ids from the JSONL ledger."""
    p = Path(ledger_path)
    seen: set[str] = set()
    if not p.is_file():
        return seen
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = str(row.get("repo_id") or "").strip()
        if rid:
            seen.add(rid)
    return seen


def select_daily_downloads(
    candidates: list[dict[str, Any]],
    *,
    seen_ids: set[str] | None = None,
    max_gb_per_day: float = 0.0,
    max_vram_gb: float = 64.0,
    max_giant_nas_gb: float = 1200.0,
) -> dict[str, Any]:
    """Rank candidates, enforce dedup + VRAM + daily budget (if > 0), and separate gated models."""
    seen = set(seen_ids or set())
    classified: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    giant_frontier_moe_queue: list[dict[str, Any]] = []
    batch_seen: set[str] = set()

    for meta in candidates:
        item = classify_hf_candidate(meta, max_vram_gb=max_vram_gb)
        rid = item["repo_id"]
        if not rid or rid in batch_seen:
            continue
        batch_seen.add(rid)
        if rid in seen:
            skipped.append({**item, "skip_reason": "already_seen"})
            continue
        if item["slot"] == "other":
            skipped.append({**item, "skip_reason": "irrelevant_slot"})
            continue
        classified.append(item)

    classified.sort(key=lambda x: (-float(x["score"]), x["repo_id"]))

    download_queue: list[dict[str, Any]] = []
    gated_queue: list[dict[str, Any]] = []
    used_gb = 0.0

    for item in classified:
        if item["gated"] and not item["approved"]:
            gated_queue.append(item)
            continue
        if not item["vram_ok"]:
            if item["slot"] in ("coding_moe", "looped_arch") and float(item["size_gb"]) <= float(max_giant_nas_gb):
                giant_frontier_moe_queue.append({**item, "upgrade_path": "nas_late_graft_harvest", "nas_lane": "giant_frontier_moe"})
            else:
                skipped.append({**item, "skip_reason": f"exceeds_vram_cap_{max_vram_gb:.1f}gb"})
            continue
        sz = float(item["size_gb"])
        if float(max_gb_per_day) > 0.0 and used_gb + sz > float(max_gb_per_day):
            skipped.append({**item, "skip_reason": f"exceeds_daily_budget_{max_gb_per_day:.1f}gb"})
            continue
        used_gb += sz
        download_queue.append(item)

    return {
        "schema": SCHEMA,
        "download_queue": download_queue,
        "gated_queue": gated_queue,
        "giant_frontier_moe_queue": giant_frontier_moe_queue,
        "skipped": skipped,
        "planned_gb": round(used_gb, 2),
        "max_gb_per_day": float(max_gb_per_day),
        "max_vram_gb": float(max_vram_gb),
    }


def write_gated_approval_queue(gated_items: list[dict[str, Any]], out_path: Path | str = DEFAULT_GATED_QUEUE_PATH) -> Path:
    """Write a human-readable 1-click Hugging Face license approval checklist."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Hugging Face Gated Model Approval Queue",
        "",
        f"Updated: `{_utc_now_iso()}`",
        "",
        "These models require manual license approval on Hugging Face before automated NAS download:",
        "",
    ]
    if not gated_items:
        lines.append("- _(None pending)_")
    else:
        for item in gated_items:
            rid = item.get("repo_id", "")
            url = item.get("approval_url") or f"https://huggingface.co/{rid}"
            sz = item.get("size_gb", 0.0)
            slot = item.get("slot", "other")
            path = item.get("upgrade_path", "skip")
            lines.append(f"- [ ] **{rid}** (`{sz:.1f} GiB`, slot=`{slot}`, track=`{path}`) — {url}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_giant_frontier_moe_queue(items: list[dict[str, Any]], out_path: Path | str = DEFAULT_GIANT_MOE_QUEUE_PATH, nas_dir: Path | str = DEFAULT_NAS_DIR) -> Path:
    """Append giant frontier MoE models for NAS Late-Graft Harvesting."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing_repos: set[str] = set()
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    existing_repos.add(str(json.loads(line).get("repo_id", "")).strip())
                except json.JSONDecodeError:
                    pass
    with p.open("a", encoding="utf-8") as fh:
        for item in items:
            rid = str(item.get("repo_id") or "").strip()
            if not rid or rid in existing_repos:
                continue
            existing_repos.add(rid)
            entry = {
                "schema": SCHEMA,
                "event": "giant_frontier_moe_queued",
                "ts_utc": _utc_now_iso(),
                "repo_id": rid,
                "slot": item.get("slot"),
                "size_gb": item.get("size_gb"),
                "upgrade_path": item.get("upgrade_path", "nas_late_graft_harvest"),
                "target_nas_dir": str(nas_dir),
                "approval_url": item.get("approval_url", ""),
            }
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return p


def record_ab_outcome(
    repo_id: str,
    incumbent: str,
    slot: str,
    metrics: dict[str, Any],
    promoted: bool,
    why: str,
    *,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    lessons_md_path: Path | str | None = None,
) -> dict[str, Any]:
    """Append a verified A/B outcome record to the JSONL ledger and optional deduplicated lessons log."""
    lp = Path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": SCHEMA,
        "event": "ab_outcome",
        "ts_utc": _utc_now_iso(),
        "repo_id": str(repo_id).strip(),
        "incumbent": str(incumbent).strip(),
        "slot": str(slot).strip(),
        "metrics": dict(metrics or {}),
        "promoted": bool(promoted),
        "why": str(why).strip(),
        "wrong_acc": 0,
    }
    with lp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

    lesson_appended = False
    if lessons_md_path is not None:
        mp = Path(lessons_md_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        existing = mp.read_text(encoding="utf-8", errors="replace") if mp.is_file() else ""
        marker = f"[hf-scout:{record['repo_id']}]"
        if marker not in existing:
            verdict = "PROMOTED" if record["promoted"] else "REJECTED"
            metrics_str = ", ".join(f"{k}={v}" for k, v in sorted(record["metrics"].items()))
            entry = (
                f"\n- {marker} **{verdict}** `{record['repo_id']}` vs `{record['incumbent']}` "
                f"(slot=`{record['slot']}`; {metrics_str}) — **Why:** {record['why']}\n"
            )
            with mp.open("a", encoding="utf-8") as fh:
                fh.write(entry)
            lesson_appended = True
    record["lesson_appended"] = lesson_appended
    return record


def _check_gated_access(repo_id: str) -> bool:
    """Return True only if local HF token already has sanctioned access to a gated repo."""
    try:
        from huggingface_hub import auth_check  # type: ignore

        auth_check(repo_id)
        return True
    except Exception:
        return False


def fetch_hf_trending_candidates(limit: int = 25, timeout_s: float = 10.0) -> list[dict[str, Any]]:
    """Fetch trending HF models + blob sizes across key pipeline tags (fail-soft)."""
    urls = [
        f"https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit={int(limit)}",
        f"https://huggingface.co/api/models?pipeline_tag=feature-extraction&sort=trendingScore&direction=-1&limit={max(5, int(limit) // 3)}",
        f"https://huggingface.co/api/models?pipeline_tag=image-to-3d&sort=trendingScore&direction=-1&limit={max(5, int(limit) // 3)}",
    ]
    raw_by_id: dict[str, dict[str, Any]] = {}
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AxonHFModelScout/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                items = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in items:
                rid = str(item.get("id") or "").strip()
                if rid and rid not in raw_by_id:
                    raw_by_id[rid] = item
        except Exception:
            continue

    enriched: list[dict[str, Any]] = []
    for rid, item in raw_by_id.items():
        size_gb = 0.0
        gated = bool(item.get("gated", False))
        try:
            req = urllib.request.Request(
                f"https://huggingface.co/api/models/{rid}?blobs=true",
                headers={"User-Agent": "AxonHFModelScout/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                detail = json.loads(resp.read().decode("utf-8", errors="replace"))
            gated = bool(detail.get("gated", gated))
            siblings = detail.get("siblings") or []
            total_b = sum(int(s.get("size") or (s.get("lfs") or {}).get("size") or 0) for s in siblings)
            size_gb = total_b / float(1024**3)
        except Exception:
            pass
        approved = True if not gated else _check_gated_access(rid)
        enriched.append({
            "id": rid,
            "pipeline_tag": item.get("pipeline_tag") or "",
            "tags": item.get("tags") or [],
            "likes": item.get("likes") or 0,
            "trendingScore": item.get("trendingScore") or 0.0,
            "size_gb": round(size_gb, 2),
            "gated": gated,
            "approved": approved,
        })
    return enriched


def run_daily_scout(
    *,
    candidates: list[dict[str, Any]] | None = None,
    download: bool = False,
    nas_dir: Path | str = DEFAULT_NAS_DIR,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    gated_queue_path: Path | str = DEFAULT_GATED_QUEUE_PATH,
    giant_moe_queue_path: Path | str = DEFAULT_GIANT_MOE_QUEUE_PATH,
    max_gb_per_day: float = 0.0,
    max_vram_gb: float = 64.0,
    max_giant_nas_gb: float = 1200.0,
    limit: int = 25,
) -> dict[str, Any]:
    """Execute one daily HF scout pass: classify, gate-queue, optionally download to NAS, and log."""
    fetched = list(candidates) if candidates is not None else fetch_hf_trending_candidates(limit=limit)
    seen = load_seen_repo_ids(ledger_path)
    plan = select_daily_downloads(
        fetched,
        seen_ids=seen,
        max_gb_per_day=max_gb_per_day,
        max_vram_gb=max_vram_gb,
        max_giant_nas_gb=max_giant_nas_gb,
    )
    write_gated_approval_queue(plan["gated_queue"], gated_queue_path)
    write_giant_frontier_moe_queue(plan["giant_frontier_moe_queue"], giant_moe_queue_path, nas_dir=nas_dir)

    downloaded: list[dict[str, Any]] = []
    if download and plan["download_queue"]:
        os.environ["HF_HOME"] = str(DEFAULT_HF_CACHE_DIR)
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        from huggingface_hub import snapshot_download  # type: ignore

        ndir = Path(nas_dir)
        ndir.mkdir(parents=True, exist_ok=True)
        lp = Path(ledger_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        for item in plan["download_queue"]:
            rid = item["repo_id"]
            local_dir = ndir / rid.replace("/", "--")
            try:
                snapshot_download(repo_id=rid, local_dir=str(local_dir), max_workers=8)
                rec = {
                    "schema": SCHEMA,
                    "event": "nas_downloaded",
                    "ts_utc": _utc_now_iso(),
                    "repo_id": rid,
                    "slot": item["slot"],
                    "upgrade_path": item["upgrade_path"],
                    "size_gb": item["size_gb"],
                    "local_dir": str(local_dir),
                    "ok": True,
                }
            except Exception as exc:
                rec = {
                    "schema": SCHEMA,
                    "event": "nas_download_failed",
                    "ts_utc": _utc_now_iso(),
                    "repo_id": rid,
                    "slot": item["slot"],
                    "upgrade_path": item["upgrade_path"],
                    "size_gb": item["size_gb"],
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}"[:240],
                }
            downloaded.append(rec)
            with lp.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "fetched_count": len(fetched),
        "download_queue_count": len(plan["download_queue"]),
        "gated_queue_count": len(plan["gated_queue"]),
        "giant_frontier_moe_queue_count": len(plan["giant_frontier_moe_queue"]),
        "skipped_count": len(plan["skipped"]),
        "planned_gb": plan["planned_gb"],
        "downloaded": downloaded,
        "plan": plan,
    }


def trigger_post_download_harvest(*, dry_run: bool = False, stage5_max_experts: int = 128) -> dict[str, Any]:
    """Closed-loop HF post-download pipeline: Harvest (Stages 1-7 + Catalog + CogEvolve) -> MoMEvolve Smelt -> Cross-Evolve Bus."""
    repo_root = Path(__file__).resolve().parents[2]
    guard = repo_root / "tools" / "forge_inkling_eval" / "axon_rsi_guard.py"
    steps = [
        (
            "frontier_deep_harvest",
            [
                sys.executable, str(guard), "--lane", "cpu_heavy", "--min-ram-gb", "4", "--wait-s", "30",
                "--job-name", "hf-auto-harvest", "--",
                sys.executable, str(repo_root / "tools" / "forge_inkling_eval" / "frontier_deep_harvest.py"),
                "--run-live", "--stage5-max-experts", str(int(stage5_max_experts)),
            ],
        ),
        (
            "momevolve_dedup_smelt",
            [
                sys.executable, str(guard), "--lane", "cpu_heavy", "--min-ram-gb", "4", "--wait-s", "30",
                "--job-name", "hf-auto-momevolve", "--",
                sys.executable, str(repo_root / "tools" / "forge_inkling_eval" / "mom_niche_league_tournament.py"),
                "--run-live", "--use-governor-budget",
            ],
        ),
        (
            "asi_pillars_bus_sync",
            [
                sys.executable, str(guard), "--lane", "cpu_heavy", "--min-ram-gb", "2", "--wait-s", "30",
                "--job-name", "hf-auto-pillars-sync", "--",
                sys.executable, str(repo_root / "tools" / "asi_pillars" / "asi_pillars_rsi_runner.py"),
                "--run-live",
            ],
        ),
    ]
    if dry_run:
        return {"ok": True, "dry_run": True, "steps": [name for name, _ in steps], "wrong_acc": 0}

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    results: list[dict[str, Any]] = []
    all_ok = True
    for name, cmd in steps:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        ok_s = proc.returncode == 0
        results.append({"step": name, "ok": ok_s, "rc": proc.returncode, "stderr_tail": (proc.stderr or "")[-200:]})
        if not ok_s:
            all_ok = False
            break
    return {"ok": all_ok, "dry_run": False, "steps": results, "wrong_acc": 0 if all_ok else 1}


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sample = [
            {"id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "pipeline_tag": "feature-extraction", "tags": ["decision-model"], "size_gb": 15.8, "likes": 400, "trendingScore": 80, "gated": False},
            {"id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "pipeline_tag": "text-generation", "tags": ["mixture-of-experts"], "size_gb": 58.8, "likes": 1100, "trendingScore": 700, "gated": False},
            {"id": "apple/FLiTo", "pipeline_tag": "image-to-3d", "tags": ["gaussian-splatting"], "size_gb": 31.2, "likes": 1000, "trendingScore": 360, "gated": False},
            {"id": "black-forest-labs/flux-3-image-klein-comfy", "pipeline_tag": "image-to-image", "tags": ["flux"], "size_gb": 45.0, "likes": 5000, "trendingScore": 200, "gated": True, "approved": False},
            {"id": "huge/OverVram-700B", "pipeline_tag": "text-generation", "tags": ["mixture-of-experts"], "size_gb": 400.0, "likes": 900, "trendingScore": 500, "gated": False},
        ]
        res = run_daily_scout(
            candidates=sample,
            download=False,
            nas_dir=tmp / "nas",
            ledger_path=tmp / "ledger.jsonl",
            gated_queue_path=tmp / "gated.md",
            giant_moe_queue_path=tmp / "giant_moe.jsonl",
            max_gb_per_day=0.0,
            max_vram_gb=64.0,
        )
        assert res["download_queue_count"] == 3, res
        assert res["gated_queue_count"] == 1, res
        assert res["giant_frontier_moe_queue_count"] == 1, res
        qfile = (tmp / "giant_moe.jsonl").read_text(encoding="utf-8")
        assert "huge/OverVram-700B" in qfile and "nas_late_graft_harvest" in qfile
        assert "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy" in (tmp / "gated.md").read_text(encoding="utf-8")
        out1 = record_ab_outcome("apple/FLiTo", "flux2", "3d_video_sensory", {"lat_s": 0.2}, True, "5x faster 3D", ledger_path=tmp / "ledger.jsonl", lessons_md_path=tmp / "lessons.md")
        out2 = record_ab_outcome("apple/FLiTo", "flux2", "3d_video_sensory", {"lat_s": 0.2}, True, "duplicate", ledger_path=tmp / "ledger.jsonl", lessons_md_path=tmp / "lessons.md")
        assert out1["lesson_appended"] is True and out2["lesson_appended"] is False
        ah = trigger_post_download_harvest(dry_run=True)
        assert ah["ok"] and ah["steps"] == ["frontier_deep_harvest", "momevolve_dedup_smelt", "asi_pillars_bus_sync"], ah
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Daily HF Model Scout -> NAS -> A/B -> Lessons RSI loop")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--gated-queue-path", type=Path, default=DEFAULT_GATED_QUEUE_PATH)
    ap.add_argument("--giant-moe-queue-path", type=Path, default=DEFAULT_GIANT_MOE_QUEUE_PATH)
    ap.add_argument("--max-giant-nas-gb", type=float, default=1200.0)
    ap.add_argument("--max-gb-per-day", type=float, default=0.0, help="Daily NAS download cap in GiB; <= 0 = unlimited (default)")
    ap.add_argument("--max-vram-gb", type=float, default=64.0)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--auto-harvest", action="store_true", help="Automatically run Stages 1-7 harvest -> MoMEvolve smelt -> Cross-Evolve Bus when new models download")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = _self_test()
        print(json.dumps(rep, indent=2))
        return 0

    rep = run_daily_scout(
        download=bool(args.download and not args.dry_run),
        nas_dir=args.nas_dir,
        ledger_path=args.ledger_path,
        gated_queue_path=args.gated_queue_path,
        giant_moe_queue_path=args.giant_moe_queue_path,
        max_giant_nas_gb=args.max_giant_nas_gb,
        max_gb_per_day=args.max_gb_per_day,
        max_vram_gb=args.max_vram_gb,
        limit=args.limit,
    )
    if args.auto_harvest and not args.dry_run:
        dl_ok = [d for d in (rep.get("downloaded") or []) if d.get("ok")]
        if dl_ok:
            rep["auto_harvest"] = trigger_post_download_harvest(dry_run=False)
        else:
            rep["auto_harvest"] = {"ok": True, "triggered": False, "reason": "no_new_downloads"}
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
