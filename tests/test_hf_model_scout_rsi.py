"""Hermetic unit tests for tools/forge_inkling_eval/hf_model_scout_rsi.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "forge_inkling_eval"))
import hf_model_scout_rsi as scout


def test_classify_all_five_slots() -> None:
    cases = [
        ({"id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "pipeline_tag": "text-generation", "tags": ["mixture-of-experts"], "size_gb": 58.8, "likes": 1000, "trendingScore": 700}, "coding_moe", "teacher_distill"),
        ({"id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "pipeline_tag": "feature-extraction", "tags": ["decision-model"], "size_gb": 15.8, "likes": 400, "trendingScore": 30}, "reviewer_judge", "dropin_ab"),
        ({"id": "Qwen/Qwen3-Reranker-4B", "pipeline_tag": "feature-extraction", "tags": ["rerank"], "size_gb": 7.5, "likes": 900, "trendingScore": 50}, "reranker_embed", "dropin_ab"),
        ({"id": "apple/FLiTo", "pipeline_tag": "image-to-3d", "tags": ["gaussian-splatting"], "size_gb": 31.2, "likes": 1000, "trendingScore": 360}, "3d_video_sensory", "dropin_ab"),
        ({"id": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "pipeline_tag": "text-generation", "tags": ["looped"], "size_gb": 7.7, "likes": 300, "trendingScore": 250}, "looped_arch", "archevolve_seed"),
    ]
    for meta, exp_slot, exp_path in cases:
        out = scout.classify_hf_candidate(meta)
        assert out["slot"] == exp_slot, (meta["id"], out)
        assert out["upgrade_path"] == exp_path, (meta["id"], out)
        assert out["vram_ok"] is True


def test_select_daily_downloads_enforces_dedup_vram_budget_and_gates() -> None:
    candidates = [
        {"id": "already/Seen-MoE-30B-A3B", "pipeline_tag": "text-generation", "tags": ["moe"], "size_gb": 20.0, "likes": 500, "trendingScore": 900, "gated": False},
        {"id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "pipeline_tag": "feature-extraction", "tags": ["decision-model"], "size_gb": 15.8, "likes": 400, "trendingScore": 200, "gated": False},
        {"id": "apple/FLiTo", "pipeline_tag": "image-to-3d", "tags": ["gaussian-splatting"], "size_gb": 31.2, "likes": 1000, "trendingScore": 360, "gated": False},
        {"id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "pipeline_tag": "text-generation", "tags": ["mixture-of-experts"], "size_gb": 58.8, "likes": 1100, "trendingScore": 700, "gated": False},
        {"id": "black-forest-labs/flux-3-image-klein-comfy", "pipeline_tag": "image-to-image", "tags": ["flux"], "size_gb": 40.0, "likes": 5000, "trendingScore": 300, "gated": True, "approved": False},
        {"id": "zai-org/GLM-5.4-750B", "pipeline_tag": "text-generation", "tags": ["mixture-of-experts"], "size_gb": 400.0, "likes": 900, "trendingScore": 750, "gated": False},
    ]
    plan = scout.select_daily_downloads(
        candidates,
        seen_ids={"already/Seen-MoE-30B-A3B"},
        max_gb_per_day=95.0,
        max_vram_gb=64.0,
    )
    dl_ids = [x["repo_id"] for x in plan["download_queue"]]
    gated_ids = [x["repo_id"] for x in plan["gated_queue"]]
    skip_map = {x["repo_id"]: x["skip_reason"] for x in plan["skipped"]}

    # Cascade-3 (58.8) + FLiTo (31.2) = 90.0 <= 95.0; Decision-8B (15.8) pushes to 105.8 -> skipped by daily budget
    assert dl_ids == ["nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "apple/FLiTo"], dl_ids
    assert gated_ids == ["black-forest-labs/flux-3-image-klein-comfy"]
    assert skip_map["already/Seen-MoE-30B-A3B"] == "already_seen"
    assert skip_map["zai-org/GLM-5.4-750B"].startswith("exceeds_vram_cap_")
    assert skip_map["nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"].startswith("exceeds_daily_budget_")
    assert plan["planned_gb"] <= 95.0


def test_write_gated_approval_queue_and_record_ab_outcome(tmp_path: Path) -> None:
    qpath = tmp_path / "gated.md"
    scout.write_gated_approval_queue(
        [{"repo_id": "Lightricks/LTX-2.5", "size_gb": 187.1, "slot": "3d_video_sensory", "upgrade_path": "dropin_ab"}],
        qpath,
    )
    text = qpath.read_text(encoding="utf-8")
    assert "https://huggingface.co/Lightricks/LTX-2.5" in text
    assert "187.1 GiB" in text

    ledger = tmp_path / "ledger.jsonl"
    lessons = tmp_path / "lessons.md"
    r1 = scout.record_ab_outcome(
        "Qwen/Qwen3-Reranker-4B",
        "bge-reranker-base",
        "reranker_embed",
        {"simpleqa_acc": 0.36, "ece": 0.11},
        True,
        "+4pp SimpleQA-50 accuracy with lower ECE",
        ledger_path=ledger,
        lessons_md_path=lessons,
    )
    r2 = scout.record_ab_outcome(
        "Qwen/Qwen3-Reranker-4B",
        "bge-reranker-base",
        "reranker_embed",
        {"simpleqa_acc": 0.36, "ece": 0.11},
        True,
        "repeat run",
        ledger_path=ledger,
        lessons_md_path=lessons,
    )
    assert r1["wrong_acc"] == 0 and r1["lesson_appended"] is True
    assert r2["lesson_appended"] is False
    rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    assert lessons.read_text(encoding="utf-8").count("[hf-scout:Qwen/Qwen3-Reranker-4B]") == 1
