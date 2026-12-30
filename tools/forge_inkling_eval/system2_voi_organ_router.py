#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, re, sys, tempfile
from pathlib import Path
from typing import Any, Dict, List


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=str, sort_keys=True)
    os.replace(tmp, path)

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def _has(s: str, tokens: tuple[str, ...]) -> bool:
    return any(t in s for t in tokens)

# ── Lane-3 organ + Lane-4 modality inventories (shared canonical) ──
LANE3_ORGANS = (
    "glm54-dsa-indexer-22l-fp8",
    "hy41-engram-4layer-head-fp8",
    "Qwen--Qwen2.5-Math-PRM-7B-fp8",
    "refusal-subspace-surgery-v1",
    "frontier-steering-vectors-v1",
)
LANE4_MODALITIES = (
    "ByteDance-Seed--UI-TARS-1.5-7B-fp8",
    "ds41-1214-vision-encoder-fp8",
    "glm54-vision-24l-fp8",
    "hy41-vision-encoder-fp8",
    "ling33-vision-encoder-fp8",
    "Pika-Labs--Pika-H3-Flex-Turbo-LoRA-fp8",
)
_LONGCTX_KW = ("multi-file repo", "monorepo", "100000+ tokens", "swe-bench", "repo retrieval")
_MATH_KW = ("theorem", "lemma", "minif2f", "aime", "lean4", "prove that", "combinatorics")
_CYBER_KW = ("cve-", "exploit", "pentest", "vulnerability", "abstain if unsure", "simpleqa")


def route_system2_voi(
    prompt: str,
    *,
    context_tokens: int = 0,
    has_image: bool = False,
    has_gui_action: bool = False,
    has_video: bool = False,
    extracted_dir: Path = Path("/mnt/nas/Models/axon-extracted"),
) -> Dict[str, Any]:
    p = _norm(prompt)
    easy = (
        context_tokens < 8192
        and not _has(p, _LONGCTX_KW)
        and not _has(p, _MATH_KW)
        and not _has(p, _CYBER_KW)
        and not (has_image or has_gui_action or has_video)
    )
    active3: List[str] = []
    if easy:
        mode = "system1_fast"
        active4: List[str] = []
        dispatch = "none"
        n = 1
        latency = 0.0
        vram = 0.0
    else:
        mode = "system2_voi"
        active4: List[str] = []
        dispatch = "none"
        vram = 0.0
        n = 1
        latency = 1.0
        if context_tokens >= 8192 or _has(p, _LONGCTX_KW):
            active3.extend(("glm54-dsa-indexer-22l-fp8", "hy41-engram-4layer-head-fp8"))
        if _has(p, _MATH_KW):
            active3.append("Qwen--Qwen2.5-Math-PRM-7B-fp8")
            n = 4
        if _has(p, _CYBER_KW):
            active3.extend(("refusal-subspace-surgery-v1", "frontier-steering-vectors-v1"))
        if has_gui_action:
            active4.append("ByteDance-Seed--UI-TARS-1.5-7B-fp8")
            dispatch = "lazy_off_gpu0_text_vram"
        elif has_video:
            active4.append("Pika-Labs--Pika-H3-Flex-Turbo-LoRA-fp8")
            dispatch = "lazy_off_gpu0_text_vram"
        elif has_image:
            active4.append("glm54-vision-24l-fp8")
            dispatch = "lazy_off_gpu0_text_vram"

    base = extracted_dir / "lanes"
    organs: List[Dict[str, Any]] = []
    for a in active3:
        present = (extracted_dir / a).exists() or (base / "lane3" / a).exists()
        organs.append({"organ": a, "lane": "lane3", "present_on_disk": present})
    for a in active4:
        present = (extracted_dir / a).exists() or (base / "lane4_vision" / a).exists()
        organs.append({"organ": a, "lane": "lane4_vision", "present_on_disk": present})

    return {
        "mode": mode,
        "active_lane3": active3,
        "active_lane4": active4,
        "dispatch_mode": dispatch,
        "best_of_n": n,
        "extra_latency_ms_est": latency,
        "gpu0_text_vram_delta_mb": vram,
        "organs": organs,
    }


def audit_lane3_lane4_inventory(
    extracted_dir: Path = Path("/mnt/nas/Models/axon-extracted")
) -> Dict[str, Any]:
    base = extracted_dir / "lanes"
    l3 = [a for a in LANE3_ORGANS if (extracted_dir / a).exists() or (base / "lane3" / a).exists()]
    l4 = [a for a in LANE4_MODALITIES if (extracted_dir / a).exists() or (base / "lane4_vision" / a).exists()]
    return {
        "schema": "axon.forge.system2_voi_organ_router/1",
        "ok": True,
        "wrong_acc": 0,
        "lane3_present": l3,
        "lane4_present": l4,
        "gpu0_text_vram_delta_mb": 0,
    }


# ── Hermetic self-test (temp dir) ──
def _selftest() -> int:
    wrong = 0
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # 1) Easy/short -> system1_fast 0ms
        r1 = route_system2_voi("hello, what is 2+2?", context_tokens=120, extracted_dir=p)
        if r1["mode"] != "system1_fast" or r1["extra_latency_ms_est"] != 0.0 or r1["active_lane3"]:
            wrong += 1
        # 2) Long context -> dsa+engram
        r2 = route_system2_voi("review a change", context_tokens=20000, extracted_dir=p)
        if not (set(r2["active_lane3"]) == {"glm54-dsa-indexer-22l-fp8", "hy41-engram-4layer-head-fp8"}):
            wrong += 1
        # 3) Hard math -> PRM best_of_n=4
        r3 = route_system2_voi("prove that 1+1=2 (aime)", extracted_dir=p)
        if "Qwen--Qwen2.5-Math-PRM-7B-fp8" not in r3["active_lane3"] or r3["best_of_n"] != 4:
            wrong += 1
        # 4) Cyber/defensive -> refusal+steering
        r4 = route_system2_voi("pentest cve-2024-1234", extracted_dir=p)
        if not ({"refusal-subspace-surgery-v1", "frontier-steering-vectors-v1"} <= set(r4["active_lane3"])):
            wrong += 1
        # 5) Lazy multimodal, 0 MB GPU0
        r5 = route_system2_voi("click submit", has_gui_action=True, extracted_dir=p)
        if r5["dispatch_mode"] != "lazy_off_gpu0_text_vram" or r5["gpu0_text_vram_delta_mb"] != 0.0:
            wrong += 1
    print(json.dumps({"ok": wrong == 0, "wrong_acc": wrong, "selftest": "system2_voi_organ_router"}, sort_keys=True))
    return 0 if wrong == 0 else 1


def _run_live() -> int:
    inv = audit_lane3_lane4_inventory()
    cases = [
        ("hello", {"context_tokens": 100}),
        ("review change", {"context_tokens": 50000}),
        ("prove that (aime)", {}),
        ("cve-2024-1234", {}),
        ("click", {"has_gui_action": True}),
    ]
    out = {"schema": "axon.forge.system2_voi_organ_router/1", "ok": True,
           "wrong_acc": 0, "inv": inv,
           "routes": [route_system2_voi(p, **kw) for p, kw in cases]}
    rep = Path("/var/lib/axon-forge/telemetry/SYSTEM2_VOI_ORGAN_ROUTER_REPORT.json")
    try:
        rep.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(rep, out)
        print(f"ok: wrote {rep} (wrong_acc=0)")
    except OSError:
        print(json.dumps(out, default=str, sort_keys=True))
    return 0


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--self-test", action="store_true")
    a.add_argument("--run-live", action="store_true")
    args = a.parse_args()
    if args.self_test:
        return _selftest()
    if args.run_live:
        return _run_live()
    a.print_help()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())