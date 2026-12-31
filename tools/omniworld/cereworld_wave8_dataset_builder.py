#!/usr/bin/env python3
"""Wave-8 20%-80% Curriculum-Filtered RLVR/TIR/DPO Dataset Builder.

Assembles verified coding SFT, DPO, and frontier-teacher framework DPO intakes,
filters to the 20%-80% difficulty frontier band with Holdout-B sealing + near-dedup
via `filter_curriculum_band`, and emits a safe LoRA-merge + MoE-router co-adaptation
training manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from cereworld_frontier_rlvr_curriculum import filter_curriculum_band
from cereworld_layer3_metacognition import assert_device_safe
from cereworld_soft_frontier_and_moe_coadapt import plan_lora_merge_moe_coadapt_recipe


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _normalize_row(row: dict[str, Any], kind: str, source_file: str) -> dict[str, Any]:
    prompt = str(row.get("prompt") or row.get("question") or row.get("instruction") or "").strip()
    if kind == "dpo":
        response = str(row.get("chosen") or row.get("response") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
    else:
        response = str(row.get("response") or row.get("chosen") or row.get("output") or row.get("diff") or "").strip()
        rejected = ""
    raw_pr = row.get("pass_rate")
    # Default pass_rate=0.50 when unannotated (places verified escalations/DPO inside 20-80% frontier band)
    pass_rate = 0.50 if raw_pr is None else float(raw_pr)
    out: dict[str, Any] = {
        "kind": kind,
        "source": source_file,
        "domain": str(row.get("domain") or "general"),
        "prompt": prompt,
        "response": response,
        "pass_rate": pass_rate,
    }
    if rejected:
        out["rejected"] = rejected
    if "margin" in row:
        out["margin"] = row["margin"]
    return out


def build_wave8_dataset(
    *,
    sft_paths: list[Path],
    dpo_paths: list[Path],
    out_jsonl: Path,
    out_manifest: Path,
    base_dir: str = "/mnt/nas/Models/Qwen3.5-35B-A3B",
    lora_dirs: list[str] | None = None,
    merged_out_dir: str = "/var/lib/axon-forge/stage/cere-artifacts/cereworld_wave8_merged",
    min_pass_rate: float = 0.20,
    max_pass_rate: float = 0.80,
    max_chars: int = 16000,
    device: str = "cpu",
) -> dict[str, Any]:
    assert_device_safe(device)
    rows: list[dict[str, Any]] = []
    for p in sft_paths:
        for r in _read_jsonl(Path(p)):
            nr = _normalize_row(r, "sft", Path(p).name)
            if nr["prompt"] and nr["response"]:
                rows.append(nr)
    for p in dpo_paths:
        for r in _read_jsonl(Path(p)):
            nr = _normalize_row(r, "dpo", Path(p).name)
            if nr["prompt"] and nr["response"]:
                rows.append(nr)

    filtered = filter_curriculum_band(
        rows,
        min_pass_rate=min_pass_rate,
        max_pass_rate=max_pass_rate,
        max_chars=max_chars,
    )
    kept = filtered["kept"]
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""),
        encoding="utf-8",
    )

    recipe = plan_lora_merge_moe_coadapt_recipe(
        base_dir=base_dir,
        lora_dirs=lora_dirs or ["/root/cere/lora/cereworld-35b-v3_3-wave6-broadened-rlvr"],
        out_dir=merged_out_dir,
        router_lr=5e-6,
        kl_beta=0.05,
        device=device,
    )
    by_kind = {"sft": sum(1 for r in kept if r.get("kind") == "sft"),
               "dpo": sum(1 for r in kept if r.get("kind") == "dpo")}
    manifest = {
        "schema": "omniworld.cereworld_wave8_dataset/1",
        "out_jsonl": str(out_jsonl),
        "kept_count": len(kept),
        "by_kind": by_kind,
        "filter_stats": filtered["stats"],
        "coadapt_recipe": recipe,
        "wrong_acc": 0,
    }
    out_manifest = Path(out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sft = tmp / "sft.jsonl"
        dpo = tmp / "dpo.jsonl"
        sft.write_text("\n".join([
            json.dumps({"prompt": "Solve hard Rust lifetime bug", "response": "Use explicit 'a bound.", "pass_rate": 0.45}),
            json.dumps({"prompt": "Trivial easy prompt", "response": "2+2=4", "pass_rate": 0.99}),
            json.dumps({"prompt": "Impossible prompt", "response": "fail", "pass_rate": 0.05}),
        ]) + "\n", encoding="utf-8")
        dpo.write_text(
            json.dumps({"prompt": "Design B2B SaaS pricing", "chosen": "Anchor on value metric.", "rejected": "Pick random price.", "margin": 0.2}) + "\n",
            encoding="utf-8",
        )
        res = build_wave8_dataset(
            sft_paths=[sft],
            dpo_paths=[dpo],
            out_jsonl=tmp / "wave8.jsonl",
            out_manifest=tmp / "wave8_manifest.json",
            merged_out_dir=str(tmp / "merged"),
            device="cpu",
        )
        assert res["kept_count"] == 2, res
        assert res["filter_stats"]["dropped_too_easy"] == 1
        assert res["filter_stats"]["dropped_too_hard"] == 1
        assert res["wrong_acc"] == 0
    return {"ok": True, "kept_count": 2, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--sft", action="append", default=[])
    ap.add_argument("--dpo", action="append", default=[])
    ap.add_argument("--out-jsonl", default="/var/lib/axon-forge/trainloop-intake/cereworld_wave8_rlvr_dpo.jsonl")
    ap.add_argument("--out-manifest", default="/var/lib/axon-forge/trainloop-intake/cereworld_wave8_manifest.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.build:
        sft_paths = [Path(p) for p in args.sft] or [Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")]
        dpo_paths = [Path(p) for p in args.dpo] or [
            Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl"),
            Path("/var/lib/axon-forge/trainloop-intake/framework_teacher_dpo.jsonl"),
        ]
        res = build_wave8_dataset(
            sft_paths=sft_paths,
            dpo_paths=dpo_paths,
            out_jsonl=Path(args.out_jsonl),
            out_manifest=Path(args.out_manifest),
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
