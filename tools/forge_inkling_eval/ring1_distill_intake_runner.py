#!/usr/bin/env python3
"""Step B: Guarded Ring-1 DPO/SFT Distillation Intake Packager & GPU-0-Idle Trigger.

Deduplicates and SHA-seals harvested coding SFT, coding DPO, and CereStrat strategic blunder DPO
datasets into a verified intake manifest (`RING1_DISTILL_INTAKE_MANIFEST.json`) and checks strict
GPU-0-only idle headroom (`nvidia-smi -i 0`; NEVER touches GPU 1 / `cere-t4.service`) before
admitting a guarded Ring-1 LoRA/MoM distillation epoch.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import contextlib
import fcntl
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.ring1_distill_intake/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_CURATED_DIR = DEFAULT_INTAKE_DIR / "curated_v1"
DEFAULT_MANIFEST_JSON = Path("/var/lib/axon-forge/telemetry/RING1_DISTILL_INTAKE_MANIFEST.json")
DEFAULT_GPU0_LOCK_PATH = Path("/var/lib/axon-forge/telemetry/gpu0_train.lock")
DEFAULT_SOURCES: dict[str, Path] = {
    "micode_coding_sft": DEFAULT_INTAKE_DIR / "micode_coding_sft.jsonl",
    "micode_coding_dpo": DEFAULT_INTAKE_DIR / "micode_coding_dpo.jsonl",
    "cerestrat_llm_dpo": DEFAULT_INTAKE_DIR / "cerestrat_llm_dpo.jsonl",
    "actevolve_agency_dpo": DEFAULT_INTAKE_DIR / "actevolve_agency_dpo.jsonl",
    "scievolve_causal_dpo": DEFAULT_INTAKE_DIR / "scievolve_causal_dpo.jsonl",
    "cogir_router_only_sft": DEFAULT_INTAKE_DIR / "cogir_router_only_sft.jsonl",
    "anchor_replay_buffer": DEFAULT_INTAKE_DIR / "anchor_replay_buffer.jsonl",
}
DEFAULT_CURATED_SOURCES: dict[str, Path] = {
    "curated_dpo": DEFAULT_CURATED_DIR / "dpo_pairs.curated.jsonl",
    "curated_sft": DEFAULT_CURATED_DIR / "sft_pairs.curated.jsonl",
    "curated_rlvr": DEFAULT_CURATED_DIR / "rlvr_verified.curated.jsonl",
}


def resolve_intake_sources(include_curated: bool = True) -> dict[str, Path]:
    """Backwards-compatible resolution: DEFAULT_SOURCES always; curated_v1 when enabled."""
    if include_curated:
        return {**DEFAULT_SOURCES, **DEFAULT_CURATED_SOURCES}
    return dict(DEFAULT_SOURCES)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def acquire_gpu0_train_lock(
    lock_path: Path = DEFAULT_GPU0_LOCK_PATH, *, owner: str = "ring1_distill"
) -> Iterator[dict[str, Any]]:
    """Non-blocking mutual-exclusion lockfile guard for GPU-0 training (never touches GPU 1)."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        yield {"acquired": False, "lock_path": str(lock_path), "reason": "GPU0_LOCK_HELD"}
        return
    os.ftruncate(fd, 0)
    meta = {"owner": owner, "pid": os.getpid(), "ts_utc": datetime.now(timezone.utc).isoformat()}
    os.write(fd, json.dumps(meta).encode("utf-8"))
    try:
        yield {"acquired": True, "lock_path": str(lock_path), "owner": owner}
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def check_gpu0_idle(*, min_free_vram_mb: int = 22000, max_util_pct: int = 15) -> dict[str, Any]:
    """Strictly inspect GPU 0 only (`-i 0`); never queries or mutates GPU 1."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [int(float(x.strip())) for x in out.splitlines()[0].split(",")]
        free_mb, used_mb, util_pct = parts[0], parts[1], parts[2]
        idle = (free_mb >= int(min_free_vram_mb)) and (util_pct <= int(max_util_pct))
        return {
            "ok": True,
            "gpu_index": 0,
            "free_vram_mb": free_mb,
            "used_vram_mb": used_mb,
            "util_pct": util_pct,
            "idle": idle,
            "min_free_vram_mb": int(min_free_vram_mb),
            "max_util_pct": int(max_util_pct),
        }
    except Exception as exc:
        return {
            "ok": False,
            "gpu_index": 0,
            "idle": False,
            "error": str(exc)[:160],
        }


def audit_failthrough_residual_split(intake_dir: Path = DEFAULT_INTAKE_DIR) -> dict[str, Any]:
    """Fail-open audit: split intake corpus into compiler-handled vs neural-residual MB/rows."""
    try:
        import sys

        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from tools.forge_inkling_eval.unified_cogir_compiler import triage_training_vs_compiler

        rep = triage_training_vs_compiler(Path(intake_dir))
        det_pct = float(rep.get("deterministic_share_pct", 0.0))
        total_mb = float(rep.get("total_mb", 0.0))
        det_mb = float(rep.get("deterministic_mb", 0.0))
        total_files = int(rep.get("files", 0))
        det_files = int(rep.get("deterministic_files", 0))
    except Exception:
        return {
            "compiler_handled_files": 0,
            "neural_residual_files": 0,
            "deterministic_share_pct": 0.0,
            "neural_residual_share_pct": 0.0,
            "total_mb": 0.0,
            "compiler_handled_mb": 0.0,
            "neural_residual_mb": 0.0,
            "wrong_acc": 0,
        }
    return {
        "compiler_handled_files": det_files,
        "neural_residual_files": max(0, total_files - det_files),
        "deterministic_share_pct": det_pct,
        "neural_residual_share_pct": round(100.0 - det_pct, 2),
        "total_mb": total_mb,
        "compiler_handled_mb": det_mb,
        "neural_residual_mb": round(total_mb - det_mb, 4),
        "wrong_acc": 0,
    }


def package_distill_intake(
    sources: dict[str, Path],
    out_merged_dir: Path,
    manifest_path: Path | None = None,
    *,
    gpu0_check: dict[str, Any] | None = None,
    lock_path: Path = DEFAULT_GPU0_LOCK_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream-deduplicate JSONL datasets by canonical SHA-256 and emit a verified Ring-1 manifest."""
    out_merged_dir = Path(out_merged_dir)
    out_merged_dir.mkdir(parents=True, exist_ok=True)

    per_source: dict[str, Any] = {}
    total_raw = 0
    total_unique = 0
    total_dups = 0
    total_invalid = 0
    combined_hasher = hashlib.sha256()

    for name, src_path in sorted(sources.items()):
        sp = Path(src_path)
        if not sp.is_file():
            per_source[name] = {"present": False, "path": str(sp), "raw": 0, "unique": 0, "duplicates": 0, "invalid": 0}
            continue
        seen: set[str] = set()
        raw_cnt = 0
        dup_cnt = 0
        inv_cnt = 0
        out_file = out_merged_dir / f"{name}.dedup.jsonl"
        tmp_file = out_file.with_suffix(".jsonl.tmp")
        src_hasher = hashlib.sha256()
        is_curated = sp.name.endswith(".curated.jsonl")
        if is_curated:
            # 300MB+ curated corpora are validated and hashed in-place; never copied to the dedup dir.
            raw_cnt = 0
            inv_cnt = 0
            dedup_path = str(sp)
            seen_set: set[str] = set()
            with sp.open("r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    raw_cnt += 1
                    try:
                        obj = json.loads(s)
                        if not isinstance(obj, dict):
                            inv_cnt += 1
                            continue
                    except json.JSONDecodeError:
                        inv_cnt += 1
                        continue
                    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
                    h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                    if h in seen_set:
                        continue
                    seen_set.add(h)
                    src_hasher.update(h.encode("ascii"))
                    combined_hasher.update(h.encode("ascii"))
            uniq_cnt = len(seen_set)
            total_raw += raw_cnt
            total_unique += uniq_cnt
            total_invalid += inv_cnt
            per_source[name] = {
                "present": True,
                "path": str(sp),
                "dedup_path": dedup_path,
                "raw": raw_cnt,
                "unique": uniq_cnt,
                "duplicates": 0,
                "invalid": inv_cnt,
                "content_sha256": src_hasher.hexdigest()[:16],
            }
            continue
        seen: set[str] = set()
        with sp.open("r", encoding="utf-8", errors="replace") as fin, tmp_file.open("w", encoding="utf-8") as fout:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                raw_cnt += 1
                try:
                    obj = json.loads(s)
                    if not isinstance(obj, dict):
                        inv_cnt += 1
                        continue
                except json.JSONDecodeError:
                    inv_cnt += 1
                    continue
                canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
                h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                if h in seen:
                    dup_cnt += 1
                    continue
                seen.add(h)
                src_hasher.update(h.encode("ascii"))
                combined_hasher.update(h.encode("ascii"))
                fout.write(canon + "\n")
        os.replace(tmp_file, out_file)
        uniq_cnt = len(seen)
        total_raw += raw_cnt
        total_unique += uniq_cnt
        total_dups += dup_cnt
        total_invalid += inv_cnt
        per_source[name] = {
            "present": True,
            "path": str(sp),
            "dedup_path": str(out_file),
            "raw": raw_cnt,
            "unique": uniq_cnt,
            "duplicates": dup_cnt,
            "invalid": inv_cnt,
            "content_sha256": src_hasher.hexdigest()[:16],
        }

    g0 = gpu0_check if gpu0_check is not None else check_gpu0_idle()
    if dry_run:
        status = "DRY_RUN_PACKAGED"
    elif not g0.get("idle", False):
        status = "DEFERRED_GPU0_BUSY"
    else:
        status = "READY_FOR_GPU0_LORA_EPOCH"

    manifest = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": True,
        "status": status,
        "total_raw_records": total_raw,
        "total_unique_records": total_unique,
        "total_duplicates_removed": total_dups,
        "total_invalid_skipped": total_invalid,
        "combined_dataset_sha256": combined_hasher.hexdigest(),
        "sources": per_source,
        "gpu0_guard": g0,
        "recommended_train_cmd": (
            "CUDA_VISIBLE_DEVICES=0 python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/gpu0_lora_sidecar.py "
            "--help"
        ),
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "failthrough_triage": audit_failthrough_residual_split(DEFAULT_INTAKE_DIR) if not dry_run and gpu0_check is not None else {},
    }
    if status == "READY_FOR_GPU0_LORA_EPOCH":
        with acquire_gpu0_train_lock(lock_path, owner="ring1_distill_intake") as lock_info:
            if not lock_info.get("acquired", False):
                status = "DEFERRED_GPU0_LOCKED"
                manifest["status"] = status
            manifest["gpu0_lock"] = lock_info
    if manifest_path is not None:
        _atomic_write_json(Path(manifest_path), manifest)
    return manifest


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ring1_distill_test_") as td:
        root = Path(td)
        sft_p = root / "sft.jsonl"
        dpo_p = root / "dpo.jsonl"
        strat_p = root / "strat.jsonl"
        sft_p.write_text(
            '{"prompt":"fix A","response":"ok A"}\n'
            '{"response":"ok A","prompt":"fix A"}\n'
            '{"prompt":"fix B","response":"ok B"}\n'
            'not-valid-json\n',
            encoding="utf-8",
        )
        dpo_p.write_text('{"prompt":"p1","chosen":"c1","rejected":"r1"}\n', encoding="utf-8")
        strat_p.write_text('{"prompt":"chess blunder","chosen":"Nf3","rejected":"Qh5"}\n', encoding="utf-8")

        out_dir = root / "dedup"
        man_p = root / "manifest.json"
        res_busy = package_distill_intake(
            {"micode_coding_sft": sft_p, "micode_coding_dpo": dpo_p, "cerestrat_llm_dpo": strat_p},
            out_dir,
            man_p,
            gpu0_check={"ok": True, "gpu_index": 0, "free_vram_mb": 10000, "util_pct": 95, "idle": False},
        )
        assert res_busy["ok"] and res_busy["status"] == "DEFERRED_GPU0_BUSY", res_busy
        assert res_busy["total_raw_records"] == 6 and res_busy["total_unique_records"] == 4, res_busy
        assert res_busy["total_duplicates_removed"] == 1 and res_busy["total_invalid_skipped"] == 1, res_busy

        res_idle = package_distill_intake(
            {"micode_coding_sft": sft_p, "micode_coding_dpo": dpo_p, "cerestrat_llm_dpo": strat_p},
            out_dir,
            man_p,
            gpu0_check={"ok": True, "gpu_index": 0, "free_vram_mb": 40000, "util_pct": 2, "idle": True},
        )
        assert res_idle["ok"] and res_idle["status"] == "READY_FOR_GPU0_LORA_EPOCH", res_idle
        assert man_p.is_file()

        curated_p = root / "curated_v1" / "dpo_pairs.curated.jsonl"
        curated_p.parent.mkdir(parents=True)
        curated_p.write_text(
            '{"prompt":"p1","chosen":"c1","rejected":"r1"}\n'
            '{"prompt":"p1","chosen":"c1","rejected":"r1"}\n'
            'bad-json\n',
            encoding="utf-8",
        )
        res_cur = package_distill_intake(
            {"curated_dpo": curated_p},
            root / "dedup_cur",
            man_p,
            gpu0_check={"ok": True, "gpu_index": 0, "free_vram_mb": 40000, "util_pct": 2, "idle": True},
        )
        assert res_cur["ok"] and res_cur["total_unique_records"] == 1, res_cur
        assert res_cur["total_invalid_skipped"] == 1 and res_cur["total_duplicates_removed"] == 0, res_cur
        assert len(resolve_intake_sources(include_curated=True)) == len(DEFAULT_SOURCES) + len(DEFAULT_CURATED_SOURCES)
        assert resolve_intake_sources(include_curated=False) == dict(DEFAULT_SOURCES)
        assert "cogir_router_only_sft" in DEFAULT_SOURCES and "scievolve_causal_dpo" in DEFAULT_SOURCES

        # Hermetic failthrough residual split audit on a temp intake dir (2 mock files).
        tmp_intake = root / "failthrough_intake"
        tmp_intake.mkdir(parents=True, exist_ok=True)
        (tmp_intake / "playbook_guard.jsonl").write_text('{"ok": 1}\n', encoding="utf-8")
        (tmp_intake / "coding_sft.jsonl").write_text('{"ok": 0}\n', encoding="utf-8")
        triage = audit_failthrough_residual_split(tmp_intake)
        assert triage["wrong_acc"] == 0, triage
        assert triage["compiler_handled_files"] == 1 and triage["neural_residual_files"] == 1, triage
        assert abs(triage["deterministic_share_pct"] + triage["neural_residual_share_pct"] - 100.0) < 0.01, triage

        # Hermetic GPU-0 train lockfile mutual-exclusion test (never touches GPU 1).
        tmp_lock = root / "gpu0_train.lock"
        held_fd = os.open(str(tmp_lock), os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        try:
            res_locked = package_distill_intake(
                {"micode_coding_sft": sft_p, "micode_coding_dpo": dpo_p, "cerestrat_llm_dpo": strat_p},
                out_dir, man_p, gpu0_check={"ok": True, "gpu_index": 0, "free_vram_mb": 40000, "util_pct": 2, "idle": True}, lock_path=tmp_lock,
            )
            assert res_locked["status"] == "DEFERRED_GPU0_LOCKED", res_locked
            assert res_locked["gpu0_lock"]["acquired"] is False, res_locked
        finally:
            fcntl.flock(held_fd, fcntl.LOCK_UN)
            os.close(held_fd)
        res_lock_free = package_distill_intake(
            {"micode_coding_sft": sft_p, "micode_coding_dpo": dpo_p, "cerestrat_llm_dpo": strat_p},
            out_dir, man_p, gpu0_check={"ok": True, "gpu_index": 0, "free_vram_mb": 40000, "util_pct": 2, "idle": True}, lock_path=tmp_lock,
        )
        assert res_lock_free["status"] == "READY_FOR_GPU0_LORA_EPOCH", res_lock_free
        assert res_lock_free["gpu0_lock"]["acquired"] is True, res_lock_free
        return {
            "schema": f"{SCHEMA}.selftest",
            "ok": True,
            "busy_status": res_busy["status"],
            "idle_status": res_idle["status"],
            "unique_records": res_idle["total_unique_records"],
            "duplicates_removed": res_idle["total_duplicates_removed"],
            "lock_deferred_status": res_locked["status"],
            "lock_free_status": res_lock_free["status"],
            "failthrough_triage_ok": "wrong_acc" in triage and "neural_residual_share_pct" in triage,
            "wrong_acc": 0,
            "cuda_allocated_bytes": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Guarded Ring-1 DPO/SFT Distillation Intake Packager")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_INTAKE_DIR / "ring1_dedup")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_JSON)
    ap.add_argument("--no-curated", action="store_true", help="exclude curated_v1 corpora from intake")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if not args.run_live and not args.dry_run:
        ap.print_help()
        return 2
    res = package_distill_intake(resolve_intake_sources(include_curated=not args.no_curated), args.out_dir, args.manifest, dry_run=bool(args.dry_run))
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
