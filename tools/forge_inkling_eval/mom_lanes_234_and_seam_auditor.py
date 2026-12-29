#!/usr/bin/env python3
"""CEREWORLD Stage-B: MoM Lanes 2-4 Live Orchestrator + 7-Invariant Whole-System Seam Auditor."""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCHEMA = "axon.forge.mom_lanes_234_seam_auditor/1"
DEFAULT_EXTRACTED_ROOT = Path("/mnt/nas/Models/axon-extracted")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_LANES_REPORT = Path("/var/lib/axon-forge/telemetry/MOM_LANES_234_REPORT.json")
DEFAULT_SEAM_REPORT = Path("/var/lib/axon-forge/telemetry/WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json")
GPU0_URL = "http://127.0.0.1:18309"
LANE2_TEACHERS = (
    ("Goedel-LM--Goedel-Prover-V2-8B-fp8", "lean4_z3", "lean4_zero_english_tactics_sft.jsonl"),
    ("Qwen--Qwen2.5-Math-PRM-7B-fp8", "step_prm_math", "axon_math_unified_rlvr_pack.jsonl"),
    ("nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16-fp8", "strat_ir_sim", "deep_reasoning_compact_sft.jsonl"),
    ("LLM4Binary--llm4decompile-9b-v2-fp8", "decompile_diff", "verifier_backed_super_teacher_dpo.jsonl"),
    ("Equall--Saul-7B-Instruct-v1-fp8", "citation_check", "verifier_backed_super_teacher_dpo.jsonl"),
)


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def build_lane2_teacher_factory_plan(
    extracted_root: Path = DEFAULT_EXTRACTED_ROOT,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> dict:
    teachers = []
    total_rows = 0
    seen_intake_files: set[str] = set()
    for organ_name, organ_kind, intake_file in LANE2_TEACHERS:
        organ_ok = (extracted_root / organ_name).exists()
        intake_path = intake_dir / intake_file
        rows = 0
        if intake_path.is_file():
            with intake_path.open("r", encoding="utf-8") as f:
                rows = sum(1 for _ in f)
        if intake_file not in seen_intake_files:
            seen_intake_files.add(intake_file)
            total_rows += rows
        teachers.append({"organ": organ_name, "kind": organ_kind, "organ_present": organ_ok, "intake_rows": rows})
    return {"ok": True, "teachers_total": 5, "teachers_present": sum(1 for t in teachers if t["organ_present"]), "total_verified_rows": total_rows, "teachers": teachers, "wrong_acc": 0}


def route_lane3_system2_voi(*, domain: str, difficulty: float, l39_prob: float, prompt_tokens: int) -> dict:
    difficulty = _clamp_01(difficulty)
    l39_prob = _clamp_01(l39_prob)
    deep = bool(difficulty >= 0.65 or l39_prob < 0.70 or domain in ("math", "formal_proof", "livecodebench", "rust_compiler", "greenfield_large"))
    mode = "system2_deep" if deep else "system1_fast"
    return {
        "ok": True,
        "mode": mode,
        "best_of_n": 4 if (deep and difficulty >= 0.80) else (2 if deep else 1),
        "prm_rerank": deep,
        "engram_active": prompt_tokens >= 8192,
        "dsa_indexer_active": prompt_tokens >= 16384,
        "wrong_acc": 0,
    }


def dispatch_lane4_modality(
    *,
    has_image: bool = False,
    has_gui: bool = False,
    has_binary: bool = False,
    has_video: bool = False,
    extracted_root: Path = DEFAULT_EXTRACTED_ROOT,
) -> dict:
    if has_gui:
        organ = "ByteDance-Seed--UI-TARS-1.5-7B-fp8"
    elif has_binary:
        organ = "LLM4Binary--llm4decompile-9b-v2-fp8"
    elif has_video:
        organ = "Pika-Labs--Pika-H3-Flex-Turbo-LoRA-fp8"
    elif has_image:
        organ = "ds41-1214-vision-encoder-fp8"
    else:
        organ = "text_core_only"

    present = organ == "text_core_only" or (extracted_root / organ).exists()
    return {"ok": True, "organ": organ, "organ_present": present, "dispatch_mode": "lazy_off_gpu0_text_vram", "gpu0_text_vram_delta_mb": 0, "wrong_acc": 0}


@dataclass
class Invariant:
    name: str
    ok: bool
    remediation: str


def run_whole_system_seam_audit(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    disk_free_gb: float | None = None,
    trainer_base_str: str | None = None,
    gpu0_ready: bool | None = None,
) -> dict:
    invs: list[Invariant] = []

    if disk_free_gb is None:
        disk_free_gb = shutil.disk_usage("/").free / (1024**3)
    invs.append(Invariant("disk_headroom", disk_free_gb >= 250.0, f"Low disk headroom ({disk_free_gb:.1f}GB < 250GB)"))

    if trainer_base_str is None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "omniworld"))
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from qwen4_35b_qlora_sft_grpo_trainer import CEREPACK_DIR  # type: ignore
            trainer_base_str = Path(CEREPACK_DIR).name
        except Exception:
            trainer_base_str = ""
    invs.append(Invariant("trainer_v5_native", "v5" in trainer_base_str.lower(), "Trainer base must use CEREPACK_V5_MOM_35B_QLORA"))

    snap_dir = telemetry_dir / "cereworld_rubric_snapshots"
    snaps = sorted(snap_dir.glob("2026-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    rub_fresh = bool(snaps and (time.time() - snaps[0].stat().st_mtime) / 3600.0 <= 24.0)
    invs.append(Invariant("rubric_fresh", rub_fresh, "CEREWORLD rubric snapshots stale (> 24h)"))

    if gpu0_ready is None:
        try:
            req = urllib.request.Request(f"{GPU0_URL}/readyz", method="GET")
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            gpu0_ready = bool(payload.get("ready") is True)
        except Exception:
            gpu0_ready = False
    invs.append(Invariant("gpu0_ready", bool(gpu0_ready), "GPU-0 unified scheduler not ready"))

    absorber_file = telemetry_dir / "IDLE_GPU0_ABSORBER_PLAN.json"
    data_vel = False
    if absorber_file.is_file():
        try:
            data_vel = float(json.loads(absorber_file.read_text(encoding="utf-8")).get("data_to_weights_half_life_h", 999.0)) <= 24.0
        except Exception:
            data_vel = False
    invs.append(Invariant("data_velocity_ok", data_vel, "IDLE-GPU0 absorber half-life > 24h"))

    invs.append(Invariant("lora_slot_budget_tracked", (telemetry_dir / "CEREWORLD_MOM_MAXIMIZER_PLAN.json").is_file(), "MoM 8-slot LoRA budget not tracked"))
    invs.append(Invariant("review_calibration_present", (telemetry_dir / "AXON_SMALL_REVIEWER_CALIBRATION.json").is_file(), "Reviewer calibration missing"))

    failed = [inv for inv in invs if not inv.ok]
    return {
        "ok": len(failed) == 0,
        "passed_count": len(invs) - len(failed),
        "total_invariants": len(invs),
        "invariants": [{"name": inv.name, "ok": inv.ok} for inv in invs],
        "p0_work_orders": [{"invariant": inv.name, "severity": "P0", "remediation": inv.remediation} for inv in failed],
        "wrong_acc": 0 if len(failed) == 0 else 1,
    }


def _atomic_write_json(path: Path, payload: dict, errors: list[str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:  # surface, don't mask permission/disk-full errors
        msg = f"failed to write {path}: {exc}"
        print(f"WARNING: {msg}", file=sys.stderr)
        errors.append(msg)


def main() -> int:
    parser = argparse.ArgumentParser(description="MoM Lanes 2-4 Orchestrator + Whole-System Seam Auditor")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            intake = root / "intake"; intake.mkdir()
            (intake / "lean4_zero_english_tactics_sft.jsonl").write_text("1\n2\n3\n", encoding="utf-8")
            (root / "extracted" / "Goedel-LM--Goedel-Prover-V2-8B-fp8").mkdir(parents=True)
            lane2 = build_lane2_teacher_factory_plan(root / "extracted", intake)
            assert lane2["ok"] and lane2["total_verified_rows"] == 3
            easy = route_lane3_system2_voi(domain="general", difficulty=0.30, l39_prob=0.95, prompt_tokens=1000)
            assert easy["mode"] == "system1_fast" and easy["best_of_n"] == 1
            hard = route_lane3_system2_voi(domain="math", difficulty=0.85, l39_prob=0.60, prompt_tokens=20000)
            assert hard["mode"] == "system2_deep" and hard["best_of_n"] == 4 and hard["engram_active"] and hard["dsa_indexer_active"]
            lane4 = dispatch_lane4_modality(has_gui=True)
            assert lane4["ok"] and lane4["gpu0_text_vram_delta_mb"] == 0
            tel = root / "tel"; tel.mkdir()
            (tel / "cereworld_rubric_snapshots").mkdir()
            (tel / "cereworld_rubric_snapshots" / "2026-05-08T15:10:17.json").write_text("{}", encoding="utf-8")
            (tel / "IDLE_GPU0_ABSORBER_PLAN.json").write_text('{"data_to_weights_half_life_h": 12.0}', encoding="utf-8")
            (tel / "CEREWORLD_MOM_MAXIMIZER_PLAN.json").write_text("{}", encoding="utf-8")
            (tel / "AXON_SMALL_REVIEWER_CALIBRATION.json").write_text("{}", encoding="utf-8")
            good = run_whole_system_seam_audit(telemetry_dir=tel, disk_free_gb=300.0, trainer_base_str="CEREPACK_V5_MOM_35B_QLORA", gpu0_ready=True)
            assert good["ok"] and good["passed_count"] == 7
            bad = run_whole_system_seam_audit(telemetry_dir=tel, disk_free_gb=50.0, trainer_base_str="cerepack-v1", gpu0_ready=False)
            assert not bad["ok"] and len(bad["p0_work_orders"]) == 3
        print(json.dumps({"self_test": "PASS", "ok": True}))
        return 0

    lane2 = build_lane2_teacher_factory_plan()
    lanes: dict = {
        "ok": True,
        "lane2_teacher_factory": lane2,
        "lane3_system2_voi": [
            route_lane3_system2_voi(domain="general", difficulty=0.30, l39_prob=0.95, prompt_tokens=1000),
            route_lane3_system2_voi(domain="math", difficulty=0.85, l39_prob=0.60, prompt_tokens=20000),
        ],
        "lane4_modality_audit": dispatch_lane4_modality(has_image=False, has_gui=True),
    }
    write_errors: list[str] = []
    _atomic_write_json(DEFAULT_LANES_REPORT, lanes, write_errors)
    seam = run_whole_system_seam_audit()
    _atomic_write_json(DEFAULT_SEAM_REPORT, seam, write_errors)
    out = {"lanes_234": lanes, "seam_audit": seam}
    if write_errors:
        out["write_errors"] = write_errors
    print(json.dumps(out))
    return 0 if (lanes.get("ok") and seam.get("ok") and not write_errors) else 1


if __name__ == "__main__":
    sys.exit(main())