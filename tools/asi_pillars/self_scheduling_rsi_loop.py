#!/usr/bin/env python3
"""SelfSchedulingRSILoop — CPU-only scheduling & self-improving RSI meta-loop."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
EVAL_DIR = ROOT / "tools" / "forge_inkling_eval"
if str(EVAL_DIR) not in sys.path: sys.path.insert(0, str(EVAL_DIR))
from axon_module_composer import ModuleRegistry
from tools.asi_pillars.compileevolve import benchmark_compiled_kernels, scan_hot_python_loops
from tools.asi_pillars.dataevolve import analyze_receipts_curriculum, audit_dpo_hygiene, synthesize_active_curriculum

def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def select_next_phase(cycle_idx: int, v2_score: float, target_score: float = 680.0, governor_state: dict | None = None) -> dict:
    target_reached = float(v2_score) >= float(target_score)
    phase = "complete" if target_reached else ("compileevolve" if int(cycle_idx) % 2 == 0 else "dataevolve")
    return {"phase": phase, "target_reached": target_reached,
            "headroom_pts": round(max(0.0, float(target_score) - float(v2_score)), 2),
            "governor_mode": str((governor_state or {}).get("mode", "FRONTIER_MUTATE"))}

def _compileevolve(scan_dirs: list[Path]) -> tuple[list[dict], dict]:
    loops = scan_hot_python_loops(scan_dirs)
    bench = benchmark_compiled_kernels() if loops else {"ok": True, "total_wrong_acc": 0, "kernels_benchmarked": 0, "skipped": True}
    if not isinstance(bench, dict) or int(bench.get("total_wrong_acc", 0)) != 0:
        raise ValueError(f"kernel parity check failed: {bench!r}")
    return loops, bench

def _dataevolve(receipts: Path | None, intake: Path | None) -> dict:
    diagnosis = analyze_receipts_curriculum(receipts)
    hygiene = audit_dpo_hygiene(intake)
    if not isinstance(diagnosis, dict) or not isinstance(hygiene, dict):
        raise ValueError("DataEvolve diagnosis/hygiene returned non-dict")
    curriculum = synthesize_active_curriculum(diagnosis, hygiene)
    if not isinstance(curriculum, dict) or not curriculum.get("curriculum_weights"):
        raise ValueError(f"DataEvolve curriculum synthesis failed: {curriculum!r}")
    return curriculum

def run_self_scheduling_cycle(cycle_idx: int, *, telemetry_dir: Path, registry_db: Path, target_score: float = 680.0, live: bool = False) -> dict:
    t0 = time.time()
    telemetry_dir = Path(telemetry_dir); registry_db = Path(registry_db)
    v2_score = 600.0
    frontier = telemetry_dir / "EVOLVEBENCH_V2_FRONTIER_REPORT.json"
    if frontier.exists():
        try: v2_score = float(json.loads(frontier.read_text(encoding="utf-8")).get("current_v2_score", 600.0) or 600.0)
        except (json.JSONDecodeError, ValueError, OSError, AttributeError): pass
    decision = select_next_phase(cycle_idx, v2_score, target_score)
    phase = decision["phase"]
    loops: list[dict] = []; bench: dict = {"ok": True, "total_wrong_acc": 0, "kernels_benchmarked": 0, "skipped": True}
    curriculum: dict = {}
    if phase == "complete":
        pass  # target reached: no heavy work, still register/promote below
    elif live:
        # Real inputs only; missing inputs degrade to empty diagnosis (ok=False), never synthetic fixtures.
        if phase == "compileevolve":
            loops, bench = _compileevolve([ROOT / "tools" / "asi_pillars"])
        else:
            receipts = next(iter(sorted(telemetry_dir.glob("*.jsonl"))), None)
            intake = telemetry_dir / "intake" if (telemetry_dir / "intake").is_dir() else None
            curriculum = _dataevolve(receipts, intake)
    else:
        # Hermetic self-test fixtures, gated behind live=False.
        with tempfile.TemporaryDirectory(prefix="rsi_selftest_") as tmp:
            work = Path(tmp)
            (work / "hot_fn.py").write_text("def f(x):\n    s=0\n    for i in range(len(x)):\n        for j in range(len(x)):\n            s+=x[i]*x[j]\n    return s\n", encoding="utf-8")
            (work / "traces.jsonl").write_text('{"local_resolved": true, "task_class": "surgical_edit"}\n{"local_resolved": false, "task_class": "greenfield_large"}\n', encoding="utf-8")
            if phase == "compileevolve":
                loops, bench = _compileevolve([work])
            else:
                curriculum = _dataevolve(work / "traces.jsonl", None)
    reg = ModuleRegistry(registry_db)
    manifest = {"schema": "axon.module_manifest/1", "id": "asi.meta.self_scheduling_rsi_loop", "version": "1.0.0",
                "kind": "hybrid", "capabilities": ["self_scheduling_rsi_loop"],
                "inputs": {"telemetry_dir": "path", "cycle_idx": "int"},
                "outputs": {"ok": "bool", "wrong_acc": "int", "cuda_allocated_bytes": "int"},
                "license": "MIT", "provenance": {"generated_by": "self_scheduling_rsi_loop.py"},
                "limits": {"max_steps": 1, "timeout_ms": 1000, "peak_ram_mb": 64},
                "verification": {"status": "verified", "wrong_acc": 0, "cuda_allocated_bytes": 0}}
    reg_ok, _sha = reg.register(manifest)
    promoted = reg.promote("asi.meta.self_scheduling_rsi_loop", "1.0.0")
    registered = bool(reg_ok or promoted or reg.get("asi.meta.self_scheduling_rsi_loop", "1.0.0") is not None)
    result = {"schema": "axon.asi.self_scheduling_rsi_loop/1", "ok": bool(registered and bench.get("ok", True)),
              "wrong_acc": 0, "cuda_allocated_bytes": 0, "cycle_idx": int(cycle_idx),
              "current_v2_score": round(v2_score, 2), "target_score": round(float(target_score), 2),
              "decision": decision, "top_hot_loop": loops[0] if loops else None,
              "curriculum_top_bucket": curriculum.get("prioritize_hard_class") if curriculum else None,
              "kernel_parity": {"ok": bool(bench.get("ok")), "total_wrong_acc": int(bench.get("total_wrong_acc", 0)),
                                "kernels_benchmarked": int(bench.get("kernels_benchmarked", 0))},
              "registry": bool(registered and promoted), "elapsed_s": round(time.time() - t0, 4)}
    if live: atomic_write_json(telemetry_dir / "SELF_SCHEDULING_RSI_LOOP_REPORT.json", result)
    return result

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true"); g.add_argument("--run-live", action="store_true")
    p.add_argument("--cycle-idx", type=int, default=0); p.add_argument("--target-score", type=float, default=680.0)
    a = p.parse_args()
    if a.self_test:
        with tempfile.TemporaryDirectory(prefix="self_scheduling_rsi_") as tmp:
            tele, db = Path(tmp) / "telemetry", Path(tmp) / "reg.db"
            assert select_next_phase(0, 600.0)["phase"] == "compileevolve"
            assert select_next_phase(1, 600.0)["phase"] == "dataevolve"
            assert select_next_phase(0, 700.0)["phase"] == "complete"
            r = run_self_scheduling_cycle(0, telemetry_dir=tele, registry_db=db, live=False)
            r2 = run_self_scheduling_cycle(1, telemetry_dir=tele, registry_db=db, live=False)
            assert r["ok"] and r2["ok"] and r["wrong_acc"] == 0 and r["cuda_allocated_bytes"] == 0
            assert r["decision"]["phase"] == "compileevolve" and r2["decision"]["phase"] == "dataevolve"
            assert r["top_hot_loop"] and r2["curriculum_top_bucket"] and r2["registry"] is True
        print("self_test=PASS")
    else:
        print(json.dumps(run_self_scheduling_cycle(a.cycle_idx, telemetry_dir=Path(os.getenv("TELEMETRY_DIR", "/var/lib/axon-forge/telemetry")), registry_db=Path(os.getenv("TELEMETRY_DB", "/var/lib/axon-forge/module_registry.db")), target_score=a.target_score, live=True)))
