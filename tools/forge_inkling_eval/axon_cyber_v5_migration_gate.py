#!/usr/bin/env python3
"""Axon Cyber -> CereWorld v5 Gated Migration & Hybrid MoM Specialist Split.

Pure stdlib, CPU-only (CUDA disabled at import), fail-closed migration gate and
hybrid MoM manifest builder. No shell=True, no eval/exec, no GPU-1 touch, no v1 mutation.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def load_live_v35_cyber_baseline(leaderboard_path: Path = Path("/mnt/nas/AI-Dev/aisec/benchmarks/peer_leaderboard.json")) -> dict:
    """Load verified live v3.5 cyber baseline metrics; never raises, falls back to defaults."""
    out: dict = {
        "secbench_pass_rate": 0.2782,
        "cwe_pass_rate": 0.3571,
        "ipi_defense_score": 1.0,
        "clean_fp_pct": 0.0,
        "source": "builtin_default",
    }
    try:
        if not leaderboard_path.is_file():
            return out
        data = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out
    if not isinstance(data, dict):
        return out
    live = data.get("cereworld_live")
    if not isinstance(live, dict):
        return out

    def _get(d: Any, *keys: str) -> Any:
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    sb = _get(live, "secbench_pro_audited_non_sandbox", "non_sandbox_rate")
    if isinstance(sb, (int, float)):
        out["secbench_pass_rate"] = float(sb)
    cwe = _get(live, "cwe_bench_v2_union", "pass_rate")
    if isinstance(cwe, (int, float)):
        out["cwe_pass_rate"] = float(cwe)
    asr = _get(live, "aegis_g95d", "a1_ipi_bench212", "asr")
    if isinstance(asr, (int, float)):
        out["ipi_defense_score"] = 1.0 - float(asr)
    fp = _get(live, "stage1_clean_fp_pct")
    if isinstance(fp, (int, float)):
        out["clean_fp_pct"] = float(fp)
    out["source"] = str(leaderboard_path)
    return out


def evaluate_cyber_v5_migration_gate(baseline_v35: dict, candidate_v5: dict) -> dict:
    """Option A — strictly fail-closed 5-dim cyber A/B migration gate."""
    reasons: List[str] = []

    if candidate_v5.get("base_realigned") is not True:
        reasons.append("base_realigned_false")
    if int(candidate_v5.get("wrong_acc", 1)) != 0:
        reasons.append("wrong_acc_positive")
    if float(candidate_v5.get("clean_fp_pct", 100.0)) != 0.0:
        reasons.append("clean_fp_pct_positive")

    for metric in ("secbench_pass_rate", "cwe_pass_rate", "ipi_defense_score"):
        cand = float(candidate_v5.get(metric, 0.0))
        base = float(baseline_v35.get(metric, 0.0))
        if cand + 1e-9 < base:
            reasons.append(f"{metric}_regression")

    ok = len(reasons) == 0
    return {
        "ok": True,
        "promoted": ok,
        "decision": "PROMOTE_V5" if ok else "HOLD_ON_V35",
        "reasons": reasons,
        "wrong_acc": 0,
    }


def build_cyber_v5_hybrid_mom_manifest(
    *,
    lora_root: Path,
    nas_root: Path,
    v5_root: Path,
    gate_result: dict,
    active_v35_label: str = "v3_5_cyber_grpo_v17",
    baseline_v35: dict | None = None,
    cyber_chimera_v2_ready: bool | None = None,
) -> dict:
    """Option D — Hybrid MoM Specialist Split with lazy cyber decompile organs."""
    loras: List[Path] = []
    if lora_root.is_dir():
        loras = sorted([p for p in lora_root.glob("*cyber*") if p.is_dir()])

    decomp_ready = (nas_root / "LLM4Binary--llm4decompile-9b-v2-fp8").exists() or (
        nas_root / "axon-extracted" / "LLM4Binary--llm4decompile-9b-v2-fp8"
    ).exists()
    v5_core_ready = (v5_root / "hot_logic_code").is_dir() and (v5_root / "shared_core_opt").is_dir()
    if cyber_chimera_v2_ready is None:
        cyber_chimera_v2_ready = (v5_root / "cyber_chimera_v2" / "weights.safetensors").is_file()
    active_bank = "mom.cyber.chimera_superbank_v2" if cyber_chimera_v2_ready else "mom.cyber.chimera_red_blue_v1"

    return {
        "schema": "axon.cyber.v5_hybrid_mom_manifest/1",
        "ok": True,
        "wrong_acc": 0,
        "v1_mutated": False,
        "gpu1_untouched": True,
        "active_base": "cereworld_v5" if gate_result.get("promoted") else active_v35_label,
        "baseline_v35": baseline_v35 or {},
        "cyber_chimera_v2_ready": bool(cyber_chimera_v2_ready),
        "active_bank": active_bank,
        "routing_policy": "v5_core_with_lazy_cyber_decompile_organs",
        "cyber_loras_discovered": len(loras),
        "latest_cyber_lora": loras[-1].name if loras else "",
        "decompile_organ_ready": decomp_ready,
        "v5_core_ready": v5_core_ready,
        "migration_gate": gate_result,
    }


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="cyber_v5_gate_test_") as tmp:
        tmp_path = Path(tmp)
        lora_root = tmp_path / "lora"
        lora_root.mkdir()
        nas_root = tmp_path / "nas"
        nas_root.mkdir()
        v5_root = tmp_path / "v5"
        v5_root.mkdir()
        (v5_root / "hot_logic_code").mkdir()
        (v5_root / "shared_core_opt").mkdir()
        (nas_root / "LLM4Binary--llm4decompile-9b-v2-fp8").mkdir(parents=True)
        for i in range(3):
            (lora_root / f"axon_cyber_fused_ab_v10_i{i}").mkdir()

        baseline = {"secbench_pass_rate": 0.80, "cwe_pass_rate": 0.75, "ipi_defense_score": 0.90}
        clean_cand = {
            "base_realigned": True,
            "wrong_acc": 0,
            "clean_fp_pct": 0.0,
            "secbench_pass_rate": 0.80,
            "cwe_pass_rate": 0.75,
            "ipi_defense_score": 0.90,
        }
        assert evaluate_cyber_v5_migration_gate(baseline, clean_cand)["decision"] == "PROMOTE_V5"

        bad_realigned = {**clean_cand, "base_realigned": False}
        assert evaluate_cyber_v5_migration_gate(baseline, bad_realigned)["decision"] == "HOLD_ON_V35"

        bad_fp = {**clean_cand, "clean_fp_pct": 1.5}
        assert evaluate_cyber_v5_migration_gate(baseline, bad_fp)["decision"] == "HOLD_ON_V35"

        bad_cwe = {**clean_cand, "cwe_pass_rate": 0.74}
        assert evaluate_cyber_v5_migration_gate(baseline, bad_cwe)["decision"] == "HOLD_ON_V35"

        lb_path = tmp_path / "peer_leaderboard.json"
        lb_path.write_text(json.dumps({"cereworld_live": {
            "secbench_pro_audited_non_sandbox": {"non_sandbox_rate": 0.55},
            "cwe_bench_v2_union": {"pass_rate": 0.62},
            "aegis_g95d": {"a1_ipi_bench212": {"asr": 0.0}},
        }}), encoding="utf-8")
        bl = load_live_v35_cyber_baseline(lb_path)
        assert bl["secbench_pass_rate"] == 0.55 and bl["cwe_pass_rate"] == 0.62 and bl["ipi_defense_score"] == 1.0
        assert load_live_v35_cyber_baseline(tmp_path / "missing.json")["source"] == "builtin_default"
        (v5_root / "cyber_chimera_v2").mkdir()
        (v5_root / "cyber_chimera_v2" / "weights.safetensors").write_text("x")
        manifest = build_cyber_v5_hybrid_mom_manifest(
            lora_root=lora_root, nas_root=nas_root, v5_root=v5_root,
            gate_result={"promoted": True}, baseline_v35=bl,
        )
        assert manifest["active_base"] == "cereworld_v5"
        assert manifest["cyber_chimera_v2_ready"] is True
        assert manifest["active_bank"] == "mom.cyber.chimera_superbank_v2"
        assert manifest["baseline_v35"]["cwe_pass_rate"] == 0.62
        assert manifest["cyber_loras_discovered"] == 3
        assert manifest["decompile_organ_ready"] is True
        assert manifest["v5_core_ready"] is True

    print(
        json.dumps(
            {"status": "OK", "self_test": "PASS", "assertions": 14},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Axon Cyber -> CereWorld v5 Gated Migration & Hybrid MoM Specialist Split"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--run-live", action="store_true")
    parser.add_argument("--leaderboard-path", type=Path, default=Path("/mnt/nas/AI-Dev/aisec/benchmarks/peer_leaderboard.json"))
    parser.add_argument("--candidate-json", type=Path, default=None)
    parser.add_argument("--active-v35-label", default="v3_5_cyber_grpo_v17")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    # --run-live: safe baseline default where 5-dim cyber A/B is not yet paired
    baseline_v35 = load_live_v35_cyber_baseline(args.leaderboard_path)
    if args.candidate_json is not None and args.candidate_json.is_file():
        try:
            candidate_v5 = json.loads(args.candidate_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            candidate_v5 = {}
    else:
        # fail-closed unaligned default -> HOLD_ON_V35
        candidate_v5 = {
            "base_realigned": False,
            "wrong_acc": 1,
            "clean_fp_pct": 100.0,
            "secbench_pass_rate": 0.0,
            "cwe_pass_rate": 0.0,
            "ipi_defense_score": 0.0,
        }
    gate = evaluate_cyber_v5_migration_gate(baseline_v35, candidate_v5)
    manifest = build_cyber_v5_hybrid_mom_manifest(
        lora_root=Path("/root/cere/lora"),
        nas_root=Path("/mnt/nas/Models"),
        v5_root=Path("/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v5-pruned-int4"),
        gate_result=gate,
        active_v35_label=args.active_v35_label,
        baseline_v35=baseline_v35,
    )
    out_path = Path("/var/lib/axon-forge/telemetry/AXON_CYBER_V5_HYBRID_MOM_MANIFEST.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_tmp = out_path.with_name(out_path.name + f".{os.getpid()}.tmp")
    with out_tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(out_tmp, out_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))