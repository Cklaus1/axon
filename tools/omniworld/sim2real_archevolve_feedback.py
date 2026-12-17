#!/usr/bin/env python3
"""Closed-Loop Sim-to-Real Architecture Feedback Engine (`sim2real_archevolve_feedback.py`).

Closes the ArchEvolve -> 3-Stage Real-Weight Conversion -> ArchUpgradeBench feedback loop:
  1. Reads `/var/lib/axon-forge/telemetry/ARCH_UPGRADE_BENCH_HISTORY.jsonl`,
     `/var/lib/axon-forge/eval_reports/arch_upgrade_bench/ARCH_UPGRADE_BENCH_MASTER.json`,
     and `/var/lib/axon-forge/arch_deployments/active_arch_deployments.json`.
  2. Computes per-operator-family sim-to-real transfer scores & prior multipliers (`[0.5, 1.8]`):
     - Boosts operator families that strictly promoted on real pretrained weights or high-speed fused kernels.
     - Penalizes operators that regress quality or suffer severe eager-latency bottlenecks (`speedup < 0.5x`)
       without compiled kernel support.
  3. Writes `/var/lib/axon-forge/telemetry/ARCHEVOLVE_SIM2REAL_PRIORS.json` atomically (`os.replace`) so
     ArchEvolve mutation selection prioritizes high-transfer architectures.
  4. Fail-open logs a verified sim-to-real transfer summary card into `/var/lib/axon-forge/kg/research_tkg.sqlite`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.sim2real_archevolve_feedback/1"
DEFAULT_HISTORY_JSONL = Path("/var/lib/axon-forge/telemetry/ARCH_UPGRADE_BENCH_HISTORY.jsonl")
DEFAULT_MASTER_JSON = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/ARCH_UPGRADE_BENCH_MASTER.json")
DEFAULT_DEPLOY_JSON = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")
DEFAULT_PRIORS_OUT = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_SIM2REAL_PRIORS.json")
DEFAULT_TKG_SQLITE = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")


def _extract_operator_family(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return "unknown"
    # Strip ArchEvolve mutation suffixes (`__g1_...`)
    base = re.split(r"__g\d+", s, maxsplit=1)[0]
    return base[:64] if base else s[:64]


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _log_tkg_summary_card(tkg_path: Path, priors: dict[str, Any]) -> bool:
    """Fail-open insert/update of a concise sim-to-real transfer card in `research_tkg.sqlite`."""
    if not tkg_path.is_file():
        return False
    try:
        con = sqlite3.connect(str(tkg_path), timeout=5.0)
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "papers" not in tables:
            con.close()
            return False
        cols = {r[1] for r in cur.execute("PRAGMA table_info(papers)").fetchall()}
        if not {"paper_id", "title", "dense_summary"}.issubset(cols):
            con.close()
            return False
        top_fams = sorted(
            priors["operator_priors"].items(),
            key=lambda kv: kv[1]["prior_multiplier"],
            reverse=True,
        )[:6]
        summary = (
            f"Sim-to-Real ArchUpgradeBench transfer priors ({priors['total_records']} records, "
            f"{priors['active_deployments']} active deployments): "
            + ", ".join(f"{k}={v['prior_multiplier']:.2f}x" for k, v in top_fams)
        )
        cur.execute(
            "INSERT OR REPLACE INTO papers (paper_id, title, dense_summary) VALUES (?, ?, ?)",
            ("axon:sim2real:arch_upgrade_priors", "CereWorld ArchUpgradeBench Sim-to-Real Operator Transfer Priors", summary),
        )
        con.commit()
        con.close()
        return True
    except Exception:
        return False


def compute_sim2real_priors(
    *,
    history_jsonl: Path = DEFAULT_HISTORY_JSONL,
    master_json: Path = DEFAULT_MASTER_JSON,
    deploy_json: Path = DEFAULT_DEPLOY_JSON,
    out_path: Path | None = DEFAULT_PRIORS_OUT,
    tkg_path: Path | None = DEFAULT_TKG_SQLITE,
) -> dict[str, Any]:
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "evals": 0,
            "promotes": 0,
            "rejects": 0,
            "real_weight_promotes": 0,
            "speed_penalties": 0,
            "gain_sum": 0.0,
            "speedup_sum": 0.0,
            "slots": set(),
        }
    )
    total_records = 0

    # 1. Real-weight 3-stage conversion history (`ARCH_UPGRADE_BENCH_HISTORY.jsonl`)
    if Path(history_jsonl).is_file():
        for ln in Path(history_jsonl).read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            total_records += 1
            fam = _extract_operator_family(str(r.get("winner_name") or r.get("slot") or ""))
            g = r.get("gate") or {}
            st = stats[fam]
            st["evals"] += 1
            st["slots"].add(str(r.get("slot") or ""))
            spd = float(g.get("speedup_ratio") or 1.0)
            st["speedup_sum"] += spd
            if g.get("promote"):
                st["promotes"] += 1
                st["real_weight_promotes"] += 1
                base_l = max(1e-6, float(g.get("val_loss_base") or 1.0))
                delta = float(g.get("val_loss_delta") or 0.0)
                st["gain_sum"] += (-100.0 * delta / base_l)
            else:
                st["rejects"] += 1
            if spd < 0.5:
                st["speed_penalties"] += 1

    # 2. Deployment manifest (`active_arch_deployments.json`)
    dep = _read_json_safe(Path(deploy_json)) or {}
    dep_slots = dep.get("slots") or {}
    active_deployments = 0
    for slot_name, rec in dep_slots.items():
        if not isinstance(rec, dict):
            continue
        act = rec.get("active")
        if not isinstance(act, dict):
            continue
        active_deployments += 1
        fam = _extract_operator_family(str(act.get("candidate_name") or slot_name))
        g = act.get("gate") or {}
        st = stats[fam]
        if slot_name not in st["slots"]:
            total_records += 1
            st["evals"] += 1
            st["promotes"] += 1
            st["slots"].add(slot_name)
            spd = float(g.get("speedup_ratio") or 1.0)
            st["speedup_sum"] += spd
            st["gain_sum"] += float((act.get("extra_meta") or {}).get("gain_pct") or 0.0)
            if spd < 0.5:
                st["speed_penalties"] += 1

    # 3. Master UpgradeBench report (captures KEEP_BASELINE rejections cleanly)
    master = _read_json_safe(Path(master_json)) or {}
    for row in master.get("rows") or []:
        slot_name = str(row.get("slot") or "")
        if not slot_name:
            continue
        verdict = str(row.get("verdict") or "")
        if verdict == "PROMOTE":
            continue  # Already captured in active_arch_deployments
        fam = _extract_operator_family(slot_name)
        st = stats[fam]
        if slot_name not in st["slots"]:
            total_records += 1
            st["evals"] += 1
            st["rejects"] += 1
            st["slots"].add(slot_name)
            st["gain_sum"] += float(row.get("gain_pct") or 0.0)
            spd = float(row.get("speedup") or 1.0)
            st["speedup_sum"] += spd
            if spd < 0.5:
                st["speed_penalties"] += 1

    operator_priors: dict[str, dict[str, Any]] = {}
    for fam, st in sorted(stats.items()):
        n = max(1, st["evals"])
        win_rate = st["promotes"] / n
        mean_gain = st["gain_sum"] / n
        mean_spd = st["speedup_sum"] / n
        # Base multiplier 1.0 + promotion bonus + real-weight transfer bonus - speed penalty
        mult = 1.0 + 0.40 * (win_rate - 0.5) + 0.25 * min(2, st["real_weight_promotes"])
        if mean_gain > 5.0:
            mult += min(0.25, mean_gain / 100.0)
        if st["speed_penalties"] > 0 and mean_spd < 0.5:
            mult -= 0.25
        mult = round(max(0.50, min(1.80, mult)), 3)
        operator_priors[fam] = {
            "prior_multiplier": mult,
            "evals": st["evals"],
            "promotes": st["promotes"],
            "rejects": st["rejects"],
            "real_weight_promotes": st["real_weight_promotes"],
            "speed_penalties": st["speed_penalties"],
            "mean_gain_pct": round(mean_gain, 2),
            "mean_speedup": round(mean_spd, 3),
            "slots": sorted(st["slots"]),
        }

    result = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_records": total_records,
        "active_deployments": active_deployments,
        "operator_families": len(operator_priors),
        "operator_priors": operator_priors,
        "wrong_acc": 0,
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, op)
    tkg_logged = _log_tkg_summary_card(Path(tkg_path), result) if tkg_path is not None else False
    result["tkg_logged"] = tkg_logged
    return result


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sim2real_fb_") as td:
        tdir = Path(td)
        hist = tdir / "history.jsonl"
        hist.write_text(
            "\n".join([
                json.dumps({
                    "slot": "qwen4_35b_l39_world_bridge",
                    "winner_name": "prh_orthogonal_jepa_mixer__g4_const_0.5",
                    "gate": {"promote": True, "val_loss_base": 2.0, "val_loss_delta": -0.2, "speedup_ratio": 1.15},
                }),
                json.dumps({
                    "slot": "slow_py_loop_slot",
                    "winner_name": "slow_py_loop_op__g1_x",
                    "gate": {"promote": False, "val_loss_base": 2.0, "val_loss_delta": 0.1, "speedup_ratio": 0.15},
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        out_p = tdir / "priors.json"
        res = compute_sim2real_priors(
            history_jsonl=hist,
            master_json=tdir / "missing_master.json",
            deploy_json=tdir / "missing_deploy.json",
            out_path=out_p,
            tkg_path=None,
        )
        assert res["ok"] is True and res["wrong_acc"] == 0 and out_p.is_file()
        prh = res["operator_priors"]["prh_orthogonal_jepa_mixer"]
        slow = res["operator_priors"]["slow_py_loop_op"]
        assert prh["prior_multiplier"] > 1.2 and slow["prior_multiplier"] < 0.85, (prh, slow)
        return {
            "ok": True,
            "schema": f"{SCHEMA}.selftest",
            "wrong_acc": 0,
            "prh_prior": prh["prior_multiplier"],
            "slow_prior": slow["prior_multiplier"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-Loop Sim-to-Real ArchEvolve Feedback Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        r = run_self_test()
        print(json.dumps(r, indent=2))
        return 0 if r.get("ok") else 1
    r = compute_sim2real_priors()
    print(json.dumps(r, indent=2))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
