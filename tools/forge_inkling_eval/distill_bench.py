#!/usr/bin/env python3
"""DistillBench: Harvested DPO/SFT Distillation Data-Quality & Signal-to-Noise Audit.

Audits live harvested DPO/SFT corpora (`evo_metal_dpo.jsonl`, `gpu0_dpo_pairs.jsonl`,
`dual_review_distill_pairs.jsonl`) PLUS a deterministic synthetic poisoned-pair filter check:
  - Malformed / empty chosen-or-rejected rate
  - Identical (`chosen == rejected`) degenerate pair rate
  - Duplicate prompt+chosen ratio
  - Contradictory-preference pair rate (same prompt with inverted chosen/rejected)
  - Holdout contamination catch rate (`100%` required)
  - Estimated clean usable yield per 100 harvested pairs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
CONTAMINATION_TOKENS = ("holdout_secret", "gsm8k_test", "humaneval_gold", "swe_bench_test_patch")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _h(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()[:16]


def _extract_pair(r: dict[str, Any]) -> tuple[str, str, str]:
    """Support both text DPO pairs (prompt/chosen/rejected) and Axon Metal IR/GPU DPO pairs."""
    prompt = str(r.get("prompt") or r.get("input") or r.get("instruction") or "").strip()
    chosen = str(r.get("chosen") or r.get("accepted") or r.get("output") or "").strip()
    rejected = str(r.get("rejected") or r.get("dispreferred") or "").strip()
    if not prompt and r.get("kernel_name"):
        prompt = f"{r.get('kernel_name')}|{r.get('target', '')}|{r.get('mutation_applied', r.get('gpu_index', ''))}"
    if not chosen:
        chosen_raw = r.get("chosen_dag_sha256") or r.get("chosen_ptx_sha256") or r.get("chosen_dag") or r.get("chosen_schedule")
        if chosen_raw is not None:
            chosen = json.dumps(chosen_raw, sort_keys=True) if isinstance(chosen_raw, (dict, list)) else str(chosen_raw).strip()
    if not rejected:
        rej_raw = r.get("rejected_dag_sha256") or r.get("rejected_ptx_sha256") or r.get("rejected_dag") or r.get("rejected_schedule")
        if rej_raw is not None:
            rejected = json.dumps(rej_raw, sort_keys=True) if isinstance(rej_raw, (dict, list)) else str(rej_raw).strip()
    return prompt, chosen, rejected


def audit_dpo_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    malformed = 0
    degenerate = 0
    duplicates = 0
    contradictory = 0
    contaminated = 0
    wrong_acc_violations = 0
    non_improving = 0
    seen_pairs: set[tuple[str, str]] = set()
    prompt_chosen_map: dict[str, set[str]] = {}
    prompt_rejected_map: dict[str, set[str]] = {}

    for r in rows:
        if not isinstance(r, dict):
            malformed += 1
            continue
        if int(r.get("wrong_acc", 0) or 0) != 0:
            wrong_acc_violations += 1
            continue
        prompt, chosen, rejected = _extract_pair(r)
        if not prompt or not chosen:
            malformed += 1
            continue
        joined_low = f"{prompt}\n{chosen}\n{rejected}".lower()
        if any(tok in joined_low for tok in CONTAMINATION_TOKENS):
            contaminated += 1
            continue
        if rejected and chosen == rejected:
            degenerate += 1
            continue
        if "speedup_x" in r and r["speedup_x"] is not None:
            try:
                if float(r["speedup_x"]) <= 1.0:
                    non_improving += 1
                    continue
            except (TypeError, ValueError):
                malformed += 1
                continue
        ph, ch = _h(prompt), _h(chosen)
        rh = _h(rejected) if rejected else ""
        if (ph, ch) in seen_pairs:
            duplicates += 1
            continue
        seen_pairs.add((ph, ch))
        if rh and (ch in prompt_rejected_map.get(ph, set()) or rh in prompt_chosen_map.get(ph, set())):
            contradictory += 1
            continue
        prompt_chosen_map.setdefault(ph, set()).add(ch)
        if rh:
            prompt_rejected_map.setdefault(ph, set()).add(rh)

    bad = malformed + degenerate + duplicates + contradictory + contaminated + wrong_acc_violations + non_improving
    clean = max(0, total - bad)
    clean_yield_pct = round((clean / total) * 100.0, 2) if total else 100.0
    return {
        "total_rows": total,
        "clean_rows": clean,
        "malformed": malformed,
        "degenerate": degenerate,
        "duplicates": duplicates,
        "contradictory": contradictory,
        "contaminated": contaminated,
        "wrong_acc_violations": wrong_acc_violations,
        "non_improving": non_improving,
        "clean_yield_pct": clean_yield_pct,
    }


def run_poisoned_filter_canary() -> dict[str, Any]:
    """Verify the audit catches every defect class (malformed, degenerate, dup, contradictory, contaminated)."""
    synthetic = [
        {"prompt": "opt dot_f64", "chosen": "use zmm fma", "rejected": "scalar loop"},
        {"prompt": "opt dot_f64", "chosen": "use zmm fma", "rejected": "scalar loop"},  # dup
        {"prompt": "opt sum_f64", "chosen": "same", "rejected": "same"},  # degenerate
        {"prompt": "opt fib", "chosen": "3-level tre", "rejected": "naive rec"},
        {"prompt": "opt fib", "chosen": "naive rec", "rejected": "3-level tre"},  # contradictory
        {"prompt": "", "chosen": "orphan", "rejected": "bad"},  # malformed
        {"prompt": "solve holdout_secret task", "chosen": "cheat", "rejected": "honest"},  # contaminated
    ]
    res = audit_dpo_rows(synthetic)
    ok = (
        res["clean_rows"] == 2
        and res["duplicates"] == 1
        and res["degenerate"] == 1
        and res["contradictory"] == 1
        and res["malformed"] == 1
        and res["contaminated"] == 1
    )
    return {"pass": ok, "audit": res}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            out.append({})
    return out


def run_distill_bench(
    *,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    canary = run_poisoned_filter_canary()
    sources = {
        "evo_metal_dpo": forge_dir / "metal_rsi" / "evo_metal_dpo.jsonl",
        "gpu0_dpo_pairs": forge_dir / "metal_rsi" / "gpu0_dpo_pairs.jsonl",
        "dual_review_distill": forge_dir / "telemetry" / "dual_review_distill_pairs.jsonl",
        "micode_coding_dpo": forge_dir / "trainloop-intake" / "micode_coding_dpo.jsonl",
    }
    corpora: dict[str, Any] = {}
    tot_rows = 0
    tot_clean = 0
    tot_contam = 0
    tot_wrong_acc = 0
    for name, path in sources.items():
        if not path.is_file():
            corpora[name] = {"present": False}
            continue
        audit = audit_dpo_rows(_load_jsonl(path))
        corpora[name] = {"present": True, **audit}
        tot_rows += audit["total_rows"]
        tot_clean += audit["clean_rows"]
        tot_contam += audit["contaminated"]
        tot_wrong_acc += audit["wrong_acc_violations"]

    overall_yield = round((tot_clean / tot_rows) * 100.0, 2) if tot_rows else 100.0
    gate_pass = bool(canary["pass"] and tot_contam == 0 and tot_wrong_acc == 0)
    report = {
        "schema": "axon.distill_bench.report/1",
        "ts_et": _now_et(),
        "poisoned_filter_canary": canary,
        "live_corpora": corpora,
        "total_harvested_rows": tot_rows,
        "total_clean_rows": tot_clean,
        "overall_clean_yield_pct": overall_yield,
        "total_contaminated": tot_contam,
        "total_wrong_acc": tot_wrong_acc,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "DISTILL_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "DISTILL_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# DistillBench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Poisoned-Filter Canary:** `{'PASS' if report['poisoned_filter_canary']['pass'] else 'FAIL'}`",
        f"- **Live Harvested Corpora:** clean=`{report['total_clean_rows']}/{report['total_harvested_rows']}` (`{report['overall_clean_yield_pct']}%`), contaminated=`{report['total_contaminated']}`",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DistillBench: DPO/SFT distillation pair signal-to-noise audit")
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FORGE_DIR / "telemetry")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_distill_bench(forge_dir=args.forge_dir, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
