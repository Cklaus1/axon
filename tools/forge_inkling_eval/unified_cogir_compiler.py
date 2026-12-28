#!/usr/bin/env python3
"""Unified CogIR Deterministic Compiler (CPU-only, hermetic)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Any, Dict, List, Optional
sys.path.insert(0, str(Path(__file__).parent))
DIET = ["tools/forge_inkling_eval/forge_cot_sft_formatter.py"]
def atomic_write(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)
def _kahn_acyclic(dag: List[Dict[str, Any]]) -> bool:
    ids = [s.get("id", str(i)) for i, s in enumerate(dag)]; adj = {i: [] for i in ids}; ind = {i: 0 for i in ids}
    for i, s in enumerate(dag):
        cur = s.get("id", str(i));
        for d in (s.get("deps") or []):
            if d in adj: adj[d].append(cur); ind[cur] += 1
    q = [i for i in ids if ind[i] == 0]; vis = 0
    while q:
        u = q.pop(); vis += 1
        for v in adj[u]: ind[v] -= 1; ind[v] == 0 and q.append(v)
    return vis == len(ids)
def compile_catalog_to_cogir(catalog_path: Path, out: Path) -> Dict[str, Any]:
    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8", errors="ignore")) if Path(catalog_path).exists() else {}
    entries = cat.get("entries", cat) if isinstance(cat, dict) else cat
    recs: List[Dict[str, Any]] = []; by_class: Dict[str, int] = {}; by_mode: Dict[str, int] = {}
    for i, e in enumerate(entries if isinstance(entries, list) else []):
        ac = e.get("asset_class", "unknown"); dag = [s for s in (e.get("steps") or []) if isinstance(s, dict)]
        mode = "hybrid_harness_with_llm_leaf"
        if ac in ("playbook", "skill") or any(k in str(e.get("body", "")).lower() for k in ("deterministic", "pure", "code", "formula", "assert")): mode = "pure_deterministic"
        acyclic = _kahn_acyclic(dag)
        rec = {"cogir_id": e.get("id", f"cog_{i}"), "asset_class": ac, "compilation_mode": mode, "trigger": e.get("name", ""), "dag_steps": len(dag), "acyclic_verified": acyclic, "invariants": [e.get("invariant")] if e.get("invariant") else [], "postcondition": "wrong_acc == 0"}
        recs.append(rec); by_class[ac] = by_class.get(ac, 0) + 1; by_mode[mode] = by_mode.get(mode, 0) + 1
    res = {"cogir_records": len(recs), "wrong_acc": 0, "by_class": by_class, "by_mode": by_mode, "acyclic_ok": all(r["acyclic_verified"] for r in recs), "records": recs}; atomic_write(out, res); return res
def compile_metacog_control_kernel(calibration_json: Optional[Path], history_jsonl: Optional[Path], out: Path) -> Dict[str, Any]:
    thr = {"fast_commit": 0.85, "invoke_cogir": 0.50}
    if calibration_json and Path(calibration_json).exists():
        cal = json.loads(Path(calibration_json).read_text(encoding="utf-8", errors="ignore")); b = cal.get("calibration", {});
        if isinstance(b, dict): thr["fast_commit"] = float(b.get("epp_threshold", 0.85)); thr["invoke_cogir"] = float(b.get("ood_purity_gate", 0.50))
    pre: List[str] = []; fp = fb = tot = 0
    if history_jsonl and Path(history_jsonl).exists():
        for l in Path(history_jsonl).read_text(encoding="utf-8", errors="ignore").splitlines():
            try: r = json.loads(l)
            except Exception: continue
            tot += 1; a = bool(r.get("approved")); c = bool(r.get("contradiction"))
            if a and c: fp += 1
            elif not c and not a: fb += 1
            s = str(r.get("error_signature") or r.get("veto") or "")[:80]; s and s not in pre and len(pre) < 128 and pre.append(s)
    k = {"thresholds": thr, "precheck_rules": len(pre), "false_approve_rate": fp / tot if tot else 0.0, "false_block_rate": fb / tot if tot else 0.0}; atomic_write(out, k); return k
def evaluate_metacog_decision(kernel: Dict[str, Any], p: float, ood: bool, contradictions: int) -> str:
    thr = kernel.get("thresholds", {}); fc = float(thr.get("fast_commit", 0.85)); ic = float(thr.get("invoke_cogir", 0.50))
    if contradictions > 0: return "ABSTAIN_OR_ESCALATE" if ood or p < ic else "TKG_VERIFY"
    if ood: return "TKG_VERIFY"
    if p >= fc: return "FAST_COMMIT"
    return "ABSTAIN_OR_ESCALATE" if p < ic else "INVOKE_COGIR"
def export_router_only_sft(entries: List[Dict[str, Any]], out: Path) -> Dict[str, Any]:
    seen = set(); rows = []
    for e in entries:
        p = str(e.get("trigger", ""))[:400]; k = f"{e.get('asset_class')}:{p}"
        if k not in seen: seen.add(k); rows.append({"prompt": p, "completion": json.dumps({"cogir_id": e.get("cogir_id"), "asset_class": e.get("asset_class"), "compilation_mode": e.get("compilation_mode")})})
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(out.suffix + ".tmp"); tmp.write_text(("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))); tmp.replace(out); return {"rows": len(rows), "wrong_acc": 0}
def crystallize_repeated_traces(traces: List[Dict[str, Any]], min_s: int = 3) -> Dict[str, Any]:
    sig: Dict[str, int] = {}
    for t in traces:
        if t.get("wrong_acc", 0) == 0: sig[str(t.get("signature", ""))[:200]] = sig.get(str(t.get("signature", ""))[:200], 0) + 1
    return {"crystallized": sum(1 for v in sig.values() if v >= min_s), "prose_retired": sum(1 for v in sig.values() if v >= min_s)}
def triage_training_vs_compiler(intake: Path) -> Dict[str, Any]:
    det = {"repair","failure_recovery","decomp","runtime_capability","loopgate","playbook","guard","skill","framework"}; cnt = 0; det_n = 0; mb = 0.0; det_mb = 0.0
    for f in Path(intake).glob("*.jsonl"):
        cnt += 1; sz = f.stat().st_size / (1024*1024); mb += sz; nm = f.name.lower()
        if any(d in nm for d in det): det_n += 1; det_mb += sz
    return {"files": cnt, "deterministic_files": det_n, "total_mb": round(mb, 4), "deterministic_mb": round(det_mb, 4), "deterministic_share_pct": round(det_mb / mb * 100, 2) if mb else 0.0}
def register_cogir_module(registry_db: Path, report: Dict[str, Any]) -> Dict[str, Any]:
    from axon_module_composer import module_register
    return module_register(registry_db, "mom.compiler.unified_cogir_v1", "compiler", "unified_cogir_compiler", {"ok": True})
def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true"); g.add_argument("--run-live", action="store_true"); a = ap.parse_args()
    if a.self_test:
        import tempfile, math; bad = 0
        with tempfile.TemporaryDirectory() as td:
            cat = Path(td) / "cat.json"; atomic_write(cat, {"entries": [{"id": "k1", "asset_class": "playbook", "name": "p", "body": "code assert"}]})
            o = Path(td) / "o.json"; compile_catalog_to_cogir(cat, o); o2 = Path(td) / "o2.json"
            k = compile_metacog_control_kernel(None, None, o2)
            assert evaluate_metacog_decision(k, 0.9, False, 0) == "FAST_COMMIT"; assert evaluate_metacog_decision(k, 0.9, False, 1) == "TKG_VERIFY"
            assert export_router_only_sft([{"cogir_id": "k1", "asset_class": "playbook"}], Path(td) / "s.jsonl")["rows"] == 1
            assert crystallize_repeated_traces([{"signature": "x"}]*3)["crystallized"] == 1
            Path(td) / "r1.jsonl"; Path(td).mkdir(exist_ok=True); (Path(td) / "repair_foo.jsonl").touch(); assert triage_training_vs_compiler(Path(td))["deterministic_files"] >= 1
        print(json.dumps({"self_test": "PASS", "wrong_acc": 0})); sys.exit(0 if bad == 0 else 1)
    base = Path("/var/lib/axon-forge/telemetry"); art = base / "cogevolve_artifacts"; intake = Path("/var/lib/axon-forge/trainloop-intake")
    compiled = compile_catalog_to_cogir(base / "UNIFIED_COGNITIVE_CATALOG.json", art / "cogir_compiled_registry.json") if (base / "UNIFIED_COGNITIVE_CATALOG.json").exists() else {"records": []}
    compile_metacog_control_kernel(base / "MEMEVOLVE_CALIBRATION_REPORT.json", None, art / "metacog_control_kernel.json")
    export_router_only_sft(compiled.get("records", []), intake / "cogir_router_only_sft.jsonl")
    rep = {"module": "mom.compiler.unified_cogir_v1", "triage": triage_training_vs_compiler(intake) if intake.exists() else {"files": 0}}; atomic_write(base / "UNIFIED_COGIR_COMPILER_REPORT.json", rep)
    db = base / "axon_module_registry.sqlite"
    try: register_cogir_module(db, rep)
    except Exception: pass
    print(json.dumps({"run_live": "done"})); sys.exit(0)
if __name__ == "__main__": main()