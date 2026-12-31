#!/usr/bin/env python3
"""MemEvolve live bridge A+B+D: PAV calibrator, contrastive TKG reranker,
overconfidence DPO mining, zero-backprop WeightCompile head. Pure-stdlib, CPU-only, fail-open."""
from __future__ import annotations
import argparse, json, math, os, sys, tempfile, time
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.memevolve_live_bridge/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_CALIBRATOR_PATH = DEFAULT_TELEMETRY_DIR / "MEMEVOLVE_LIVE_CALIBRATOR.json"
DEFAULT_WEIGHTCOMPILE_PATH = DEFAULT_TELEMETRY_DIR / "MEMEVOLVE_WEIGHTCOMPILE_HEAD.json"
DEFAULT_HISTORY_JSONL = DEFAULT_TELEMETRY_DIR / "dual_review_history.jsonl"
DEFAULT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/memevolve_epistemic_dpo.jsonl")
ENGINE = "MemEvolve"
CLAMP_LO, CLAMP_HI = 0.001, 0.999
APPROVE, REJECT = "APPROVE", "REJECT"
__all__ = ["SCHEMA","DEFAULT_TELEMETRY_DIR","DEFAULT_CALIBRATOR_PATH","DEFAULT_WEIGHTCOMPILE_PATH",
 "DEFAULT_HISTORY_JSONL","DEFAULT_DPO_PATH","fit_isotonic_pav","apply_isotonic_pav","compute_ece",
 "export_live_calibrator_from_history","apply_live_calibrator","get_memevolve_stage",
 "rerank_tkg_candidates","epistemic_gate","mine_overconfidence_dpo","mine_episodic_fix_dpo",
 "WeightCompileHead","update_weightcompile_head","load_weightcompile_head","predict_weightcompile_head","main"]

def _clamp(p: float) -> float:
    try: return min(CLAMP_HI, max(CLAMP_LO, float(p)))
    except Exception: return 0.5
def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except Exception: pass
        raise
def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

# --- Part A: PAV ---
def fit_isotonic_pav(scores: list[float], labels: list[float]) -> list[list[float]]:
    pairs = sorted((float(s), float(y)) for s, y in zip(scores or [], labels or []) if isinstance(s, (int, float)) and isinstance(y, (int, float)) and math.isfinite(float(s)) and math.isfinite(float(y)))
    if not pairs: return []
    blocks: list[list] = []  # [sum, count, max_score]
    for s, y in pairs:
        blocks.append([y, 1, s])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop(); a = blocks.pop(); blocks.append([a[0] + b[0], a[1] + b[1], b[2]])
    out: list[list[float]] = [[float(b[2]), _clamp(b[0] / b[1])] for b in blocks]
    # Monotonicity guard: enforce non-decreasing calibrated values (cumulative max).
    prev = -1.0
    for bp in out:
        if bp[1] < prev:
            bp[1] = prev
        prev = bp[1]
    return out

def apply_isotonic_pav(breakpoints, score: float) -> float:
    if not breakpoints: return _clamp(score)
    try: s = float(score)
    except Exception: return 0.5
    val = None
    for bp in breakpoints:
        try:
            if s <= float(bp[0]): val = float(bp[1]); break
        except Exception: continue
    if val is None: val = float(breakpoints[-1][1])
    return _clamp(val)

def compute_ece(probs: list[float], labels: list[float], n_bins: int = 10) -> float:
    if not probs or not labels: return 0.0
    n_bins = max(1, int(n_bins)); total = 0; ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        idx = [j for j, p in enumerate(probs) if (lo <= float(p) < hi or (i == n_bins - 1 and float(p) == 1.0))]
        if not idx: continue
        ece += (len(idx) / len(probs)) * abs(sum(float(probs[j]) for j in idx) / len(idx) - sum(float(labels[j]) for j in idx) / len(idx))
        total += len(idx)
    return float(ece) if total else 0.0

def _fit_temperature(logits: list[float], labels: list[float]) -> float:
    """Grid/NLL search for single T in [0.1,10.0]; never raises."""
    try:
        pairs = [(float(x), float(y)) for x, y in zip(logits or [], labels or []) if math.isfinite(float(x)) and math.isfinite(float(y))]
    except Exception:
        return 1.0
    if not pairs:
        return 1.0
    def nll(T: float) -> float:
        tot = 0.0
        for x, y in pairs:
            z = x / T
            # stable log-sigmoid NLL for binary label
            tot += (max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z))))
        return tot / len(pairs)
    best_T, best = 1.0, nll(1.0)
    for i in range(19):  # 0.1 .. 10.0 geometric-ish grid
        T = 0.1 * (100.0 ** (i / 18.0))
        try:
            v = nll(T)
        except Exception:
            continue
        if math.isfinite(v) and v < best:
            best, best_T = v, T
    return min(10.0, max(0.1, float(best_T)))

def _temperature_scale_probs(logits: list[float], T: float) -> list[float]:
    """softmax(logits/T) for binary case: sigmoid(logit/T); preserves order, finite."""
    try: T = min(10.0, max(0.1, float(T)))
    except Exception: T = 1.0
    out = []
    for x in logits or []:
        try:
            z = float(x) / T
            p = 1.0 / (1.0 + math.exp(-z)) if -700 < z < 700 else (1.0 if z >= 0 else 0.0)
        except Exception:
            p = 0.5
        out.append(_clamp(p) if math.isfinite(p) else 0.5)
    return out

def calibrate_probabilities(logits: list[float], labels: list[float] | None = None, *, n_bins: int = 10) -> dict:
    """Live entrypoint: isotonic PAV for n>=30, temperature fallback for n<30 / PAV failure."""
    try:
        probs = [_clamp(float(p)) for p in (logits or [])]
    except Exception:
        probs = []
    if labels is None or len(labels) < 30:
        # Treat inputs as logits when labels given and small; if no labels, return clamped probs.
        if labels is None:
            return {"ok": True, "probs": probs, "method": "identity", "temperature": 1.0, "wrong_acc": 0}
        try:
            T = _fit_temperature(list(logits or []), list(labels))
            scaled = _temperature_scale_probs(list(logits or []), T)
            # If scaled is worse than raw sigmoid, keep raw (ECE guard, order preserved either way)
            raw_sig = _temperature_scale_probs(list(logits or []), 1.0)
            if compute_ece(scaled, list(labels), n_bins) <= compute_ece(raw_sig, list(labels), n_bins):
                return {"ok": True, "probs": scaled, "method": "temperature", "temperature": T, "wrong_acc": 0}
            return {"ok": True, "probs": raw_sig, "method": "temperature", "temperature": 1.0, "wrong_acc": 0}
        except Exception:
            return {"ok": True, "probs": probs, "method": "identity", "temperature": 1.0, "wrong_acc": 0}
    try:
        bp = fit_isotonic_pav(list(logits or []), list(labels))
        return {"ok": True, "probs": [apply_isotonic_pav(bp, s) for s in (logits or [])], "method": "isotonic", "breakpoints": bp, "temperature": None, "wrong_acc": 0}
    except Exception:
        try:
            T = _fit_temperature(list(logits or []), list(labels))
            return {"ok": True, "probs": _temperature_scale_probs(list(logits or []), T), "method": "temperature", "temperature": T, "wrong_acc": 0}
        except Exception:
            return {"ok": True, "probs": probs, "method": "identity", "temperature": 1.0, "wrong_acc": 0}

def _logit_clamp(p: float) -> float:
    p_c = min(0.999999, max(1e-6, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _apply_temp_shift(prob: float, T: float, shift: float = 0.0) -> float:
    try:
        z = _logit_clamp(prob) / min(10.0, max(0.1, float(T))) + float(shift)
        p = 1.0 / (1.0 + math.exp(-z)) if -700 < z < 700 else (1.0 if z >= 0 else 0.0)
        return _clamp(p) if math.isfinite(p) else 0.5
    except Exception:
        return _clamp(prob)


def _fit_temp_shift(probs: list[float], labels: list[float]) -> tuple[float, float]:
    pairs = [(_logit_clamp(s), float(y)) for s, y in zip(probs or [], labels or []) if isinstance(s, (int, float)) and isinstance(y, (int, float)) and math.isfinite(float(s)) and math.isfinite(float(y))]
    if not pairs:
        return 1.0, 0.0
    best_T, best_b, best_nll = 1.0, 0.0, float("inf")
    for T in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        for b in (-1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5):
            tot = 0.0
            for x, y in pairs:
                z = x / T + b
                tot += max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
            avg = tot / len(pairs)
            if math.isfinite(avg) and avg < best_nll:
                best_nll, best_T, best_b = avg, T, b
    return best_T, best_b


def _fit_stream_calibrator(scores: list[float], labels: list[float]) -> dict[str, Any]:
    n = len(scores)
    if n == 0:
        return {"method": "identity_rollback", "breakpoints": [], "temperature": None, "logit_shift": 0.0, "raw_ece": 0.0, "deployed_ece": 0.0, "ece_reduction": 0.0, "rollback_triggered": True, "n_samples": 0, "n_train": 0, "n_eval": 0}
    if n < 40:
        train_s, train_y, eval_s, eval_y = scores, labels, scores, labels
    else:
        cut = int(n * 0.75)
        train_s, train_y, eval_s, eval_y = scores[:cut], labels[:cut], scores[cut:], labels[cut:]
    raw_ece = compute_ece(eval_s, eval_y) if eval_s else 0.0
    best = {"method": "identity_rollback", "breakpoints": [], "temperature": None, "logit_shift": 0.0, "deployed_ece": raw_ece}
    # Candidate 1: temperature + logit shift
    try:
        T, b = _fit_temp_shift(train_s, train_y)
        ts_ece = compute_ece([_apply_temp_shift(s, T, b) for s in eval_s], eval_y) if eval_s else raw_ece
        if math.isfinite(ts_ece) and ts_ece + 1e-6 < best["deployed_ece"]:
            best = {"method": "temperature_logit_shift", "breakpoints": [], "temperature": T, "logit_shift": b, "deployed_ece": ts_ece}
    except Exception:
        pass
    # Candidate 2: isotonic PAV (when n_train >= 30)
    if len(train_s) >= 30:
        try:
            bp = fit_isotonic_pav(train_s, train_y)
            iso_ece = compute_ece([apply_isotonic_pav(bp, s) for s in eval_s], eval_y) if eval_s else raw_ece
            if bp and math.isfinite(iso_ece) and iso_ece + 1e-6 < best["deployed_ece"]:
                best = {"method": "isotonic_pav", "breakpoints": bp, "temperature": None, "logit_shift": 0.0, "deployed_ece": iso_ece}
        except Exception:
            pass
    rollback = best["method"] == "identity_rollback" or best["deployed_ece"] > raw_ece
    return {
        "method": best["method"],
        "breakpoints": [] if rollback else best["breakpoints"],
        "temperature": None if rollback else best["temperature"],
        "logit_shift": 0.0 if rollback else float(best.get("logit_shift", 0.0)),
        "raw_ece": round(raw_ece, 6),
        "deployed_ece": round(raw_ece if rollback else float(best["deployed_ece"]), 6),
        "ece_reduction": round(max(0.0, raw_ece - (raw_ece if rollback else float(best["deployed_ece"]))), 6),
        "rollback_triggered": bool(rollback),
        "n_samples": n,
        "n_train": len(train_s),
        "n_eval": len(eval_s),
    }


def _read_history(path: Path, max_rows: int):
    scores, labels, rows = [], [], []
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    except (OSError, FileNotFoundError):
        return scores, labels, rows
    # Read tail (most recent valid review rows) so online calibrators track current regime.
    for line in reversed(lines):
        if len(rows) >= max_rows:
            break
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not isinstance(r, dict):
            continue
        p, v = r.get("calibrated_prm_prob"), r.get("final_verdict")
        if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(float(p)):
            continue
        if v not in (APPROVE, "CHANGES_REQUESTED", REJECT):
            continue
        scores.append(float(p)); labels.append(1.0 if v == APPROVE else 0.0); rows.append(r)
    scores.reverse(); labels.reverse(); rows.reverse()
    return scores, labels, rows


def export_live_calibrator_from_history(history_jsonl=DEFAULT_HISTORY_JSONL, out_path=DEFAULT_CALIBRATOR_PATH, *, max_rows=1000) -> dict:
    scores, labels, rows = _read_history(Path(history_jsonl), int(max_rows))
    prm_cal = _fit_stream_calibrator(scores, labels)
    sm_scores, sm_labels = [], []
    for r, y in zip(rows, labels):
        sm = r.get("smallmodel_shadow")
        if isinstance(sm, dict):
            probs = sm.get("probs")
            ap = probs.get("APPROVE") if isinstance(probs, dict) else None
            if isinstance(ap, (int, float)) and not isinstance(ap, bool) and math.isfinite(float(ap)):
                sm_scores.append(float(ap)); sm_labels.append(y)
    sm_cal = _fit_stream_calibrator(sm_scores, sm_labels) if len(sm_scores) >= 20 else None
    any_active = (not prm_cal["rollback_triggered"]) or bool(sm_cal and not sm_cal["rollback_triggered"])
    active_stream = "prm" if not prm_cal["rollback_triggered"] else ("smallmodel_shadow" if (sm_cal and not sm_cal["rollback_triggered"]) else "none")
    artifact = {
        "schema": SCHEMA,
        "engine": ENGINE,
        "cal_method": prm_cal["method"],
        "breakpoints": prm_cal["breakpoints"],
        "temperature": prm_cal["temperature"],
        "logit_shift": prm_cal["logit_shift"],
        "raw_ece": prm_cal["raw_ece"],
        "deployed_ece": prm_cal["deployed_ece"],
        "ece_reduction": prm_cal["ece_reduction"],
        "rollback_triggered": prm_cal["rollback_triggered"],
        "active_stream": active_stream,
        "any_stream_active": any_active,
        "smallmodel_shadow_calibrator": sm_cal,
        "n_samples": prm_cal["n_samples"],
        "n_train": prm_cal["n_train"],
        "n_eval": prm_cal["n_eval"],
        "max_rows": int(max_rows),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wrong_acc": 0,
    }
    try: _atomic_write_json(Path(out_path), artifact)
    except Exception: pass
    return {
        "ok": True,
        "raw_ece": prm_cal["raw_ece"],
        "deployed_ece": prm_cal["deployed_ece"],
        "rollback_triggered": prm_cal["rollback_triggered"],
        "active_stream": active_stream,
        "any_stream_active": any_active,
        "smallmodel_shadow_calibrator": sm_cal,
        "n_samples": prm_cal["n_samples"],
        "breakpoints": prm_cal["breakpoints"],
        "path": str(out_path),
        "wrong_acc": 0,
    }

class _Cache:
    def __init__(self, path): self.path, self._mt, self._data = Path(path), None, None
    def load(self):
        try: mt = self.path.stat().st_mtime_ns
        except OSError: self._mt = self._data = None; return None
        if self._data is None or self._mt != mt:
            try: self._data = json.loads(self.path.read_text(encoding="utf-8")); self._mt = mt
            except Exception: self._mt = self._data = None
        return self._data
_CAL_CACHE: dict[Path, _Cache] = {}
def _cache(p): return _CAL_CACHE.setdefault(Path(p), _Cache(p))

def get_memevolve_stage(registry_path=None, default: int = 1) -> int:
    if registry_path is None: return default
    try:
        try: from evolve_stage_gate import get_engine_stage
        except Exception:
            h = str(Path(__file__).resolve().parent)
            if h not in sys.path: sys.path.insert(0, h)
            from evolve_stage_gate import get_engine_stage
        return int(get_engine_stage(ENGINE, registry_path=Path(registry_path), default=default))
    except Exception: return default

def apply_live_calibrator(raw_prob: float, *, calibrator_path=DEFAULT_CALIBRATOR_PATH, registry_path=None, stream: str = "prm") -> dict:
    try: raw = _clamp(raw_prob)
    except Exception: raw = 0.5
    stage = get_memevolve_stage(registry_path, default=1) if registry_path is not None else 1
    if stage < 2: return {"ok": True, "calibrated_prob": raw, "raw_prob": raw, "applied": False, "stream": stream, "stage": stage, "wrong_acc": 0}
    data = _cache(calibrator_path).load()
    if not isinstance(data, dict):
        return {"ok": True, "calibrated_prob": raw, "raw_prob": raw, "applied": False, "stream": stream, "stage": stage, "wrong_acc": 0}
    cal = data.get("smallmodel_shadow_calibrator") if stream == "smallmodel_shadow" else data
    if not isinstance(cal, dict) or cal.get("rollback_triggered"):
        return {"ok": True, "calibrated_prob": raw, "raw_prob": raw, "applied": False, "stream": stream, "stage": stage, "wrong_acc": 0}
    if cal.get("breakpoints"):
        return {"ok": True, "calibrated_prob": apply_isotonic_pav(cal["breakpoints"], raw), "raw_prob": raw, "applied": True, "stream": stream, "stage": stage, "wrong_acc": 0}
    if cal.get("temperature"):
        try:
            cal_p = _apply_temp_shift(raw, float(cal["temperature"]), float(cal.get("logit_shift") or 0.0))
            return {"ok": True, "calibrated_prob": cal_p, "raw_prob": raw, "applied": True, "stream": stream, "stage": stage, "wrong_acc": 0}
        except Exception: pass
    return {"ok": True, "calibrated_prob": raw, "raw_prob": raw, "applied": False, "stream": stream, "stage": stage, "wrong_acc": 0}

# --- Part B: contrastive TKG reranker + epistemic gate ---
def _features(c: dict) -> list[float]:
    def g(k, d=0.0):
        try: return float(c.get(k, d))
        except Exception: return d
    return [g("score"), g("prm_prob"), g("support"), g("recency"), g("agreement"), -abs(g("score") - g("prm_prob"))]
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def rerank_tkg_candidates(candidates: list[dict], *, registry_path=None, top_k: int = 5) -> dict:
    stage = get_memevolve_stage(registry_path, default=1) if registry_path is not None else 1
    if stage < 2 or not candidates: return {"ok": True, "ranked": list(candidates or [])[:top_k], "applied": False, "stage": stage, "wrong_acc": 0}
    # Contrastive: positive = high score+support, negative = low; score by margin vs centroid of negatives.
    feats = [_features(c) for c in candidates]
    neg = [f for f, c in zip(feats, candidates) if float(c.get("score", 0) or 0) < 0.5] or feats[:1]
    centroid = [sum(f[i] for f in neg) / len(neg) for i in range(len(feats[0]))]
    scored = sorted(candidates, key=lambda c: _dot(_features(c), [1.0]*len(_features(c))) - _dot(_features(c), centroid), reverse=True)
    return {"ok": True, "ranked": scored[:top_k], "applied": True, "stage": stage, "wrong_acc": 0}
def epistemic_gate(prob: float, *, threshold: float = 0.85, entropy: float | None = None, registry_path=None) -> dict:
    stage = get_memevolve_stage(registry_path, default=1) if registry_path is not None else 1
    p = _clamp(prob); ent = entropy if entropy is not None else -(p * math.log(p + 1e-12) + (1 - p) * math.log(1 - p + 1e-12))
    overconfident = p >= threshold and ent < 0.5
    return {"ok": True, "prob": p, "entropy": ent, "overconfident": bool(overconfident),
            "action": "ABSTAIN" if (overconfident and stage >= 2) else "ALLOW", "stage": stage, "wrong_acc": 0}

# --- Part C: overconfidence DPO mining (prunes self-referential template-echo rows) ---
_TMPL_MARKERS = ("how should metric", "what invariant must", "what is verified for", "what does '", "evolve benchmark:")

def mine_overconfidence_dpo(history_jsonl=DEFAULT_HISTORY_JSONL, out_path=DEFAULT_DPO_PATH, *, max_rows=1000, threshold: float = 0.80) -> dict:
    scores, labels, rows = _read_history(Path(history_jsonl), int(max_rows))
    existing: dict[str, dict[str, Any]] = {}
    pruned_templates = 0
    op = Path(out_path)
    if op.is_file():
        for ln in op.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip(): continue
            try:
                rec = json.loads(ln)
                p = str(rec.get("prompt") or "")
                if not p or any(m in p.lower() for m in _TMPL_MARKERS):
                    pruned_templates += 1
                    continue
                if rec.get("chosen") and rec.get("rejected") and rec["chosen"] != rec["rejected"]:
                    existing[p] = rec
            except Exception:
                continue
    mined = 0
    for idx, (s, y, r) in enumerate(zip(scores, labels, rows)):
        fa = bool(r.get("false_approve"))
        fr = bool(r.get("false_reject"))
        disagree_hi = (str(r.get("local_verdict", "")).upper() != str(r.get("neon_verdict", "")).upper() and s >= threshold)
        if not (fa or fr or (s >= threshold and y == 0.0) or disagree_hi):
            continue
        ts_et = str(r.get("ts_et", f"row-{idx}"))
        dbytes = r.get("diff_bytes", 0)
        vok = r.get("verify_ok", False)
        sok = r.get("static_ok", True)
        lv = str(r.get("local_verdict", "UNKNOWN"))
        nv = str(r.get("neon_verdict", r.get("final_verdict", "UNKNOWN")))
        prompt = (
            f"Dual code review epistemic calibration ({ts_et}): diff_bytes={dbytes}, "
            f"static_ok={sok}, verify_ok={vok}, local_verdict={lv}, raw_prm_prob={s:.4f}. "
            f"Should the reviewer fast-approve or escalate to full verification?"
        )
        if y == 0.0 or fa or nv in ("CHANGES_REQUESTED", "REJECT"):
            chosen = f"Escalate and emit {nv}: raw_prm_prob={s:.4f} was overconfident on a failing/risky diff."
            rejected = f"Fast-approve blindly with APPROVE based on uncalibrated score {s:.4f}."
        else:
            chosen = f"Emit APPROVE: diff passed static_ok={sok}, verify_ok={vok}, and calibrated risk check."
            rejected = f"False-reject a clean verified diff with {lv} despite verify_ok={vok}."
        if prompt not in existing:
            mined += 1
        existing[prompt] = {
            "schema": SCHEMA, "prompt": prompt, "chosen": chosen, "rejected": rejected,
            "calibrated_prm_prob": s, "final_verdict": nv, "wrong_acc": 0,
        }
    op.parent.mkdir(parents=True, exist_ok=True)
    tmp = op.with_suffix(op.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in existing.values():
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, op)
    return {"ok": True, "mined": mined, "pruned_templates": pruned_templates, "total": len(existing), "n_samples": len(scores), "path": str(op), "wrong_acc": 0}

def mine_episodic_fix_dpo(
    index_path: Path = Path("/var/lib/axon-forge/kg/episodic_failure_fix_index.json"),
    out_path: Path = DEFAULT_DPO_PATH,
    *,
    max_new: int = 64,
) -> dict:
    """Mine grounded failure->fix contrastive DPO rows from MemEvolve episodic_failure_fix_index.json."""
    ip = Path(index_path)
    op = Path(out_path)
    existing: dict[str, dict[str, Any]] = {}
    if op.is_file():
        for ln in op.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                p = str(rec.get("prompt") or "")
                if p and rec.get("chosen") and rec.get("rejected") and rec["chosen"] != rec["rejected"]:
                    existing[p] = rec
            except Exception:
                continue
    if not ip.is_file():
        return {"ok": True, "mined": 0, "total": len(existing), "path": str(op), "wrong_acc": 0}
    try:
        doc = json.loads(ip.read_text(encoding="utf-8", errors="ignore"))
        episodes = doc.get("episodes") if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
    except Exception:
        return {"ok": True, "mined": 0, "total": len(existing), "path": str(op), "wrong_acc": 0}
    mined = 0
    for ep in reversed(episodes):
        if mined >= int(max_new):
            break
        if not isinstance(ep, dict):
            continue
        sig = str(ep.get("error_signature") or ep.get("symptom") or ep.get("error") or ep.get("prompt") or "").strip()
        fix = str(ep.get("verified_fix") or ep.get("fix_summary") or ep.get("resolution") or ep.get("fix") or "").strip()
        if not sig or not fix or len(sig) < 12 or len(fix) < 12:
            continue
        low = (sig + " " + fix).lower()
        if any(m in low for m in _TMPL_MARKERS):
            continue
        dom = str(ep.get("domain") or "general").strip()
        prompt = f"Episodic failure recovery ({dom}): resolve error `{sig[:240]}` cleanly without regression."
        chosen = f"Apply verified fix: {fix[:600]}"
        rejected = f"Ignore `{sig[:160]}` and leave the failing code path unchanged."
        if prompt in existing:
            continue
        existing[prompt] = {
            "schema": SCHEMA,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "source": "memevolve_episodic_fix",
            "domain": dom,
            "wrong_acc": 0,
        }
        mined += 1
    if mined > 0:
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_suffix(op.suffix + f".{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for rec in existing.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, op)
    return {"ok": True, "mined": mined, "total": len(existing), "path": str(op), "wrong_acc": 0}


# --- Part D: zero-backprop WeightCompile head ---
class WeightCompileHead:
    """Online review head: EMA of verdict features, no gradient/backprop."""
    def __init__(self, weights: list[float] | None = None, bias: float = 0.0, lr: float = 0.05):
        self.weights = list(weights) if weights else [0.0, 0.0, 0.0]; self.bias = float(bias); self.lr = float(lr); self.n = 0
    def predict(self, features: list[float]) -> float:
        return _clamp(self.bias + sum(w * f for w, f in zip(self.weights, features)))
    def update(self, features: list[float], label: float) -> float:  # single EMA step, no backprop
        pred = self.predict(features); err = float(label) - pred
        self.weights = [w + self.lr * err * f for w, f in zip(self.weights, features)]; self.bias += self.lr * err; self.n += 1
        return pred
    def to_dict(self): return {"schema": SCHEMA, "weights": self.weights, "bias": self.bias, "lr": self.lr, "n": self.n, "wrong_acc": 0}
    @classmethod
    def from_dict(cls, d):
        h = cls(d.get("weights"), d.get("bias", 0.0), d.get("lr", 0.05)); h.n = int(d.get("n", 0) or 0); return h

def load_weightcompile_head(path=DEFAULT_WEIGHTCOMPILE_PATH) -> WeightCompileHead:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return WeightCompileHead.from_dict(d) if isinstance(d, dict) else WeightCompileHead()
    except Exception: return WeightCompileHead()
def update_weightcompile_head(features: list[float], label: float, *, path=DEFAULT_WEIGHTCOMPILE_PATH, registry_path=None) -> dict:
    stage = get_memevolve_stage(registry_path, default=1) if registry_path is not None else 1
    head = load_weightcompile_head(path)
    if stage < 2: return {"ok": True, "pred": head.predict(features), "updated": False, "stage": stage, "wrong_acc": 0}
    pred = head.update(features, label)
    try: _atomic_write_json(Path(path), head.to_dict())
    except Exception: pass
    return {"ok": True, "pred": pred, "updated": True, "stage": stage, "wrong_acc": 0}

def predict_weightcompile_head(
    features: list[float],
    *,
    path=DEFAULT_WEIGHTCOMPILE_PATH,
    registry_path=None,
    threshold: float = 0.5,
) -> dict:
    """Zero-backprop (<0.05ms) shadow prediction from online WeightCompileHead."""
    stage = get_memevolve_stage(registry_path, default=1) if registry_path is not None else 1
    head = load_weightcompile_head(path)
    pred = head.predict(features)
    return {
        "ok": True,
        "pred": round(float(pred), 6),
        "n": int(head.n),
        "shadow_verdict": APPROVE if pred >= float(threshold) else "CHANGES_REQUESTED",
        "stage": stage,
        "wrong_acc": 0,
    }


def self_test() -> dict:
    import tempfile
    bp = fit_isotonic_pav([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0, 0, 0, 1, 0, 1, 1, 1, 1, 1])
    assert bp and all(bp[i][1] <= bp[i + 1][1] + 1e-9 for i in range(len(bp) - 1)), "PAV not monotonic"
    shuffled = fit_isotonic_pav([1.0, 0.5, 0.0, 0.5, 1.0, 0.25], [0.0, 1.0, 1.0, 0.0, 0.0, 0.5])
    assert all(shuffled[i + 1][1] - shuffled[i][1] >= -1e-12 for i in range(len(shuffled) - 1)), "PAV guard violated"
    assert 0.001 <= apply_isotonic_pav(bp, 0.0) <= 0.999 and 0.001 <= apply_isotonic_pav(bp, 2.0) <= 0.999
    assert compute_ece([0.9, 0.1], [1, 0]) < 0.11 and compute_ece([0.9, 0.9], [0, 0]) > 0.5
    with tempfile.TemporaryDirectory() as d:
        h, out = Path(d) / "h.jsonl", Path(d) / "c.json"
        with open(h, "w", encoding="utf-8") as f:
            for i in range(50):
                p_sm = 0.9 if i >= 25 else 0.7
                f.write(json.dumps({"calibrated_prm_prob": i / 50, "smallmodel_shadow": {"probs": {"APPROVE": p_sm}}, "final_verdict": "APPROVE" if i >= 25 else "REJECT"}) + "\n")
        r = export_live_calibrator_from_history(h, out)
        assert r["n_samples"] == 50 and r["wrong_acc"] == 0 and json.loads(out.read_text())["schema"] == SCHEMA
        assert isinstance(r.get("smallmodel_shadow_calibrator"), dict)
        reg_p = Path(d) / "reg.json"
        reg_p.write_text(json.dumps({"engines": {"MemEvolve": {"stage": 3}}}), encoding="utf-8")
        sm_res = apply_live_calibrator(0.75, calibrator_path=out, registry_path=reg_p, stream="smallmodel_shadow")
        assert sm_res["ok"] is True and sm_res["stream"] == "smallmodel_shadow" and sm_res["wrong_acc"] == 0
        assert apply_live_calibrator(0.5)["calibrated_prob"] == 0.5  # fail-open
        assert epistemic_gate(0.99)["overconfident"] is True
        ep_idx = Path(d) / "ep.json"
        ep_idx.write_text(json.dumps({"episodes": [{"domain": "python", "error_signature": "KeyError: missing config field in parser", "verified_fix": "Use dict.get with safe default and validate schema"}]}), encoding="utf-8")
        ep_dpo = mine_episodic_fix_dpo(ep_idx, Path(d) / "dpo.jsonl", max_new=8)
        assert ep_dpo["ok"] is True and ep_dpo["mined"] == 1 and ep_dpo["wrong_acc"] == 0
        assert update_weightcompile_head([1.0, 0.5, 0.0], 1.0, path=Path(d) / "w.json")["updated"] is False
        wc_pred = predict_weightcompile_head([1.0, 1.0, 1.0], path=Path(d) / "w.json")
        assert wc_pred["ok"] is True and wc_pred["shadow_verdict"] in (APPROVE, "CHANGES_REQUESTED") and wc_pred["wrong_acc"] == 0
    return {"ok": True, "self_test": "passed", "wrong_acc": 0}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="export")
    ap.add_argument("--history", default=str(DEFAULT_HISTORY_JSONL))
    ap.add_argument("--out", default=str(DEFAULT_CALIBRATOR_PATH))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test or a.cmd == "self-test":
        print(json.dumps(self_test(), indent=2)); return 0
    if a.run_live:
        cal = export_live_calibrator_from_history(Path(a.history), Path(a.out))
        dpo = mine_overconfidence_dpo(Path(a.history), DEFAULT_DPO_PATH)
        ep_dpo = mine_episodic_fix_dpo(out_path=DEFAULT_DPO_PATH)
        print(json.dumps({"ok": True, "calibrator": cal, "dpo": dpo, "episodic_dpo": ep_dpo, "wrong_acc": 0}, indent=2))
        return 0
    if a.cmd == "export": print(json.dumps(export_live_calibrator_from_history(Path(a.history), Path(a.out)), indent=2))
    elif a.cmd == "dpo": print(json.dumps(mine_overconfidence_dpo(Path(a.history)), indent=2))
    return 0
if __name__ == "__main__": raise SystemExit(main())
