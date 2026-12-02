#!/usr/bin/env python3
"""#300 — Autonomous closed-loop engineering flywheel.

BENCHMARK -> DIAGNOSE -> PATCH_BRIEF -> VERIFY -> CANARY -> MERGE_READY

Joins three telemetry pillars into ranked OptimizationProposal records:
  harnessbench  micodeGapReport: micode vs fastest / cheapest passing peer
  compilebench  axon-native / axon-interp vs C / Rust hot-loop gaps
  fusen         prompt-cache misses, max_tokens truncations, missing
                upstream_model attribution, top USD burn routes

Dry-run by default: reads telemetry only, never mutates a repo, never merges.
Stdlib only.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

HARNESSBENCH_GLOB = "/home/cklaus/projects/aicoding/harnessbench/results/*.jsonl"
COMPILEBENCH_LATEST = "/home/cklaus/projects/aicoding/compilebench/results/latest"
FUSEN_ROUTING_JSONL = "/var/lib/axon-forge/telemetry/fusen_routing.jsonl"
TURNREFS_GLOB = "/root/.claude-code-router/training-data/turnrefs-*.jsonl"

AXON_REPO = "axon"
MICODE_REPO = "micode"
FUSEN_REPO = "axon-forge"

MAX_ROWS = 20000
TURNREFS_BYTE_CAP = 4 * 1024 * 1024  # per file
TURNREFS_MAX_FILES = 8

# 07:25Z..09:54Z: cere-evo judge blackout (see evo_federated_worker.py)
BLACKOUT_START = (7, 25)
BLACKOUT_END = (9, 54)

STAGES = ("BENCHMARK", "DIAGNOSE", "PATCH_BRIEF", "VERIFY", "CANARY", "MERGE_READY")
SEVERITY_WEIGHT = {"critical": 4.0, "high": 3.0, "medium": 2.0, "low": 1.0}

# USD per million tokens (input, output) — only used to rank burn routes.
PRICE_PER_MTOK = {"opus": (15.0, 75.0), "sonnet": (3.0, 15.0), "haiku": (0.8, 4.0),
                  "gemini": (1.25, 5.0)}


# ------------------------------------------------------------------------ io

def iter_jsonl(path, byte_cap=None, max_rows=MAX_ROWS):
    """Yield dict rows; tolerate junk lines, missing files and a byte cap."""
    try:
        p = Path(path)
        if not p.is_file():
            return
        consumed, n = 0, 0
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                consumed += len(line)
                if byte_cap is not None and consumed > byte_cap:
                    return
                if n >= max_rows:
                    return
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    n += 1
                    yield rec
    except OSError:
        return


def load_json(path):
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def num(rec, path):
    cur = rec
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, dict):
        cur = cur.get("median")
    return float(cur) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.fmean(vals) if vals else None


# ------------------------------------------------------------------ proposal

@dataclass
class OptimizationProposal:
    id: str
    pillar: str
    repo: str
    target_files: list
    severity: str
    estimated_gain: str
    diagnosis: str
    micode_brief: str
    verify_cmd: str
    canary_sla: dict
    auto_merge_gate: dict
    gain_score: float = 0.0
    rank: int = 0
    stage: str = "PATCH_BRIEF"
    evidence: dict = field(default_factory=dict)


def default_gate():
    return {"WrongAcc": 0, "require_wrong_acc_eq_zero": True,
            "blackout_utc": "%02d:%02d-%02d:%02d" % (*BLACKOUT_START, *BLACKOUT_END),
            "no_merge_in_blackout": True, "require_verify_pass": True,
            "require_canary_sla": True, "human_audit": True}


def default_sla(p95_regress_pct=5.0):
    return {"window_min": 30, "max_p95_latency_regress_pct": p95_regress_pct,
            "max_error_rate_pct": 1.0, "min_pass_at_1_delta_pct": 0.0, "WrongAcc": 0,
            "rollback_on_breach": True}


def make_brief(goal, files, diagnosis, verify_cmd):
    return ("GOAL: %s\nFILES: %s\nDIAGNOSIS: %s\nCONSTRAINTS: WrongAcc must stay 0; "
            "no behaviour change outside the diagnosed path; add or extend a test; "
            "do not touch live services.\nVERIFY: %s" % (goal, ", ".join(files), diagnosis, verify_cmd))


def _proposal(pid, pillar, repo, files, sev, gain, gain_score, diag, goal, verify, evidence, sla=None):
    return OptimizationProposal(
        id=pid, pillar=pillar, repo=repo, target_files=list(files), severity=sev,
        estimated_gain=gain, diagnosis=diag, micode_brief=make_brief(goal, files, diag, verify),
        verify_cmd=verify, canary_sla=sla or default_sla(), auto_merge_gate=default_gate(),
        gain_score=round(gain_score, 3), evidence=evidence)


def in_blackout(now):
    now = now.astimezone(dt.timezone.utc)
    cur = (now.hour, now.minute)
    return BLACKOUT_START <= cur <= BLACKOUT_END


# ----------------------------------------------- a) HarnessBench micodeGapReport

def harness_cells(files):
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in files:
        for rec in iter_jsonl(path):
            h = rec.get("harness")
            if not isinstance(h, str) or not h:
                continue
            c = cells[h]
            c["n"].append(1)
            ok = rec.get("status") == "success"
            c["pass"].append(1.0 if ok else 0.0)
            c["wall"].append(num(rec, "durationMs"))
            c["ttft"].append(num(rec, "ttftMs"))
            c["retry"].append(num(rec, "retryCount"))
            c["turns"].append(num(rec, "numTurns"))
            c["par"].append(num(rec, "diagnostics.maxParallelToolsInTurn"))
            c["edit_retry"].append(num(rec, "diagnostics.editRetryCount"))
            if ok:
                c["cost_pass"].append(num(rec, "costUsd"))
                tin = num(rec, "tokenUsage.inputTokens") or 0.0
                tout = num(rec, "tokenUsage.outputTokens") or 0.0
                c["tok_pass"].append(tin + tout if (tin or tout) else None)
    out = {}
    for h, c in cells.items():
        out[h] = {"runs": len(c["n"]), "pass_at_1": mean(c["pass"]),
                  "median_wall_ms": med(c["wall"]), "median_ttft_ms": med(c["ttft"]),
                  "mean_retries": mean(c["retry"]), "mean_edit_retries": mean(c["edit_retry"]),
                  "mean_turns": mean(c["turns"]), "mean_parallel_tools": mean(c["par"]),
                  "usd_per_pass": mean(c["cost_pass"]), "tokens_per_pass": mean(c["tok_pass"])}
    return out


def micode_gap_report(files=None, subject="micode", min_runs=5):
    """micode vs fastest / cheapest *passing* peer (pass@1 not worse by >5 pts)."""
    files = sorted(glob.glob(HARNESSBENCH_GLOB)) if files is None else list(files)
    cells = harness_cells(files)
    me = cells.get(subject)
    report = {"available": bool(me), "subject": subject, "peers_considered": 0, "gaps": []}
    if not me or me["runs"] < min_runs:
        report["available"] = False
        return report
    floor = (me["pass_at_1"] or 0.0) - 0.05
    peers = {h: c for h, c in cells.items()
             if h != subject and c["runs"] >= min_runs and (c["pass_at_1"] or 0.0) >= floor}
    report["peers_considered"] = len(peers)
    report["micode"] = me
    if not peers:
        return report

    def best(key, lower=True):
        cand = [(c[key], h) for h, c in peers.items() if c.get(key) is not None]
        return (min(cand) if lower else max(cand)) if cand else None

    def gap(metric, label, lower=True, min_ratio=1.15, smooth=0.0):
        mine, ref = me.get(metric), best(metric, lower)
        if mine is None or ref is None or (not ref[0] and not smooth):
            return
        # smooth=1 turns a zero-count peer (0 retries) into a finite (mine+1)/(0+1) ratio
        ratio = (mine + smooth) / (ref[0] + smooth) if lower else ref[0] / max(mine, 1e-9)
        if ratio >= min_ratio:
            report["gaps"].append({"metric": metric, "label": label, "micode": mine,
                                   "peer": ref[1], "peer_value": ref[0], "ratio": round(ratio, 3)})

    gap("median_wall_ms", "wall latency vs fastest passing peer")
    gap("median_ttft_ms", "TTFT vs fastest passing peer")
    gap("tokens_per_pass", "tokens/pass vs cheapest passing peer")
    gap("usd_per_pass", "USD/pass vs cheapest passing peer")
    gap("mean_retries", "retries/run", min_ratio=1.5, smooth=1.0)
    gap("mean_parallel_tools", "parallel tool calls per turn (less is worse)", lower=False, min_ratio=1.5)
    return report


_HB_TARGETS = {
    "median_wall_ms": (["crates/micode-agent/src/turn_loop.rs", "crates/micode-agent/src/tools/dispatch.rs"],
                       "Cut per-turn wall time: trim serial awaits, overlap tool IO, shrink prompt prefix"),
    "median_ttft_ms": (["crates/micode-agent/src/provider/stream.rs", "crates/micode-agent/src/prompt/prefix.rs"],
                       "Lower TTFT: keep prompt prefix byte-stable for cache hits, warm connection pool"),
    "tokens_per_pass": (["crates/micode-agent/src/prompt/prefix.rs", "crates/micode-agent/src/context/compact.rs"],
                        "Reduce tokens/pass: tighter tool schemas, earlier compaction, dedupe re-reads"),
    "usd_per_pass": (["crates/micode-agent/src/router.rs", "crates/micode-agent/src/context/compact.rs"],
                     "Reduce USD/pass: route easy turns to cheaper tiers, raise cache read ratio"),
    "mean_retries": (["crates/micode-agent/src/tools/edit.rs", "crates/micode-agent/src/turn_loop.rs"],
                     "Reduce retries: make edit matching tolerant and return actionable tool errors"),
    "mean_parallel_tools": (["crates/micode-agent/src/tools/dispatch.rs"],
                            "Batch independent tool calls in one turn; peers parallelise more"),
}


def harnessbench_proposals(report):
    out = []
    for g in report.get("gaps", []):
        files, goal = _HB_TARGETS.get(g["metric"], (["crates/micode-agent/src/turn_loop.rs"], g["label"]))
        ratio = g["ratio"]
        sev = "high" if ratio >= 2.0 else "medium" if ratio >= 1.4 else "low"
        diag = "micode %s=%.4g vs %s=%.4g (%.2fx gap)" % (g["metric"], g["micode"], g["peer"], g["peer_value"], ratio)
        verify = ("cd /home/cklaus/projects/aicoding/harnessbench && node orchestrator/run.js --harness micode "
                  "--tasks smoke --trials 3 --compare %s  # Pass@1 must not drop; WrongAcc==0" % g["peer"])
        gain = "-%d%% %s" % (round(100 * (1 - 1 / ratio)), g["metric"].replace("_", " "))
        out.append(_proposal("hb-%s" % g["metric"], "harnessbench", MICODE_REPO, files, sev, gain,
                             (ratio - 1) * SEVERITY_WEIGHT[sev], diag, goal, verify, g))
    return out


# ------------------------------------------------- b) CompileBench hot-loop diff

def _compile_records(latest_dir):
    d = Path(latest_dir)
    recs = []
    rd = d / "records"
    if rd.is_dir():
        for p in sorted(rd.glob("*.json")):
            rec = load_json(p)
            if isinstance(rec, dict):
                recs.append(rec)
    if not recs:
        recs = list(iter_jsonl(d / "records.jsonl"))
    if not recs:
        for p in sorted(d.glob("*.json")):
            rec = load_json(p)
            if isinstance(rec, dict) and "bench" in rec:
                recs.append(rec)
    return recs


def _rec_summary(rec):
    rt = rec.get("runtime") if isinstance(rec.get("runtime"), dict) else {}
    perf = rt.get("perf_stat") if isinstance(rt.get("perf_stat"), dict) else {}
    derived = perf.get("derived") if isinstance(perf.get("derived"), dict) else {}
    pf = rec.get("profile") if isinstance(rec.get("profile"), dict) else {}
    per_fn = pf.get("per_function") if isinstance(pf.get("per_function"), dict) else {}
    hot = [e.get("symbol") for e in (per_fn.get("self_top") or [])[:3]
           if isinstance(e, dict) and e.get("own") and e.get("symbol")]
    ph = rec.get("phases") if isinstance(rec.get("phases"), dict) else {}
    steps = []
    for s in ph.get("steps") or []:
        w = num(s, "wall_s") if isinstance(s, dict) else None
        if w is not None:
            steps.append((s.get("label", "?"), w))
    wall = num(rt, "wall_s")
    return {"wall_s": wall, "ipc": derived.get("ipc"), "l1d_miss": derived.get("l1d_miss_rate"),
            "branch_miss": derived.get("branch_miss_rate"), "cache_miss": derived.get("cache_miss_rate"),
            "tma_backend_bound_pct": num(derived, "tma_backend_bound"),
            "spill_pct": num(rec, "profile.spill_pct"), "simd_pct": num(rec, "profile.simd_pct"),
            "hot": hot, "phases": sorted(steps, key=lambda x: -x[1])}


def compilebench_gaps(latest_dir=None, subjects=("axon-native", "axon-interp"),
                      refs=("c-gcc", "c-clang", "rust"), min_ratio=1.25):
    latest_dir = latest_dir or COMPILEBENCH_LATEST
    best = collections.defaultdict(dict)  # (bench,row) -> best (lowest wall) summary
    for rec in _compile_records(latest_dir):
        bench, row = rec.get("bench"), rec.get("row")
        if not bench or not row or bench == "warmup":
            continue
        s = _rec_summary(rec)
        if s["wall_s"] is None:
            continue
        cur = best[bench].get(row)
        if cur is None or s["wall_s"] < cur["wall_s"]:
            best[bench][row] = s
    gaps = []
    for bench, rows in best.items():
        refcands = [(rows[r]["wall_s"], r) for r in refs if r in rows]
        if not refcands:
            continue
        ref_wall, ref_row = min(refcands)
        for subj in subjects:
            s = rows.get(subj)
            if not s or ref_wall <= 0:
                continue
            ratio = s["wall_s"] / ref_wall
            if ratio >= min_ratio:
                gaps.append({"bench": bench, "subject": subj, "ref": ref_row, "ratio": round(ratio, 3),
                             "subject_wall_s": s["wall_s"], "ref_wall_s": ref_wall,
                             "ipc": s["ipc"], "ref_ipc": rows[ref_row]["ipc"], "hot": s["hot"],
                             "tma_backend_bound_pct": s["tma_backend_bound_pct"],
                             "spill_pct": s["spill_pct"], "simd_pct": s["simd_pct"],
                             "l1d_miss": s["l1d_miss"], "branch_miss": s["branch_miss"],
                             "top_phase": s["phases"][0] if s["phases"] else None})
    gaps.sort(key=lambda g: -g["ratio"])
    return {"available": bool(best), "source_dir": str(latest_dir), "benches": len(best), "gaps": gaps}


def _cb_cause(g):
    if g["subject"] == "axon-interp":
        return ("interpreter dispatch overhead", ["crates/axon-core/src/interp.rs"],
                "Reduce tree-walk dispatch cost on the hot loop (cache slot lookups, avoid Value clones)")
    parts = []
    files = ["crates/axon-core/src/codegen/mod.rs"]
    if g.get("tma_backend_bound_pct") is not None and g["tma_backend_bound_pct"] > 40:
        parts.append("backend-bound %.0f%%" % g["tma_backend_bound_pct"])
    if g.get("spill_pct") is not None and g["spill_pct"] > 5:
        parts.append("spills %.0f%%" % g["spill_pct"])
    if g.get("simd_pct") is not None and g["simd_pct"] < 5:
        parts.append("no SIMD (%.0f%%)" % g["simd_pct"])
    if g.get("ipc") and g.get("ref_ipc") and g["ipc"] < 0.8 * g["ref_ipc"]:
        parts.append("IPC %.2f vs %.2f" % (g["ipc"], g["ref_ipc"]))
    if g.get("l1d_miss") is not None and g["l1d_miss"] > 0.08:
        parts.append("L1d miss %.0f%%" % (100 * g["l1d_miss"]))
        files.append("crates/axon-core/src/codegen/accum.rs")
    if not parts:
        parts.append("hot loop codegen")
    return ", ".join(parts), files, "Close the native hot-loop gap (vectorise, cut spills, hoist bounds checks)"


def compilebench_proposals(report, max_per_pillar=3):
    out = []
    for g in report.get("gaps", [])[:max_per_pillar]:
        cause, files, goal = _cb_cause(g)
        ratio = g["ratio"]
        sev = "high" if ratio >= 3.0 else "medium" if ratio >= 1.6 else "low"
        diag = "%s on '%s' is %.2fx slower than %s (%s); hot: %s" % (
            g["subject"], g["bench"], ratio, g["ref"], cause, ", ".join(g["hot"]) or "n/a")
        verify = ("cargo build -p axon-core --no-default-features --bin axon && "
                  "target/debug/axon test examples/ && "
                  "cd /home/cklaus/projects/aicoding/compilebench && python3 harness/run.py --bench %s "
                  "--lang axon --opt all  # outputs must stay byte-exact" % g["bench"])
        gain = "~%d%% faster %s on %s" % (round(100 * (1 - 1 / ratio)), g["subject"], g["bench"])
        out.append(_proposal("cb-%s-%s" % (g["subject"], g["bench"]), "compilebench", AXON_REPO, files,
                             sev, gain, (ratio - 1) * SEVERITY_WEIGHT[sev] * 0.6, diag, goal, verify, g,
                             sla=default_sla(2.0)))
    return out


# ---------------------------------------------- c) Loopgate / Fusen waste audit

def _price_for(model):
    m = (model or "").lower()
    for key, price in PRICE_PER_MTOK.items():
        if key in m:
            return price
    return None


def fusen_waste_audit(routing_jsonl=None, turnrefs_glob=None, byte_cap=TURNREFS_BYTE_CAP,
                      max_files=TURNREFS_MAX_FILES):
    routing_jsonl = routing_jsonl or FUSEN_ROUTING_JSONL
    tiers = collections.Counter()
    total = hits = 0
    dur = collections.defaultdict(list)
    for rec in iter_jsonl(routing_jsonl, byte_cap=64 * 1024 * 1024):
        total += 1
        tier = str(rec.get("tier", "unknown")).split(":")[0]
        tiers[tier] += 1
        if rec.get("cache_hit"):
            hits += 1
        d = num(rec, "duration_ms")
        if d is not None:
            dur[tier].append(d)
    frontier = sum(c for t, c in tiers.items() if t.startswith("tier_3"))

    files = sorted(glob.glob(turnrefs_glob or TURNREFS_GLOB), reverse=True)[:max_files]
    turns = truncations = missing_attr = cache_miss = cache_eligible = 0
    burn = collections.defaultdict(lambda: {"turns": 0, "usd": 0.0, "in": 0, "out": 0, "missing": 0})
    for path in files:
        for rec in iter_jsonl(path, byte_cap=byte_cap, max_rows=5000):
            turns += 1
            route = str(rec.get("route", "unknown"))
            out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
            usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
            tin, tout = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
            cread = usage.get("cache_read_input_tokens") or 0
            cmake = usage.get("cache_creation_input_tokens") or 0
            stop = str(out.get("stop_reason"))
            if stop == "max_tokens":
                truncations += 1
            model = rec.get("upstream_model")
            b = burn[route]
            b["turns"] += 1
            b["in"] += tin
            b["out"] += tout
            if not model and route not in ("anthropic-direct",):
                missing_attr += 1
                b["missing"] += 1
            elif not model and route == "anthropic-direct":
                model = (rec.get("input") or {}).get("model") if isinstance(rec.get("input"), dict) else None
            price = _price_for(model if isinstance(model, str) else out.get("model"))
            if price:
                b["usd"] += (tin * price[0] + tout * price[1]) / 1e6
            if tin and (cread or cmake or tin > 1024):
                cache_eligible += 1
                if cread == 0:
                    cache_miss += 1
    top_burn = sorted(({"route": r, **v, "usd": round(v["usd"], 4)} for r, v in burn.items()),
                      key=lambda x: -x["usd"])[:5]
    return {"available": bool(total or turns), "routing_requests": total,
            "tier_distribution": dict(tiers), "router_cache_hit_pct": round(100 * hits / total, 2) if total else None,
            "frontier_share_pct": round(100 * frontier / total, 2) if total else None,
            "turnrefs_files": len(files), "turns_sampled": turns,
            "max_tokens_truncations": truncations,
            "missing_upstream_model": missing_attr,
            "prompt_cache_miss_pct": round(100 * cache_miss / cache_eligible, 2) if cache_eligible else None,
            "cache_eligible_turns": cache_eligible, "top_burn_routes": top_burn}


def fusen_proposals(audit):
    out = []
    verify_base = "python3 -m unittest tools/forge_inkling_eval/tests_loopgate_cost_shield_v2.py tools/forge_inkling_eval/tests_fusen_router.py"
    miss = audit.get("prompt_cache_miss_pct")
    if miss is not None and miss >= 30 and audit.get("cache_eligible_turns", 0) >= 10:
        sev = "high" if miss >= 60 else "medium"
        out.append(_proposal(
            "fw-prompt-cache-miss", "fusen", FUSEN_REPO, ["tools/forge_inkling_eval/loopgate_cost_shield_v2.py"],
            sev, "~%d%% fewer uncached input tokens" % round(miss * 0.5),
            (miss / 100.0) * 4 * SEVERITY_WEIGHT[sev] / 3,
            "%.1f%% of %d cache-eligible turns had zero cache_read tokens" % (miss, audit["cache_eligible_turns"]),
            "Stabilise the prompt prefix and place cache breakpoints so repeat turns hit the cache",
            verify_base, {"prompt_cache_miss_pct": miss}))
    trunc = audit.get("max_tokens_truncations", 0)
    if trunc > 0:
        pct = 100.0 * trunc / max(audit.get("turns_sampled", 1), 1)
        sev = "high" if pct >= 2 else "medium" if pct >= 0.5 else "low"
        out.append(_proposal(
            "fw-max-tokens-truncation", "fusen", FUSEN_REPO, ["tools/forge_inkling_eval/loopgate_cost_shield_v2.py"],
            sev, "removes %d truncated (wasted) turns per sample" % trunc, pct * SEVERITY_WEIGHT[sev] / 2,
            "%d turns (%.2f%%) ended with stop_reason=max_tokens and had to be redone" % (trunc, pct),
            "Raise or adapt max_tokens when output nears the cap instead of truncating", verify_base,
            {"max_tokens_truncations": trunc}))
    miss_attr = audit.get("missing_upstream_model", 0)
    if miss_attr > 0:
        pct = 100.0 * miss_attr / max(audit.get("turns_sampled", 1), 1)
        sev = "medium" if pct >= 5 else "low"
        out.append(_proposal(
            "fw-missing-upstream-model", "fusen", FUSEN_REPO, ["tools/forge_inkling_eval/fusen_router.py"],
            sev, "exact per-model USD attribution (%d turns unattributed)" % miss_attr,
            pct * SEVERITY_WEIGHT[sev] / 4,
            "%d sampled turns (%.1f%%) on non-direct routes carry no upstream_model" % (miss_attr, pct),
            "Record upstream_model on every routed turn (propose only; fusen_router.py is owned by another track)",
            verify_base, {"missing_upstream_model": miss_attr}))
    frontier = audit.get("frontier_share_pct")
    if frontier is not None and frontier >= 25:
        sev = "high" if frontier >= 50 else "medium"
        top = (audit.get("top_burn_routes") or [{}])[0]
        out.append(_proposal(
            "fw-frontier-burn", "fusen", FUSEN_REPO, ["tools/forge_inkling_eval/loopgate_cost_shield_v2.py"],
            sev, "shift part of %.0f%% frontier traffic to local tiers" % frontier,
            (frontier / 100.0) * 5 * SEVERITY_WEIGHT[sev] / 3,
            "%.1f%% of routed requests hit tier_3 frontier; top burn route: %s ($%s)" % (
                frontier, top.get("route", "n/a"), top.get("usd", "n/a")),
            "Escalate to frontier only when the local verifier rejects; widen memo/decision tiers",
            verify_base, {"frontier_share_pct": frontier, "top_burn_route": top},
            sla=default_sla(3.0)))
    return out


# ------------------------------------------------------------- state machine

class Flywheel:
    """BENCHMARK -> DIAGNOSE -> PATCH_BRIEF -> VERIFY -> CANARY -> MERGE_READY."""

    def __init__(self, harnessbench_glob=None, compilebench_dir=None, fusen_jsonl=None,
                 turnrefs_glob=None, max_proposals=5, dry_run=True, now=None, verify_runner=None):
        self.cfg = {"hb": harnessbench_glob, "cb": compilebench_dir, "fusen": fusen_jsonl,
                    "turnrefs": turnrefs_glob}
        self.max_proposals = max_proposals
        self.dry_run = dry_run
        self.now = now or dt.datetime.now(dt.timezone.utc)
        self.verify_runner = verify_runner  # injected; never invoked in dry-run
        self.stage = "BENCHMARK"
        self.history = []
        self.data = {}
        self.proposals = []

    def _advance(self, to, note=""):
        self.history.append({"from": self.stage, "to": to, "note": note})
        self.stage = to

    def run(self):
        self.stage_benchmark()
        self.stage_diagnose()
        self.stage_patch_brief()
        self.stage_verify()
        self.stage_canary()
        self.stage_merge_ready()
        return self.report()

    def stage_benchmark(self):
        files = sorted(glob.glob(self.cfg["hb"] or HARNESSBENCH_GLOB)) if self.cfg["hb"] != "" else []
        self.data["harnessbench"] = micode_gap_report(files)
        self.data["compilebench"] = compilebench_gaps(self.cfg["cb"])
        self.data["fusen"] = fusen_waste_audit(self.cfg["fusen"], self.cfg["turnrefs"])
        self._advance("DIAGNOSE", "telemetry loaded: " + ", ".join(
            "%s=%s" % (k, "ok" if v.get("available") else "missing") for k, v in self.data.items()))

    def stage_diagnose(self):
        props = (harnessbench_proposals(self.data["harnessbench"])
                 + compilebench_proposals(self.data["compilebench"])
                 + fusen_proposals(self.data["fusen"]))
        props.sort(key=lambda p: (-p.gain_score, p.id))
        # keep the ranking fair across pillars: guarantee each pillar's best one a slot
        chosen, seen = [], set()
        for p in props:
            if p.pillar not in seen and len(chosen) < self.max_proposals:
                chosen.append(p)
                seen.add(p.pillar)
        for p in props:
            if p not in chosen and len(chosen) < self.max_proposals:
                chosen.append(p)
        chosen.sort(key=lambda p: (-p.gain_score, p.id))
        for i, p in enumerate(chosen, 1):
            p.rank = i
        self.proposals = chosen
        self._advance("PATCH_BRIEF", "%d candidate(s), kept %d" % (len(props), len(chosen)))

    def stage_patch_brief(self):
        for p in self.proposals:
            assert "WrongAcc" in p.micode_brief and p.verify_cmd, p.id
            p.stage = "PATCH_BRIEF"
        self._advance("VERIFY", "briefs ready for micode")

    def stage_verify(self):
        for p in self.proposals:
            if self.dry_run or self.verify_runner is None:
                p.stage = "VERIFY"
                p.evidence["verify"] = {"status": "planned", "ran": False}
            else:
                res = self.verify_runner(p)
                p.evidence["verify"] = {"status": "pass" if res else "fail", "ran": True}
                p.stage = "VERIFY" if res else "PATCH_BRIEF"
        self._advance("CANARY", "dry-run: verify commands planned, not executed" if self.dry_run else "verify done")

    def stage_canary(self):
        for p in self.proposals:
            p.evidence["canary"] = {"status": "planned" if self.dry_run else "pending", "sla": p.canary_sla}
            if p.stage == "VERIFY":
                p.stage = "CANARY"
        self._advance("MERGE_READY", "canary SLAs attached")

    @staticmethod
    def gate_decision(p, now, wrong_acc=None, verify_passed=False, canary_passed=False):
        """Merge-ready only if WrongAcc==0, verify+canary passed and outside blackout."""
        reasons = []
        if wrong_acc is None:
            reasons.append("WrongAcc not measured")
        elif wrong_acc != 0:
            reasons.append("WrongAcc=%s != 0" % wrong_acc)
        if not verify_passed:
            reasons.append("verify not passed")
        if not canary_passed:
            reasons.append("canary not passed")
        if in_blackout(now):
            reasons.append("inside blackout window %s" % p.auto_merge_gate["blackout_utc"])
        return {"merge_ready": not reasons, "blocked_by": reasons}

    def stage_merge_ready(self):
        for p in self.proposals:
            d = self.gate_decision(p, self.now)  # dry-run: nothing measured => never ready
            p.evidence["gate"] = d
            p.stage = "MERGE_READY" if d["merge_ready"] else p.stage
        self._advance("MERGE_READY", "dry-run: 0 proposals auto-mergeable; human audit required")

    def report(self):
        return {"generated_at": self.now.strftime("%Y-%m-%dT%H:%M:%SZ"), "dry_run": self.dry_run,
                "stages": list(STAGES), "final_stage": self.stage, "history": self.history,
                "blackout_now": in_blackout(self.now), "pillars": {k: {"available": v.get("available", False)}
                                                                    for k, v in self.data.items()},
                "proposals": [asdict(p) for p in self.proposals],
                "summary": {"harnessbench_gaps": len(self.data["harnessbench"].get("gaps", [])),
                            "compilebench_gaps": len(self.data["compilebench"].get("gaps", [])),
                            "fusen": {k: self.data["fusen"].get(k) for k in (
                                "routing_requests", "turns_sampled", "prompt_cache_miss_pct",
                                "max_tokens_truncations", "missing_upstream_model", "frontier_share_pct")}}}


def render_markdown(rep):
    lines = ["# Autonomous Flywheel Proposals (#300)",
             "_generated %s · dry_run=%s · stage path: %s_" % (
                 rep["generated_at"], rep["dry_run"], " → ".join(rep["stages"])), "",
             "Pillars: " + ", ".join("%s=%s" % (k, "ok" if v["available"] else "missing")
                                      for k, v in rep["pillars"].items()),
             "Blackout now: **%s**" % rep["blackout_now"], ""]
    if not rep["proposals"]:
        lines.append("_No proposals: no bottleneck exceeded its threshold._")
    for p in rep["proposals"]:
        lines += ["## %d. `%s` — %s (%s)" % (p["rank"], p["id"], p["pillar"], p["severity"]),
                  "- repo: `%s`; files: %s" % (p["repo"], ", ".join("`%s`" % f for f in p["target_files"])),
                  "- estimated gain: %s" % p["estimated_gain"],
                  "- diagnosis: %s" % p["diagnosis"],
                  "- verify: `%s`" % p["verify_cmd"],
                  "- canary SLA: p95 regress ≤ %s%%, WrongAcc == %s, window %s min" % (
                      p["canary_sla"]["max_p95_latency_regress_pct"], p["canary_sla"]["WrongAcc"],
                      p["canary_sla"]["window_min"]),
                  "- merge gate: WrongAcc == 0, no merge in blackout %s, human audit; gate: %s" % (
                      p["auto_merge_gate"]["blackout_utc"],
                      ", ".join(p["evidence"].get("gate", {}).get("blocked_by", [])) or "open"),
                  "", "```text", p["micode_brief"], "```", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="#300 autonomous closed-loop flywheel")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", default=True)
    ap.add_argument("--execute", dest="dry_run", action="store_false",
                    help="allow an injected verify runner (CLI has none; behaves like dry-run)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--max-proposals", type=int, default=5)
    ap.add_argument("--harnessbench-glob", default=None)
    ap.add_argument("--compilebench-dir", default=None)
    ap.add_argument("--fusen-jsonl", default=None)
    ap.add_argument("--turnrefs-glob", default=None)
    args = ap.parse_args(argv)
    rep = Flywheel(args.harnessbench_glob, args.compilebench_dir, args.fusen_jsonl,
                   args.turnrefs_glob, max(1, args.max_proposals), args.dry_run).run()
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(render_markdown(rep), encoding="utf-8")
    print("[p300] %d proposal(s); final stage %s; dry_run=%s" % (len(rep["proposals"]), rep["final_stage"], rep["dry_run"]))
    for p in rep["proposals"]:
        print("  #%d %-34s %-8s %s" % (p["rank"], p["id"], p["severity"], p["estimated_gain"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
