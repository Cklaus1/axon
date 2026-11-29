#!/usr/bin/env python3
"""ae: the authoring-eval runner (tasks/authoring-eval-spec.md AE-4, AE-5, AE-6).
python3 -B ae.py run --set-dir DIR --label L --base-bin DIR --cand-bin DIR
    [--seeds 0,1,2] [--confirm RUN_ID] [--expect-card-change] [--cand-lever ebnf|card-slice]
    [--advisory] [--pilot]
    [--generator http|oracle|empty] [--provider cere] [--model M] [--cache-dir DIR]
    [--runs-dir DIR] [--history FILE] [--prereg FILE] [--parallel N] [--until HH:MM]
python3 -B ae.py report RUN_ID [--against RUN_ID] [--runs-dir DIR] [--history FILE]
python3 -B ae.py classes RUN_ID [RUN_ID ...] [--runs-dir DIR] [--history FILE]
python3 -B ae.py check-canaries --set-dir DIR
python3 -B ae.py slice-sets --set-dir DIR --bin DIR [--parallel N]
python3 -B ae.py xlang run --set-dir DIR --label L --langs rust[,python] [--seeds 0,1,2]
    [--python-from RUN_ID] [--generator http|empty] [--model M] [--temperature T]
    [--max-tokens N] [--cache-dir DIR] [--runs-dir DIR] [--prereg FILE] [--pilot]
    [--parallel N] [--until HH:MM] [--ignore-blackout]
python3 -B ae.py xlang translate --from RUN_ID --lang rust|python --bin DIR --label L
    [--direct-from AG5_RUN_ID] [--seeds 0,1,2] [--set-dir DIR] [--generator http|oracle|empty]
    [--model M] [--temperature T] [--max-tokens N] [--cache-dir DIR] [--runs-dir DIR]
    [--prereg FILE] [--pilot] [--parallel N] [--until HH:MM] [--ignore-blackout]
python3 -B ae.py xlang report SRC_RUN [--translate RUN ...] [--direct-from RUN] [--bin DIR]
    [--runs-dir DIR]

`run` measures one binary pair on a frozen `ae` set (spec AE-4): for every
(task, trial seed) it runs genviab's arm a (`run_arm_a`, the http generator on
CERE) under the base and the candidate binary, alternating which goes first
per task, and arm c (Python, AE-6) once. The grader is genviab's (gv.py); this
file only orchestrates and aggregates. `paired_mode` is decided before the first
call from each binary's locally rendered round-0 prompts: `regrade` when every
task's prompt is byte-equal (round 0 is generated once, through the http
driver's per-run share dir, and graded under both), else `resample`.

Private (spec D8): rows, transcripts, programs and replies live under
--runs-dir (default $AE_PRIVATE/runs, AE_PRIVATE default /root/axon-ae) and
the reply cache under $AE_PRIVATE/cache; both are refused inside the public
repo. Public: one aggregate `axon-ae/1` row per run appended to
ae/history.jsonl, linked to the private rows by `rows_sha256` only.

Refused: a PREREG-ae.md that is not FROZEN (unless --pilot: a pilot/dev run,
no trend row), a manifest sha or model series other than PREREG's pins, a
--confirm of a run on another set version or series, a start inside the
01:30-08:00 CERE blackout (unless --ignore-blackout, a human override recorded
in the run's meta), a --set-dir/--runs-dir/--cache-dir in the public
repo, and (--expect-card-change) byte-equal base and candidate cards.
No trend row (the run's row is kept privately in <run>/row.json): infra > 5%,
a run cut short by its window (INCOMPLETE: 01:30 or --until), --pilot, a dry
run (oracle/empty) without an explicit --history, or a set canary found in
the content of `git ls-files`.

`--confirm RUN_ID` reruns that run's binaries on the next k seeds never used
for the set version, with the reply cache off (NH-5): a `design: confirm` row.
`report` resolves the flag (REGRESSION-UNCONFIRMED / REGRESSION / NOT
CONFIRMED / IMPROVED / NO CHANGE) from the run's row and its confirm row;
`--against` compares two runs' FT-pass and names every reply whose sha differs
(D4). `classes` ranks round-0 failure classes over runs of one set version and
prints draft opportunities stanzas; it never writes opportunities.md (AE-5).

`run --cand-lever ebnf|card-slice` (tasks/generation-levers-spec.md LV-0)
compares ONE binary pair (base and cand byte-equal) with one generation option
on the cand arm only: `ebnf` sends `axon grammar` with each request (the
driver's GENVIAB_EBNF), `card-slice` passes `--card-sections auto`. A lever run
is always `resample` (no share dir); meta and the trend row record `lever`.
`slice-sets` lists a set's `--card-sections auto` section sets as counts only
($0, no model call; LV-3's check before LV-5).
"""
import argparse
import concurrent.futures as cf
import copy
import datetime
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gv  # noqa: E402
import genviab as G  # noqa: E402

sys.path.insert(0, os.path.join(gv.CORTEX_BENCH, "headroom"))
import stats  # noqa: E402

Refused = G.Refused
PRIVATE = os.environ.get("AE_PRIVATE", "/root/axon-ae")
HISTORY = os.path.join(HERE, "ae", "history.jsonl")
CLASSES = os.path.join(HERE, "ae", "classes.json")
PREREG_AE = os.path.join(HERE, "PREREG-ae.md")
SCHEMA = "axon-ae/1"
CI_ALPHA = 0.025              # two one-sided tests at 0.025: the 95% CI (spec §3, D6)
INFRA_MAX = 0.05              # D7
DEFAULT_SEEDS = "0,1,2"
BLACKOUT = (datetime.time(1, 30), datetime.time(8, 0))
TIERS = ("T1", "T2", "T3", "TS")
DRAFTERS = {"haiku-5-5": "Haiku 5.5", "human": "human"}
BINS = ("base", "cand")
PUBLIC_ROOT_ENV = "AE_PUBLIC_ROOT"    # honoured only under GENVIAB_SELFTEST=1
CAPTURE_DRIVER = '#!/bin/sh\ncat > "$(dirname "$0")/prompt.txt"\nexit 1\n'
# genloop's always-kept `### ` sections under `--card-sections auto` (generation-levers LV-3)
ALWAYS_SECTIONS = ("file", "string", "collection", "conversion", "math", "console, time and process")


# ---------------------------------------------------------------- pins

def private_path(path, what):
    """An absolute path outside the public repo (spec D8, AE-3 contamination rule 2)."""
    p = os.path.abspath(path)
    if (os.path.realpath(p) + os.sep).startswith(os.path.realpath(gv.ROOT) + os.sep):
        raise Refused(f"{what} {p} is inside the public repo: it holds private ae data (spec D8)")
    return p


def prereg_pins(path):
    """PREREG-ae.md's state: FROZEN?, its sha256 and the `- key: \\`value\\`` pins."""
    if not os.path.exists(path):
        return {"frozen": False, "sha256": None, "set_version": None, "manifest_sha256": None,
                "series": None}
    text = open(path).read()

    def pin(key):
        m = re.search(rf"^- {key}: `([^`]+)`", text, re.M)
        return m.group(1) if m else None
    return {"frozen": re.search(r"^\*\*Status: FROZEN", text, re.M) is not None,
            "sha256": gv.sha256_file(path), "set_version": pin("set version"),
            "manifest_sha256": pin("manifest sha256"), "series": pin("model series")}


def bins_of(d):
    b = tuple(os.path.abspath(os.path.join(d, n)) for n in ("axon", "axon-intent"))
    missing = [p for p in b if not os.access(p, os.X_OK)]
    if missing:
        raise Refused(f"binary dir {d}: not executable: {missing}")
    return b


def bin_pins(bins):
    v = G.version([bins[0], "--version"]) or ""
    m = re.search(r"\(([^)]+)\)", v)
    return {"git_head": m.group(1) if m else None, "axon_sha256": gv.sha256_file(bins[0]),
            "axon_intent_sha256": gv.sha256_file(bins[1]), "card_sha256": G.card_sha256(bins)}


def round0(task, bins, card_sections=None):
    """The binary's round-0 record for `task` and its prompt's byte count,
    rendered locally: the loop runs once against a driver that saves the
    prompt and fails (no model call). `card_sections`: the arm's `card-slice`
    lever argv (generation-levers LV-0)."""
    ws = tempfile.mkdtemp(prefix="ae-prompt-")
    try:
        cap = os.path.join(ws, "capture.sh")
        with open(cap, "w") as fh:
            fh.write(CAPTURE_DRIVER)
        os.chmod(cap, 0o755)
        intent = os.path.join(ws, f"{task['id']}.intent.md")
        with open(intent, "w") as fh:
            fh.write(gv.generation_intent(task))
        tr = os.path.join(ws, "transcript.json")
        lever = ["--card-sections", card_sections] if card_sections else []
        subprocess.run([bins[1], "compile", intent, "--generate", "--generator", f"cmd:{cap}",
                        "--max-rounds", "0", "--out", os.path.join(ws, "o"), "--transcript", tr,
                        *lever],
                       cwd=ws, env=gv.intent_env(bins), capture_output=True, text=True, timeout=120)
        rounds = json.load(open(tr)).get("rounds") if os.path.exists(tr) else []
        prompt = os.path.join(ws, "prompt.txt")
        if not (rounds and rounds[0].get("prompt_sha256") and os.path.exists(prompt)):
            raise Refused(f"{task['id']}: {bins[1]} rendered no round-0 prompt")
        return rounds[0], os.path.getsize(prompt)
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def round0_prompt_sha(task, bins, card_sections=None):
    """The binary's round-0 prompt sha256 for `task` (see `round0`)."""
    return round0(task, bins, card_sections)[0]["prompt_sha256"]


def slice_sets(tasks, bins, parallel):
    """generation-levers LV-3's offline check before LV-5 ($0, no model call):
    the `--card-sections auto` section sets of `tasks` under the binary's
    SLICE_RULES, as counts only (never a task id or text): tasks per set, the
    share with exactly ALWAYS_SECTIONS, and the mean card bytes sent (the full
    card's bytes minus what slicing removed from each round-0 prompt)."""
    r = subprocess.run([bins[0], "card"], capture_output=True, timeout=60)
    if r.returncode != 0:
        raise Refused(f"`{bins[0]} card` failed")
    full_card = len(r.stdout)

    def one(t):
        rec, auto = round0(t, bins, "auto")
        if "card_sections" not in rec:
            raise Refused(f"{bins[1]} records no card_sections: it predates --card-sections")
        return tuple(rec["card_sections"]), full_card - (round0(t, bins, "full")[1] - auto)

    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        got = list(ex.map(one, tasks))
    n = len(got)
    sets = {}
    for s, _ in got:
        sets[s] = sets.get(s, 0) + 1
    always = sets.get(ALWAYS_SECTIONS, 0)
    out = [f"ae: slice-sets: {n} task(s), `--card-sections auto` of {bins[1]}; full card {full_card} B"]
    for s, k in sorted(sets.items(), key=lambda kv: (-kv[1], kv[0])):
        extra = [x for x in s if x not in ALWAYS_SECTIONS]
        missing = [x for x in ALWAYS_SECTIONS if x not in s]
        name = "always-set" + "".join(f" +{x}" for x in extra) + "".join(f" -{x}" for x in missing)
        out.append(f"- {k:4d}  {name}")
    out.append(f"- exactly the always-set: {always}/{n} ({always / n:.1%})" if n else "- no task")
    if n:
        out.append(f"- mean card bytes sent: {sum(b for _, b in got) / n:.0f} (full {full_card})")
    return "\n".join(out)


def prompt_set_sha256(shas):
    return gv.sha256_bytes("\n".join(sorted(shas.values())).encode())


def arm_lever(b, lever):
    """The genviab namespace keys one arm's lever sets (generation-levers LV-0):
    the lever applies to `cand` only; `base` runs as without one."""
    if b != "cand" or not lever:
        return {}
    return {"ebnf": {"ebnf": True}, "card-slice": {"card_sections": "auto"}}[lever]


def window_end(now, until, cere, ignore_blackout=False):
    """When the run must stop dispatching: the next 01:30 for a CERE run (and
    a refusal inside 01:30-08:00), or --until HH:MM today, whichever is first.
    ignore_blackout drops the CERE bound and refusal; --until still applies."""
    end = None
    if cere and not ignore_blackout:
        if BLACKOUT[0] <= now.time() < BLACKOUT[1]:
            raise Refused("CERE runs never start between 01:30 and 08:00 (trainloop, nightly sweep)")
        end = now.replace(hour=1, minute=30, second=0, microsecond=0)
        if end <= now:
            end += datetime.timedelta(days=1)
    if until:
        h, m = (int(x) for x in until.split(":"))
        u = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if u <= now:
            raise Refused(f"--until {until} has passed")
        end = min(end, u) if end else u
    return end


# ---------------------------------------------------------------- files

def run_paths(runs, run_id):
    d = os.path.join(runs, run_id)
    return {"dir": d, "meta": os.path.join(d, "meta.json"), "row": os.path.join(d, "row.json"),
            "rows": {b: os.path.join(d, b, "rows.jsonl") for b in BINS + ("python",)}}


def read_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def rows_digest(paths):
    """sha256 over the base, candidate and python rows files, in that order."""
    parts = []
    for b in BINS + ("python",):
        p = paths["rows"][b]
        parts.append(open(p, "rb").read() if os.path.exists(p) else b"")
    return gv.sha256_bytes(b"\0".join(parts))


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def read_history(path):
    return read_rows(path) if path else []


def append_history(path, row):
    bad = validate_row(row)
    if bad:
        raise Refused(f"the trend row does not validate against {SCHEMA}: {bad}")
    append_jsonl(path, row)


# ---------------------------------------------------------------- schema

BIN_KEYS = ("git_head", "axon_sha256", "axon_intent_sha256", "card_sha256", "prompt_set_sha256")
METRIC_KEYS = ("ft_pass", "ft_check", "ccp", "ccp_soundness", "runtime_fail", "ccp_any_round",
               "solve_at", "turns_mean", "false_acceptance", "truncated", "budget_stop", "per_tier")
NESTED = {
    "set": ("version", "manifest_sha256", "n", "drafted_by"),
    "base": BIN_KEYS, "cand": BIN_KEYS,
    "model": ("series", "requested", "served", "provider", "models_entry_sha256",
              "server_build_sha256", "temperature", "seeds", "k"),
    "paired": ("delta_ft_pass", "ci95", "p_two_sided", "n_tasks", "n_families", "delta_solve3"),
    "python": ("ft_pass", "solve3", "gap_ft", "gap_solve3", "drift_vs_last"),
    "classes": ("check", "panic", "ended"),
    "cache": ("hits", "misses", "replayed", "mismatches"),
    "cost": ("calls", "tokens_in", "tokens_out"),
}
NONE = type(None)
TOP = {"schema": str, "run_id": str, "date": str, "label": str, "design": str,
       "confirms": (str, NONE), "paired_mode": (str, NONE), "set": dict, "driver_sha256": str,
       "prereg_sha256": (str, NONE), "base": dict, "cand": dict, "model": dict, "metrics": dict,
       "paired": (dict, NONE), "flag": (str, NONE), "advisory": bool, "t1_regression": bool,
       "python": (dict, NONE), "classes": dict, "classes_delta": dict, "infra": list,
       "cache": dict, "cost": dict, "wall_s": (int, float), "rows_sha256": str, "notes": str}
# Keys a row written before them lacks (`lever`: generation-levers LV-0).
OPTIONAL = {"lever": (str, NONE)}
LEVERS = ("ebnf", "card-slice")
ENUMS = {"design": ("paired", "confirm", "bridge-model", "bridge-set"),
         "paired_mode": ("regrade", "resample", None),
         "flag": ("REGRESSION", "REGRESSION-UNCONFIRMED", "IMPROVED", "NO CHANGE", None),
         "lever": LEVERS + (None,)}


def validate_row(row):
    """Problems of a trend row against `axon-ae/1` (the spec AE-4 schema); [] when valid."""
    bad = []
    if not isinstance(row, dict):
        return ["not an object"]
    bad += [f"unknown key {k}" for k in sorted(set(row) - set(TOP) - set(OPTIONAL))]
    for k, t in list(TOP.items()) + list(OPTIONAL.items()):
        if k not in row:
            if k in TOP:
                bad.append(f"missing {k}")
        elif not isinstance(row[k], t) or (t is not bool and isinstance(row[k], bool)
                                           and bool not in (t if isinstance(t, tuple) else (t,))):
            bad.append(f"{k} has type {type(row[k]).__name__}")
    if row.get("schema") != SCHEMA:
        bad.append(f"schema is not {SCHEMA}")
    for k, allowed in ENUMS.items():
        if k in row and row[k] not in allowed:
            bad.append(f"{k} {row[k]!r} is not one of {allowed}")
    for k, keys in NESTED.items():
        if isinstance(row.get(k), dict):
            bad += [f"{k}.{x} missing" for x in keys if x not in row[k]]
    for side in BINS:
        m = (row.get("metrics") or {}).get(side)
        if not isinstance(m, dict):
            bad.append(f"metrics.{side} missing")
        else:
            bad += [f"metrics.{side}.{x} missing" for x in METRIC_KEYS if x not in m]
    if isinstance(row.get("set"), dict) and isinstance(row["set"].get("n"), dict):
        bad += [f"set.n.{t} missing" for t in TIERS if t not in row["set"]["n"]]
    if isinstance(row.get("infra"), list) and len(row["infra"]) != 2:
        bad.append("infra is not [k, n]")
    if row.get("design") == "confirm" and not row.get("confirms"):
        bad.append("a confirm row names no run")
    return bad


# ---------------------------------------------------------------- statistics

def per_task_diffs(base, cand, key):
    """{task: candidate rate - base rate} over (task, trial) pairs where neither
    row is infra (D7); a task with no such pair is left out."""
    b = {(r["id"], r["trial"]): r for r in base}
    c = {(r["id"], r["trial"]): r for r in cand}
    acc = {}
    for k in sorted(set(b) & set(c)):
        if b[k].get("infra") or c[k].get("infra") or b[k].get("tempting"):
            continue
        s = acc.setdefault(k[0], [0, 0, 0])
        s[0] += bool(c[k].get(key))
        s[1] += bool(b[k].get(key))
        s[2] += 1
    return {i: (sc - sb) / n for i, (sc, sb, n) in acc.items()}


def signflip(diffs, family_of):
    """The family-clustered sign-flip of headroom/stats.py (spec §3, D6): Δ̂,
    the 95% CI = SignFlip.ci(alpha=0.025), two-sided p = min(1, 2 min(p+, p-))."""
    if not diffs:
        return None
    sf = stats.SignFlip(stats.program_sums(diffs, family_of), seed=0)
    lo, hi = sf.ci(alpha=CI_ALPHA)
    p = min(1.0, 2 * min(sf.p(0.0, "greater"), sf.p(0.0, "less")))
    return {"delta": round(stats.delta_hat(diffs), 6), "ci95": [round(lo, 6), round(hi, 6)],
            "p_two_sided": round(p, 6), "n_tasks": len(diffs), "n_families": len(sf.S),
            "method": sf.method}


def flag_of(paired, design):
    if paired is None:
        return None
    lo, hi = paired["ci95"]
    if hi < 0:
        return "REGRESSION" if design == "confirm" else "REGRESSION-UNCONFIRMED"
    return "IMPROVED" if lo > 0 else "NO CHANGE"


def resolve_flag(row, history):
    """The report's flag (spec AE-4): rows are never rewritten, so a headline
    regression is resolved against the latest `confirm` row naming the run."""
    if row.get("design") == "confirm" or row.get("flag") != "REGRESSION-UNCONFIRMED":
        return row.get("flag")
    conf = [h for h in history if h.get("design") == "confirm" and h.get("confirms") == row["run_id"]]
    if not conf or not conf[-1].get("paired"):
        return "REGRESSION-UNCONFIRMED"
    return "REGRESSION" if conf[-1]["paired"]["ci95"][1] < 0 else "NOT CONFIRMED"


# ---------------------------------------------------------------- the trend row

def run_metrics(rows):
    m = G.metrics(rows) if rows else {}
    return {k: m.get(k) for k in METRIC_KEYS}


def cache_and_cost(rows):
    calls = sum(r.get("calls", 0) for r in rows)
    hits = sum(r.get("cache_hits", 0) for r in rows)
    return ({"hits": hits, "misses": calls - hits - sum(r.get("shared_replies", 0) for r in rows),
             "replayed": sum(r.get("replayed", 0) for r in rows),
             "mismatches": sum(r.get("replay_mismatches", 0) for r in rows)},
            {"calls": calls, "tokens_in": sum(r.get("input_tokens", 0) for r in rows),
             "tokens_out": sum(r.get("output_tokens", 0) for r in rows)})


def python_block(py, cand, history, set_version, series):
    """M5 (spec §2): arm c's FT-pass and Solve@3, and the gap FT-pass(arm c) -
    FT-pass(arm a, candidate binary); Solve@3's gap the same way round."""
    if not py:
        return None
    s = G.scored_rows(py)
    ft = G.rate(sum(bool(r["b_verified"]) for r in s), len(s))
    solve3 = G.rate(sum(bool(r["verified"]) for r in s), len(s))
    cm = G.metrics(cand) if cand else {}
    sub = lambda x, y: round(x - y, 6) if x is not None and y is not None else None
    last = [h for h in history if (h.get("set") or {}).get("version") == set_version
            and (h.get("model") or {}).get("series") == series and h.get("python")]
    return {"ft_pass": ft, "solve3": solve3, "gap_ft": sub(ft, cm.get("ft_pass")),
            "gap_solve3": sub(solve3, (cm.get("solve_at") or [None] * 4)[3]),
            "drift_vs_last": sub(ft, last[-1]["python"]["ft_pass"]) if last else None}


def build_row(meta, rows, history, wall, notes):
    base, cand, py = rows["base"], rows["cand"], rows["python"]
    family_of = {r["id"]: r.get("family") or r["id"] for r in base + cand}
    ft = signflip(per_task_diffs(base, cand, "b_verified"), family_of)
    s3 = per_task_diffs(base, cand, "verified")
    paired = None if ft is None else {
        "delta_ft_pass": ft["delta"], "ci95": ft["ci95"], "p_two_sided": ft["p_two_sided"],
        "n_tasks": ft["n_tasks"], "n_families": ft["n_families"],
        "delta_solve3": round(stats.delta_hat(s3), 6)}
    t1 = {i for i, t in ((r["id"], r.get("tier")) for r in cand) if t == "T1"}
    d1 = {i: d for i, d in per_task_diffs(base, cand, "b_verified").items() if i in t1}
    cc, bc = G.class_counts(cand), G.class_counts(base)
    allr = base + cand + py
    cache, cost = cache_and_cost(allr)
    served = sorted({m for r in allr for m in r.get("served_models") or []})
    return {
        "schema": SCHEMA, "run_id": meta["run_id"], "date": meta["started"][:10],
        "label": meta["label"], "design": meta["design"], "confirms": meta["confirms"],
        "paired_mode": meta["paired_mode"], "lever": meta.get("lever"),
        "set": meta["set"], "driver_sha256": meta["driver_sha256"],
        "prereg_sha256": meta["prereg_sha256"],
        "base": meta["bins"]["base"]["pins"], "cand": meta["bins"]["cand"]["pins"],
        "model": dict(meta["model"], served=served),
        "metrics": {"cand": run_metrics(cand), "base": run_metrics(base)},
        "paired": paired, "flag": flag_of(paired, meta["design"]), "advisory": meta["advisory"],
        "t1_regression": bool(d1) and stats.delta_hat(d1) < 0,
        "python": python_block(py, cand, history, meta["set"]["version"], meta["model"]["series"]),
        "classes": cc,
        "classes_delta": {k: {c: cc[k].get(c, 0) - bc[k].get(c, 0)
                              for c in sorted(set(cc[k]) | set(bc[k]))} for k in cc},
        "infra": [sum(bool(r.get("infra")) for r in allr), len(allr)],
        "cache": cache, "cost": cost, "wall_s": wall,
        "rows_sha256": "", "notes": "; ".join(notes)}


# ---------------------------------------------------------------- canaries

def canary_leaks(root, canaries):
    """Tracked files under `root` whose content holds one of `canaries`."""
    canaries = sorted({c for c in canaries if c})
    if not canaries:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".pat", delete=False) as fh:
        fh.write("\n".join(canaries) + "\n")
    try:
        r = subprocess.run(["git", "-C", root, "grep", "-l", "-F", "-f", fh.name],
                           capture_output=True, text=True)
    finally:
        os.unlink(fh.name)
    if r.returncode not in (0, 1):
        raise Refused(f"git grep under {root} failed: {r.stderr.strip()[:300]}")
    return r.stdout.split()


def public_root():
    if os.environ.get(G.SELFTEST_ENV) == "1" and os.environ.get(PUBLIC_ROOT_ENV):
        return os.environ[PUBLIC_ROOT_ENV]
    return gv.ROOT


def set_canaries(tasks):
    return [json.load(open(os.path.join(t["dir"], "task.json"))).get("canary") for t in tasks]


def reply_canary_hits(run_dir, canary_of, sides=BINS + ("python",)):
    """Spec AE-3 contamination rule 3: every reply of the run (the transcripts
    under <run>/<side>/s<seed>/transcripts/<id>.<arm>.json carry each round's
    answer verbatim) grepped for every set canary. A hit is a canary of a task
    other than the transcript's own: [(task, canary's task, file)]."""
    hits = []
    for b in sides:
        for dp, _, files in os.walk(os.path.join(run_dir, b)):
            if os.path.basename(dp) != "transcripts":
                continue
            for f in sorted(files):
                tid = f.rsplit(".", 2)[0]
                text = open(os.path.join(dp, f), errors="replace").read()
                hits += [(tid, other, os.path.join(dp, f)) for other, c in sorted(canary_of.items())
                         if c and other != tid and c in text]
    return hits


def contamination(run_dir, tasks, sides=BINS + ("python",)):
    """Both contamination checks of a run (spec AE-3 rules 2-3; shared by `run`
    and `xlang`): reply canary hits (written to the private canary-hits.json)
    and set canaries in tracked public files. (hits, leaks, notes)."""
    canary_of = {t["id"]: c for t, c in zip(tasks, set_canaries(tasks))}
    hits = reply_canary_hits(run_dir, canary_of, sides)
    with open(os.path.join(run_dir, "canary-hits.json"), "w") as fh:   # private: names tasks
        json.dump([{"task": h[0], "canary_of": h[1], "file": h[2]} for h in hits], fh, indent=1)
    notes = []
    if hits:
        notes.append(f"CANARY in replies: {len(hits)} reply transcript(s) hold another task's "
                     "canary (memorisation signal, spec AE-3 rule 3; canary-hits.json in the run dir)")
        print(f"ae: CANARY: {len(hits)} reply transcript(s) hold another task's canary",
              file=sys.stderr)
    return hits, canary_leaks(public_root(), set_canaries(tasks)), notes


# ---------------------------------------------------------------- run

def sub_out(run_dir, name, seed):
    out = os.path.join(run_dir, name, f"s{seed}")
    for sub in ("calls", "transcripts"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    return out


def load_run(runs, run_id, history):
    """(row, meta, paths, in_history) of a finished run."""
    paths = run_paths(runs, run_id)
    if not os.path.exists(paths["meta"]):
        raise Refused(f"no run {run_id} under {runs}")
    meta = json.load(open(paths["meta"]))
    hist = [h for h in history if h.get("run_id") == run_id]
    row = hist[-1] if hist else (json.load(open(paths["row"])) if os.path.exists(paths["row"]) else None)
    if row is None:
        raise Refused(f"run {run_id} has no row (it did not finish)")
    return row, meta, paths, bool(hist)


def used_seeds(history, runs, set_version):
    """Every seed any run on this set version used (history rows and private metas)."""
    used = set()
    for h in history:
        if (h.get("set") or {}).get("version") == set_version:
            used.update((h.get("model") or {}).get("seeds") or [])
    if os.path.isdir(runs):
        for d in os.listdir(runs):
            p = os.path.join(runs, d, "meta.json")
            if os.path.exists(p):
                m = json.load(open(p))
                if m["set"]["version"] == set_version:
                    used.update(m["model"]["seeds"])
    return used


def drafted_text(drafted_by):
    return " + ".join(DRAFTERS.get(x, x) for x in drafted_by.split("+"))


def load_ae(a):
    """The frozen-set loader shared by `run` and `xlang run` (spec AE-4;
    xlang-route XL-2): private set and runs dirs, the manifest, PREREG's
    manifest pin (else --pilot). (set_dir, runs, man_sha, tasks, pins, set_version)."""
    set_dir = private_path(a.set_dir, "--set-dir")
    runs = private_path(a.runs_dir or os.path.join(PRIVATE, "runs"), "--runs-dir")
    man, man_sha, tasks = G.load_set(None, set_dir)
    if not tasks:
        raise Refused(f"{set_dir} has no task")
    if any(t.get("set_mode") != "ae" for t in tasks):
        raise Refused(f"{set_dir} is not an ae set")
    pins = prereg_pins(a.prereg)
    if pins["frozen"]:
        if pins["manifest_sha256"] != man_sha:
            raise Refused(f"the manifest sha {man_sha[:12]} is not PREREG's "
                          f"{(pins['manifest_sha256'] or 'none')[:12]} ({a.prereg})")
    elif not a.pilot:
        raise Refused(f"{a.prereg} is not FROZEN: pass --pilot for a pilot/dev run (no trend row)")
    return set_dir, runs, man_sha, tasks, pins, pins["set_version"] if pins["frozen"] else "unfrozen"


def model_ns(a, run_dir, end, pins, cache_dir):
    """The genviab namespace of a run's model generator and its series, checked
    against PREREG's series pin (shared by `run` and `xlang run`)."""
    http = a.generator == "http"
    ns = argparse.Namespace(generator=a.generator, model=a.model, provider=a.provider, effort=None,
                            max_rounds=None, temperature=a.temperature, seed=None,
                            max_tokens=a.max_tokens, replay_seed=None, share_dir=None, arm="a",
                            cache_dir=cache_dir if http else None,
                            deadline=end.timestamp() if end else None)
    if http:
        if ns.cache_dir:
            ns.cache_dir = private_path(ns.cache_dir, "--cache-dir")
        G.resolve_model(ns)
        series = G.prepare_http(ns, run_dir)
    else:
        series = {"series": f"local:{a.generator}", "provider": None, "requested": None,
                  "models_entry_sha256": None}
        ns.model = None
    if pins["frozen"] and pins["series"] and series["series"] != pins["series"]:
        raise Refused(f"the served model series {series['series']} is not PREREG's {pins['series']}: "
                      "a new series needs a bridge-model run first (spec §3)")
    return ns, series


def model_block(ns, series, seeds):
    http = ns.generator == "http"
    return {"series": series["series"], "requested": ns.model, "served": [],
            "provider": series.get("provider"),
            "models_entry_sha256": series.get("models_entry_sha256"),
            "server_build_sha256": series.get("server_build_sha256"),
            "temperature": ns.temperature if http else None, "seeds": seeds, "k": len(seeds)}


def cmd_run(a):
    t_start = time.time()
    http = a.generator == "http"
    set_dir, runs, man_sha, tasks, pins, set_version = load_ae(a)
    hist_path = a.history or (HISTORY if http else None)
    history = read_history(hist_path or HISTORY)

    design, confirms, prior = "paired", None, None
    if a.confirm:
        prow, pmeta, _, _ = load_run(runs, a.confirm, history)
        if pmeta["set"]["version"] != set_version or pmeta["set"]["manifest_sha256"] != man_sha:
            raise Refused(f"--confirm {a.confirm} ran on set {pmeta['set']['version']} "
                          f"({pmeta['set']['manifest_sha256'][:12]}), not this one")
        prior, design, confirms = pmeta, "confirm", a.confirm
        if a.cand_lever and a.cand_lever != pmeta.get("lever"):
            raise Refused(f"--confirm {a.confirm} ran with lever {pmeta.get('lever')}, "
                          f"not --cand-lever {a.cand_lever}")
        lever = pmeta.get("lever")
        bins = {b: bins_of(pmeta["bins"][b]["dir"]) for b in BINS}
        k = len(pmeta["model"]["seeds"])
        used, seeds, s = used_seeds(history, runs, set_version), [], 0
        while len(seeds) < k:
            if s not in used:
                seeds.append(s)
            s += 1
    else:
        if not (a.base_bin and a.cand_bin):
            raise Refused("--base-bin and --cand-bin are required (or --confirm RUN_ID)")
        bins = {"base": bins_of(a.base_bin), "cand": bins_of(a.cand_bin)}
        seeds = [int(x) for x in a.seeds.split(",")]
        if len(set(seeds)) != len(seeds):
            raise Refused(f"--seeds repeats a seed: {seeds}")
        lever = a.cand_lever
    # generation-levers LV-0: a lever run isolates the lever, so both arms run
    # the same binaries (the full card is then equal by construction).
    if lever:
        if a.expect_card_change:
            raise Refused(f"--expect-card-change with --cand-lever {lever}: one binary pair, "
                          "one card (nothing was called)")
        shas = {b: (gv.sha256_file(bins[b][0]), gv.sha256_file(bins[b][1])) for b in BINS}
        if shas["base"] != shas["cand"]:
            raise Refused(f"--cand-lever {lever}: the base and candidate binaries must be "
                          "byte-equal (nothing was called)")
    # The blackout guards the real CERE route; the selftest's fake server is loopback.
    end = window_end(datetime.datetime.now(), a.until,
                     http and os.environ.get(G.SELFTEST_ENV) != "1", a.ignore_blackout)

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^A-Za-z0-9._-]+", "-", a.label)
    paths = run_paths(runs, run_id)
    os.makedirs(paths["dir"], exist_ok=False)
    ns, series = model_ns(a, paths["dir"], end, pins, None if a.confirm else a.cache_dir)
    if prior and prior["model"]["series"] != series["series"]:
        raise Refused(f"--confirm {a.confirm} ran on series {prior['model']['series']}, "
                      f"not {series['series']}")

    bp = {b: bin_pins(bins[b]) for b in BINS}
    if prior:
        for b in BINS:
            was = prior["bins"][b]["pins"]
            if (bp[b]["axon_sha256"], bp[b]["axon_intent_sha256"]) != (
                    was["axon_sha256"], was["axon_intent_sha256"]):
                raise Refused(f"--confirm {a.confirm}: the {b} binaries changed since that run")
    if a.expect_card_change and bp["base"]["card_sha256"] == bp["cand"]["card_sha256"]:
        raise Refused("--expect-card-change: the base and candidate cards are byte-equal "
                      "(no trend row; nothing was called)")
    with cf.ThreadPoolExecutor(max_workers=a.parallel) as ex:
        prompts = {b: dict(zip([t["id"] for t in tasks],
                               ex.map(lambda t, b=b: round0_prompt_sha(t, bins[b], arm_lever(b, lever)
                                                                       .get("card_sections")), tasks)))
                   for b in BINS}
    # A lever run is always resample: equal prompts would turn on the share dir,
    # which hands one (unconstrained) reply to both arms.
    paired_mode = "regrade" if prompts["base"] == prompts["cand"] and not lever else "resample"
    for b in BINS:
        bp[b]["prompt_set_sha256"] = prompt_set_sha256(prompts[b])
    labels = [h["label"] for h in history if (h.get("set") or {}).get("version") == set_version
              and h.get("design") == "paired" and not h["label"].startswith("weekly-")]
    first3 = list(dict.fromkeys(labels))[:3]
    advisory = bool(a.advisory or a.label.startswith("weekly-")
                    or len(first3) < 3 or a.label in first3)
    drafted = sorted({json.load(open(os.path.join(t["dir"], "task.json")))["drafted_by"]
                      for t in tasks})
    meta = {
        "run_id": run_id, "label": a.label, "design": design, "confirms": confirms,
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "window_end": end.isoformat(timespec="minutes") if end else None,
        "blackout_ignored": bool(a.ignore_blackout),
        "set_dir": set_dir, "pilot": bool(a.pilot), "advisory": advisory,
        "set": {"version": set_version, "manifest_sha256": man_sha,
                "n": {t: sum(1 for x in tasks if x.get("tier") == t) for t in TIERS},
                "drafted_by": "+".join(drafted)},
        "prereg_sha256": pins["sha256"], "driver_sha256": gv.sha256_file(G.driver_for(ns)),
        "generator": a.generator, "paired_mode": paired_mode, "lever": lever,
        "model": model_block(ns, series, seeds),
        "max_tokens": ns.max_tokens if http else None, "cache": bool(ns.cache_dir),
        "replay_seed": ns.replay_seed,
        "bins": {b: {"dir": os.path.dirname(bins[b][0]), "pins": bp[b]} for b in BINS},
        "round0_prompts": prompts,
    }
    with open(paths["meta"], "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"ae: run {run_id}: {len(tasks)} task(s) x seeds {seeds}, {paired_mode}, "
          f"{a.generator} {series['series']}", file=sys.stderr, flush=True)

    incomplete = threading.Event()
    share = os.path.join(paths["dir"], "share") if http and paired_mode == "regrade" else None

    def unit(u):
        i, t, s = u
        if incomplete.is_set() or (end and datetime.datetime.now() >= end):
            incomplete.set()
            return
        order = BINS if i % 2 == 0 else BINS[::-1]     # alternate which binary goes first
        for b in order:
            x = copy.copy(ns)
            x.seed, x.arm, x.share_dir, x.lever = s, "a", share, lever
            vars(x).update(arm_lever(b, lever))
            row = G.task_row(x, t, sub_out(paths["dir"], b, s), meta["set"]["version"], bins[b])
            row.update(trial=s, seed=s, bin=b)
            append_jsonl(paths["rows"][b], row)
        x = copy.copy(ns)
        x.seed, x.arm = s, "c"
        row = G.task_row(x, t, sub_out(paths["dir"], "python", s), meta["set"]["version"])
        row.update(trial=s, seed=s, bin="python")
        append_jsonl(paths["rows"]["python"], row)
        print(f"  {t['id']} s{s} done", file=sys.stderr, flush=True)

    units = [(i, t, s) for s in seeds for i, t in enumerate(tasks)]
    with cf.ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(unit, units))
    # The driver makes no request past `end` (GENVIAB_DEADLINE); a unit still
    # grading then is late too: a run not done by the window's end is INCOMPLETE.
    if end and datetime.datetime.now() >= end:
        incomplete.set()
    rows = {b: read_rows(p) for b, p in paths["rows"].items()}
    notes = []
    if a.pilot:
        notes.append("pilot: PREREG-ae.md not frozen")
    if os.path.exists(os.path.join(paths["dir"], "run-state", "cache-disabled")):
        notes.append("D4 violated: a cache replay mismatched; the cache was off for the rest of the run")
    _, leaks, cnotes = contamination(paths["dir"], tasks)
    notes += cnotes
    row = build_row(meta, rows, history, round(time.time() - t_start, 1), notes)
    row["rows_sha256"] = rows_digest(paths)
    why_not = []
    if incomplete.is_set():
        why_not.append(f"INCOMPLETE: the window ended at {meta['window_end']}")
    k, n = row["infra"]
    if n and k / n > INFRA_MAX:
        why_not.append(f"INVALID: infra {k}/{n} > 5%")
    if a.pilot:
        why_not.append("pilot run")
    if not hist_path:
        why_not.append(f"dry run ({a.generator}) without --history")
    if leaks:
        why_not.append(f"CANARY under git ls-files: {leaks[:5]}")
    if why_not:
        row["notes"] = "; ".join(notes + ["no trend row: " + "; ".join(why_not)])
    with open(paths["row"], "w") as fh:
        json.dump(row, fh, indent=1)
    if not why_not:
        append_history(hist_path, row)
    print(report(run_id, runs, hist_path or HISTORY))
    if why_not:
        print("ae: no trend row: " + "; ".join(why_not), file=sys.stderr)
        return 1 if leaks or incomplete.is_set() or (n and k / n > INFRA_MAX) else 0
    return 0


# ---------------------------------------------------------------- xlang run (xlang-route XL-2)
# The source-language arms over the frozen set: arm r (Rust) and, fresh or
# reused from a prior run with a proof, arm c (Python). No trend row: the
# result lives in the private run dir only.

XL_SCHEMA = "axon-xlang/1"
XL_ARM = {"rust": "r", "python": "c"}


def xl_langs(text):
    """--langs: `rust` or `rust,python` (spec XL-2)."""
    langs = text.split(",")
    if langs not in (["rust"], ["rust", "python"]):
        raise Refused(f"--langs {text!r}: rust or rust,python")
    return langs


def xl_rows_path(run_dir, lang, seed):
    return os.path.join(run_dir, lang, f"s{seed}", "rows.jsonl")


def source_python_lines(run_dir, seed):
    """A run's Python rows of one seed, as raw lines: an xlang run's
    python/s<seed>/rows.jsonl, else an `ae run`'s python/rows.jsonl filtered to the seed."""
    p = xl_rows_path(run_dir, "python", seed)
    if os.path.exists(p):
        return [l for l in open(p) if l.strip()]
    p = os.path.join(run_dir, "python", "rows.jsonl")
    if not os.path.exists(p):
        return []
    return [l for l in open(p) if l.strip() and json.loads(l).get("seed") == seed]


def python_unit_proof(t, s, row, src_dir):
    """Proofs (1) and (2) of --python-from for one unit (spec XL-2, XLA-07):
    every call's prompt_sha256 equals this harness's prompt re-rendered from
    the transcript, and a local regrade reproduces b_verified, accepted and
    verified. The mismatch named, else None."""
    unit = f"unit {t['id']} s{s}"
    d = os.path.join(src_dir, "python", f"s{s}")
    tp = os.path.join(d, "transcripts", f"{t['id']}.c.json")
    if not os.path.exists(tp):
        return f"{unit}: no transcript"
    rounds = json.load(open(tp))["rounds"]
    base = G.python_prompt(t)
    want, prompt = [], base
    for rd in rounds:
        want.append(gv.sha256_bytes(prompt.encode()))
        if "source" in rd and "feedback" in rd:
            prompt = G.repair_prompt(base, "python", rd["source"], rd["feedback"])
    got = [c.get("prompt_sha256") for c in G.call_rows(os.path.join(d, "calls", f"{t['id']}.jsonl"))]
    cands = [rd for rd in rounds if "source" in rd]
    if not len(cands) <= len(got) <= len(rounds) or got != want[:len(got)]:
        return (f"{unit}: prompt_sha256 of its calls is not this harness's prompt re-rendered "
                "from the transcript")
    r0 = cands[0] if cands and cands[0]["round"] == 0 else None
    last = cands[-1] if cands else None
    b_ver = bool(r0) and gv.grade_python(t, r0["source"])["passed"] and not r0.get("truncated")
    acc = bool(last) and gv.grade_python(t, last["source"], ("visible",))["passed"]
    ver = acc and gv.grade_python(t, last["source"])["passed"] and not last.get("truncated")
    for f, v in (("b_verified", b_ver), ("accepted", acc), ("verified", ver)):
        if bool(row.get(f)) != v:
            return f"{unit}: {f} is {row.get(f)} in that run, a local regrade gives {v}"
    return None


def python_reuse(rid, runs, tasks, seeds, man_sha, model, max_tokens, parallel):
    """--python-from RUN_ID (spec XL-2, XLA-07): that run's meta, when (0) its
    manifest, series shas, seeds, temperature, max_tokens and requested model
    equal this run's and (1)-(2) hold for every unit; else refused, naming the
    first mismatch. No model call."""
    src = os.path.join(runs, rid)
    mp = os.path.join(src, "meta.json")
    if "/" in rid or not os.path.exists(mp):
        raise Refused(f"--python-from {rid}: no such run under {runs}")
    m = json.load(open(mp))
    pairs = [("manifest_sha256", m["set"]["manifest_sha256"], man_sha)]
    pairs += [(k, m["model"].get(k), model[k]) for k in
              ("models_entry_sha256", "server_build_sha256", "seeds", "temperature", "requested")]
    pairs.append(("max_tokens", m.get("max_tokens"), max_tokens))
    for f, was, now in pairs:
        if was != now:
            raise Refused(f"--python-from {rid}: {f} differs (that run {was!r}, this run {now!r}); "
                          "rerun with --langs rust,python")
    units = []
    for s in seeds:
        by_id = {}
        for l in source_python_lines(src, s):
            r = json.loads(l)
            by_id.setdefault(r["id"], []).append(r)
        for t in tasks:
            got = by_id.get(t["id"], [])
            if len(got) != 1:
                raise Refused(f"--python-from {rid}: unit {t['id']} s{s} has {len(got)} Python rows, not 1")
            units.append((t, s, got[0]))
    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        why = list(ex.map(lambda u: python_unit_proof(*u, src), units))
    bad = next((w for w in why if w), None)
    if bad:
        raise Refused(f"--python-from {rid}: {bad}; rerun with --langs rust,python")
    return m


def copy_python(rid, runs, run_dir, seeds):
    """The reused Python rows (verbatim), transcripts and call logs, per seed."""
    for s in seeds:
        src = os.path.join(runs, rid, "python", f"s{s}")
        dst = sub_out(run_dir, "python", s)
        for sub in ("calls", "transcripts"):
            shutil.copytree(os.path.join(src, sub), os.path.join(dst, sub), dirs_exist_ok=True)
        with open(xl_rows_path(run_dir, "python", s), "w") as fh:
            fh.write("".join(source_python_lines(os.path.join(runs, rid), s)))


def lang_block(rows):
    """One language's aggregates (spec XL-2): ft_pass = b_verified, solve3 =
    verified, over scored rows; infra [k, n] over every row."""
    s = G.scored_rows(rows)
    rate = lambda key: G.rate(sum(bool(r.get(key)) for r in s), len(s))
    return {"n": len(s), "ft_pass": rate("b_verified"), "solve3": rate("verified"),
            "accepted": rate("accepted"), "false_acceptance": rate("false_acceptance"),
            "compile_timeouts": sum(r.get("compile_timeouts", 0) for r in rows),
            "infra": [sum(bool(r.get("infra")) for r in rows), len(rows)]}


def xl_summary(row):
    """stdout: aggregates only (no task id)."""
    out = [f"ae xlang: run {row['run_id']} ({', '.join(row['langs'])}), "
           f"infra {row['infra'][0]}/{row['infra'][1]}{', VOID' if row['void'] else ''}"]
    for lang, b in row["per_lang"].items():
        out.append(f"- {lang}: n {b['n']}, FT-pass {fmt(b['ft_pass'])}, Solve@3 {fmt(b['solve3'])}, "
                   f"accepted {fmt(b['accepted'])}, false acceptance {fmt(b['false_acceptance'])}, "
                   f"compile timeouts {b['compile_timeouts']}")
    if row["python"]:
        out.append(f"- python reused from {row['python']['reused_from']}")
    if row["notes"]:
        out.append(f"- notes: {row['notes']}")
    return "\n".join(out)


def cmd_xlang_run(a):
    t_start = time.time()
    langs = xl_langs(a.langs)
    if a.generator == "oracle":
        raise Refused("arm r has no oracle: xlang run takes --generator http or empty")
    if a.python_from and "python" in langs:
        raise Refused("--python-from with --langs rust,python: Python is reused or fresh, not both")
    http = a.generator == "http"
    set_dir, runs, man_sha, tasks, pins, set_version = load_ae(a)
    seeds = [int(x) for x in a.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        raise Refused(f"--seeds repeats a seed: {seeds}")
    rust = G.rust_meta()
    end = window_end(datetime.datetime.now(), a.until,
                     http and os.environ.get(G.SELFTEST_ENV) != "1", a.ignore_blackout)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^A-Za-z0-9._-]+", "-", a.label)
    run_dir = os.path.join(runs, run_id)
    os.makedirs(run_dir, exist_ok=False)
    try:
        ns, series = model_ns(a, run_dir, end, pins, a.cache_dir)
        model = model_block(ns, series, seeds)
        max_tokens = ns.max_tokens if http else None
        reused = None
        if a.python_from:
            src = python_reuse(a.python_from, runs, tasks, seeds, man_sha, model, max_tokens, a.parallel)
            # Driver shas are recorded, not compared (lv/int changed http-program.py).
            reused = {"reused_from": a.python_from, "driver_sha256": src.get("driver_sha256")}
    except Refused:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    all_langs = langs + (["python"] if reused else [])
    prompts = {lang: {t["id"]: gv.sha256_bytes(G.src_prompt(t, lang).encode()) for t in tasks}
               for lang in all_langs}
    drafted = sorted({json.load(open(os.path.join(t["dir"], "task.json")))["drafted_by"]
                      for t in tasks})
    meta = {
        "run_id": run_id, "kind": "xlang-run", "label": a.label,
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "window_end": end.isoformat(timespec="minutes") if end else None,
        "blackout_ignored": bool(a.ignore_blackout), "set_dir": set_dir, "pilot": bool(a.pilot),
        "set": {"version": set_version, "manifest_sha256": man_sha,
                "n": {t: sum(1 for x in tasks if x.get("tier") == t) for t in TIERS},
                "drafted_by": "+".join(drafted)},
        "prereg_sha256": pins["sha256"], "driver_sha256": gv.sha256_file(G.driver_for(ns)),
        "generator": a.generator, "langs": all_langs, "model": model, "max_tokens": max_tokens,
        "cache": bool(ns.cache_dir), "replay_seed": ns.replay_seed,
        "RUSTC": rust["rustc"], "rust_pin": rust,
        "prompt_set_sha256": {lang: prompt_set_sha256(prompts[lang]) for lang in all_langs},
        "round0_prompts": prompts, "python": reused,
    }
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if reused:
        copy_python(a.python_from, runs, run_dir, seeds)
    print(f"ae: xlang run {run_id}: {len(tasks)} task(s) x seeds {seeds}, fresh {langs}, "
          f"{a.generator} {series['series']}", file=sys.stderr, flush=True)

    incomplete, stopped = threading.Event(), []

    def unit(u):
        t, s = u
        if incomplete.is_set() or (end and datetime.datetime.now() >= end):
            incomplete.set()
            return
        for lang in langs:
            x = copy.copy(ns)
            x.seed, x.arm = s, XL_ARM[lang]
            row = G.task_row(x, t, sub_out(run_dir, lang, s), set_version)
            row.update(trial=s, seed=s, bin=lang)
            append_jsonl(xl_rows_path(run_dir, lang, s), row)
        print(f"  {t['id']} s{s} done", file=sys.stderr, flush=True)

    for s in seeds:
        # XL-0 item 6: the toolchain pin is checked before each seed; a changed
        # or uninstalled toolchain gives no rows for that seed on.
        try:
            same = G.rust_meta()["sha256"] == rust["sha256"]
        except Refused:
            same = False
        if not same:
            stopped.append(f"INCOMPLETE: rust_pin changed before seed {s}")
            break
        with cf.ThreadPoolExecutor(max_workers=a.parallel) as ex:
            list(ex.map(unit, [(t, s) for t in tasks]))
        if incomplete.is_set():
            break
    if end and datetime.datetime.now() >= end:
        incomplete.set()
    files = [xl_rows_path(run_dir, lang, s) for lang in all_langs for s in seeds]
    rows = {lang: [r for s in seeds for r in read_rows(xl_rows_path(run_dir, lang, s))]
            for lang in all_langs}
    notes = ["pilot: PREREG-ae.md not frozen"] if a.pilot else []
    allr = [r for lang in all_langs for r in rows[lang]]
    k, n = sum(bool(r.get("infra")) for r in allr), len(allr)
    more, void = xl_verdict(run_dir, tasks, tuple(all_langs), k, n, incomplete.is_set(),
                            meta["window_end"], stopped)
    notes += more
    served = sorted({m for r in allr for m in r.get("served_models") or []})
    row = {"schema": XL_SCHEMA, "run_id": run_id, "label": a.label, "date": meta["started"][:10],
           "langs": all_langs, "set": meta["set"], "model": dict(model, served=served),
           "python": reused, "per_lang": {lang: lang_block(rows[lang]) for lang in all_langs},
           "cost": {lang: cache_and_cost(rows[lang])[1] for lang in all_langs},
           "cache": cache_and_cost(allr)[0], "infra": [k, n],
           "wall_s": round(time.time() - t_start, 1),
           "rows_sha256": gv.sha256_bytes(b"\0".join(
               open(p, "rb").read() if os.path.exists(p) else b"" for p in files)),
           "void": bool(void), "notes": "; ".join(notes + (["VOID: " + "; ".join(void)] if void else []))}
    with open(os.path.join(run_dir, "row.json"), "w") as fh:
        json.dump(row, fh, indent=1)
    print(xl_summary(row))
    return 1 if void else 0


# ---------------------------------------------------------------- xlang translate (xlang-route XL-4)
# Every (task, seed) unit of an `xlang run`: an accepted source goes to arm a
# on --bin with `--reference-program`; the direct baseline D (card 4, no
# reference) runs fresh in the same run or is reused from an AG-5 run with a
# proof. No trend row.

XLT_SCHEMA = "axon-xlang-translate/1"
# Card 4's sha256 (crates/axon-core/card-versions.txt, line 4): the card D was measured on.
CARD4_SHA256 = "b17f46c270de5568f4b33a5b042f4d32348d477369f44b78685d09d2b79078f2"
# `axon-intent compile --reference-program`'s size cap (genloop.rs, XL-3): an
# accepted source over it is the route's failure, never sent (XLI-2).
REFERENCE_CAP_BYTES = 32768


def source_accepted(row):
    """The translation's input (spec XL-4): the source passed its visible
    examples within its own loop and its last round was not truncated."""
    return bool(row.get("accepted")) and row.get("rounds", 0) - 1 not in (row.get("truncated_rounds") or [])


def xl_source(runs, rid, lang, tasks, seeds, man_sha):
    """`--from RUN_ID`: a finished, unvoided `xlang run` on this set with `lang`
    rows, one per (task, seed). (meta, seeds, {(id, seed): row})."""
    d = os.path.join(runs, rid)
    if "/" in rid or not os.path.exists(os.path.join(d, "meta.json")):
        raise Refused(f"--from {rid}: no such run under {runs}")
    m = json.load(open(os.path.join(d, "meta.json")))
    if m.get("kind") != "xlang-run" or lang not in m.get("langs", []):
        raise Refused(f"--from {rid}: not an `xlang run` with {lang} rows")
    if m["set"]["manifest_sha256"] != man_sha:
        raise Refused(f"--from {rid}: ran on manifest {m['set']['manifest_sha256'][:12]}, not this set's")
    row = json.load(open(os.path.join(d, "row.json"))) if os.path.exists(os.path.join(d, "row.json")) else None
    if row is None or row.get("void"):
        raise Refused(f"--from {rid}: the run did not finish or is VOID")
    seeds = m["model"]["seeds"] if seeds is None else seeds
    if not set(seeds) <= set(m["model"]["seeds"]):
        raise Refused(f"--from {rid}: seeds {seeds} are not all among its seeds {m['model']['seeds']}")
    units = {}
    for s in seeds:
        for r in read_rows(xl_rows_path(d, lang, s)):
            units.setdefault((r["id"], s), []).append(r)
    for t in tasks:
        for s in seeds:
            if len(units.get((t["id"], s), [])) != 1:
                raise Refused(f"--from {rid}: unit {t['id']} s{s} has "
                              f"{len(units.get((t['id'], s), []))} {lang} rows, not 1")
    return m, seeds, {k: v[0] for k, v in units.items()}


def direct_reuse(rid, runs, tasks, seeds, man_sha, model, max_tokens, bins, bp, parallel):
    """--direct-from AG5_RUN_ID (spec XL-4, XLA-08): that run's `cand` rows are
    D when (0) manifest, series, seeds, temperature and max_tokens equal this
    run's and it ran no lever, (1) --bin's card and plain round-0 prompt set are
    its cand's, and (2) a regrade of every accepted cand program on --bin
    reproduces `grade.passed` and `verified`. Else refused, naming the first
    mismatch. (meta, {(id, seed): raw row line})."""
    d = os.path.join(runs, rid)
    if "/" in rid or not os.path.exists(os.path.join(d, "meta.json")):
        raise Refused(f"--direct-from {rid}: no such run under {runs}")
    m = json.load(open(os.path.join(d, "meta.json")))
    cand = m["bins"]["cand"]["pins"]
    pairs = [("manifest_sha256", m["set"]["manifest_sha256"], man_sha)]
    pairs += [(k, m["model"].get(k), model[k]) for k in
              ("models_entry_sha256", "server_build_sha256", "seeds", "temperature")]
    pairs += [("max_tokens", m.get("max_tokens"), max_tokens), ("lever", m.get("lever"), None),
              ("card_sha256", cand["card_sha256"], bp["card_sha256"]),
              ("prompt_set_sha256", cand.get("prompt_set_sha256"), bp["prompt_set_sha256"])]
    for f, was, now in pairs:
        if was != now:
            raise Refused(f"--direct-from {rid}: {f} differs (that run {was!r}, this run {now!r}); "
                          "rerun without --direct-from (D fresh in the same run)")
    lines = {}
    p = os.path.join(d, "cand", "rows.jsonl")
    for l in (open(p) if os.path.exists(p) else []):
        if l.strip():
            r = json.loads(l)
            if r.get("seed") in seeds:
                lines.setdefault((r["id"], r["seed"]), []).append(l if l.endswith("\n") else l + "\n")
    units = []
    for t in tasks:
        for s in seeds:
            got = lines.get((t["id"], s), [])
            if len(got) != 1:
                raise Refused(f"--direct-from {rid}: unit {t['id']} s{s} has {len(got)} cand rows, not 1")
            units.append((t, s, json.loads(got[0])))

    def proof(u):
        t, s, r = u
        if not r.get("accepted"):
            return None
        unit = f"unit {t['id']} s{s}"
        prog = os.path.join(d, "cand", f"s{s}", "programs", f"{t['id']}.ax")
        if not os.path.exists(prog):
            return f"{unit}: its accepted program is missing"
        passed = gv.grade_axon(t, open(prog).read(), bins=bins)["passed"]
        if passed != bool((r.get("grade") or {}).get("passed")):
            return f"{unit}: a regrade on --bin gives passed={passed}, the row's grade says otherwise"
        want = passed and r.get("rounds", 0) - 1 not in (r.get("truncated_rounds") or [])
        if bool(r.get("verified")) != want:
            return (f"{unit}: verified is {r.get('verified')}, the regrade and its truncated "
                    f"rounds give {want}")
        return None

    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        bad = next((w for w in ex.map(proof, units) if w), None)
    if bad:
        raise Refused(f"--direct-from {rid}: {bad}; rerun without --direct-from")
    return m, {k: v[0] for k, v in lines.items()}


def xl_verdict(run_dir, tasks, sides, k, n, incomplete, window_end_, stopped=()):
    """The run's notes and VOID reasons, shared by `xlang run` and `xlang
    translate`: cache D4, contamination (spec AE-3 rules 2-3), the window, and
    infra k/n over INFRA_MAX."""
    notes = []
    if os.path.exists(os.path.join(run_dir, "run-state", "cache-disabled")):
        notes.append("D4 violated: a cache replay mismatched; the cache was off for the rest of the run")
    hits, leaks, cnotes = contamination(run_dir, tasks, sides)
    notes += cnotes
    void = list(stopped)
    if incomplete:
        void.append(f"INCOMPLETE: the window ended at {window_end_}")
    if n and k / n > INFRA_MAX:
        void.append(f"INVALID: infra {k}/{n} > 5%")
    if hits:
        void.append(f"INVALID: CANARY in {len(hits)} reply transcript(s)")
    if leaks:
        void.append(f"CANARY under git ls-files: {leaks[:5]}")
    return notes, void


def xl_set_dir(a):
    """`xlang translate` without --set-dir: the source run's set."""
    if a.set_dir:
        return
    runs = private_path(a.runs_dir or os.path.join(PRIVATE, "runs"), "--runs-dir")
    mp = os.path.join(runs, a.from_run, "meta.json")
    if "/" in a.from_run or not os.path.exists(mp):
        raise Refused(f"--from {a.from_run}: no such run under {runs}")
    a.set_dir = json.load(open(mp))["set_dir"]


def cmd_xlang_translate(a):
    t_start = time.time()
    http = a.generator == "http"
    xl_set_dir(a)
    set_dir, runs, man_sha, tasks, pins, set_version = load_ae(a)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    if seeds and len(set(seeds)) != len(seeds):
        raise Refused(f"--seeds repeats a seed: {seeds}")
    smeta, seeds, src_rows = xl_source(runs, a.from_run, a.lang, tasks, seeds, man_sha)
    if a.lang == "rust" and smeta["rust_pin"]["sha256"] != G.rust_meta()["sha256"]:
        # The pin is what makes the source run's rust rows comparable (XL-0 item 6, XLI-3).
        raise Refused(f"--from {a.from_run}: its rust_pin {smeta['rust_pin']['sha256'][:12]} is not "
                      f"this toolchain's {G.rust_meta()['sha256'][:12]}")
    bins = bins_of(a.bin)
    bp = bin_pins(bins)
    if bp["card_sha256"] != CARD4_SHA256:
        raise Refused(f"--bin {a.bin}: its card sha256 {str(bp['card_sha256'])[:16]} is not card 4's "
                      f"{CARD4_SHA256[:16]}")
    end = window_end(datetime.datetime.now(), a.until,
                     http and os.environ.get(G.SELFTEST_ENV) != "1", a.ignore_blackout)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^A-Za-z0-9._-]+", "-", a.label)
    run_dir = os.path.join(runs, run_id)
    os.makedirs(run_dir, exist_ok=False)
    try:
        ns, series = model_ns(a, run_dir, end, pins, a.cache_dir)
        model = model_block(ns, series, seeds)
        max_tokens = ns.max_tokens if http else None
        with cf.ThreadPoolExecutor(max_workers=a.parallel) as ex:
            prompts = dict(zip([t["id"] for t in tasks], ex.map(lambda t: round0_prompt_sha(t, bins), tasks)))
        bp["prompt_set_sha256"] = prompt_set_sha256(prompts)
        direct, d_lines = None, None
        if a.direct_from:
            dmeta, d_lines = direct_reuse(a.direct_from, runs, tasks, seeds, man_sha, model, max_tokens,
                                          bins, bp, a.parallel)
            # Driver shas are recorded, not compared (lv/int changed http-program.py).
            direct = {"reused_from": a.direct_from, "driver_sha256": dmeta.get("driver_sha256")}
    except Refused:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    meta = {
        "run_id": run_id, "kind": "xlang-translate", "label": a.label, "from": a.from_run,
        "lang": a.lang, "source_model": smeta["model"],
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "window_end": end.isoformat(timespec="minutes") if end else None,
        "blackout_ignored": bool(a.ignore_blackout), "set_dir": set_dir, "pilot": bool(a.pilot),
        "set": smeta["set"], "prereg_sha256": pins["sha256"],
        "driver_sha256": gv.sha256_file(G.driver_for(ns)), "generator": a.generator,
        "model": model, "max_tokens": max_tokens, "cache": bool(ns.cache_dir),
        "replay_seed": ns.replay_seed, "bin": {"dir": os.path.dirname(bins[0]), "pins": bp},
        "round0_prompts": prompts, "direct": direct,
    }
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if d_lines is not None:
        for s in seeds:
            os.makedirs(os.path.join(run_dir, "direct", f"s{s}"), exist_ok=True)
            with open(xl_rows_path(run_dir, "direct", s), "w") as fh:
                fh.write("".join(d_lines[(t["id"], s)] for t in tasks))
    print(f"ae: xlang translate {run_id}: {len(tasks)} task(s) x seeds {seeds}, {a.lang} -> Axon, D "
          f"{'reused' if direct else 'fresh'}, {a.generator} {series['series']}",
          file=sys.stderr, flush=True)

    incomplete = threading.Event()
    arm = XL_ARM[a.lang]

    def unit(u):
        t, s = u
        if incomplete.is_set() or (end and datetime.datetime.now() >= end):
            incomplete.set()
            return
        r = src_rows[(t["id"], s)]
        acc = source_accepted(r)
        ident = {"id": t["id"], "trial": s, "seed": s, "lang": a.lang, "source_accepted": acc,
                 "source_verified": bool(r.get("verified")), "source_infra": bool(r.get("infra"))}
        if r.get("infra") or not acc:
            # No call: an infra source is excluded, an unaccepted one is the route's failure.
            row = {**ident, "route_failed": "source-infra" if r.get("infra") else "source-not-accepted",
                   "accepted": False, "verified": False, "infra": False}
        else:
            tp = os.path.join(runs, a.from_run, a.lang, f"s{s}", "transcripts", f"{t['id']}.{arm}.json")
            source = json.load(open(tp))["rounds"][-1]["source"]
            if len(source.encode()) > REFERENCE_CAP_BYTES:
                row = {**ident, "route_failed": "reference-over-cap",
                       "accepted": False, "verified": False, "infra": False}
            else:
                x = copy.copy(ns)
                x.seed, x.arm, x.reference = s, "a", (a.lang, source)
                row = G.task_row(x, t, sub_out(run_dir, "translate", s), set_version, bins)
                row.update(ident, route_failed=None)
        row["bin"] = "translate"
        append_jsonl(xl_rows_path(run_dir, "translate", s), row)
        if direct is None:
            x = copy.copy(ns)
            x.seed, x.arm = s, "a"
            drow = G.task_row(x, t, sub_out(run_dir, "direct", s), set_version, bins)
            drow.update(trial=s, seed=s, bin="direct")
            append_jsonl(xl_rows_path(run_dir, "direct", s), drow)
        print(f"  {t['id']} s{s} done", file=sys.stderr, flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(unit, [(t, s) for s in seeds for t in tasks]))
    if end and datetime.datetime.now() >= end:
        incomplete.set()
    tr = {(r["id"], r["seed"]): r for s in seeds for r in read_rows(xl_rows_path(run_dir, "translate", s))}
    dr = {(r["id"], r["seed"]): r for s in seeds for r in read_rows(xl_rows_path(run_dir, "direct", s))}
    units = [(t["id"], s) for s in seeds for t in tasks if (t["id"], s) in tr and (t["id"], s) in dr]
    infra = {u for u in units if unit_infra(src_rows[u], tr[u], dr[u])}
    k, n = len(infra), len(units)
    notes = ["pilot: PREREG-ae.md not frozen"] if a.pilot else []
    more, void = xl_verdict(run_dir, tasks, ("translate", "direct"), k, n, incomplete.is_set(),
                            meta["window_end"])
    notes += more
    # Tempting tasks leave every denominator, as in `xlang report` and genviab's `scored_rows` (XLI-8).
    scored = [u for u in units if u not in infra and not src_rows[u].get("tempting")]
    acc = [u for u in scored if tr[u]["source_accepted"]]
    rate = lambda xs, f: G.rate(sum(bool(f(u)) for u in xs), len(xs))
    rows_t = [tr[u] for u in units if tr[u]["route_failed"] is None]
    rows_d = [dr[u] for u in units] if direct is None else []
    row = {"schema": XLT_SCHEMA, "run_id": run_id, "label": a.label, "date": meta["started"][:10],
           "from": a.from_run, "lang": a.lang, "set": meta["set"], "model": model, "direct": direct,
           "n": len(scored), "n_accepted": len(acc), "infra": [k, n],
           "route_failed": {f: sum(tr[u]["route_failed"] == f for u in units)
                            for f in ("source-infra", "source-not-accepted", "reference-over-cap")},
           "t": rate(acc, lambda u: tr[u]["verified"]),
           "e2e": rate(scored, lambda u: tr[u]["verified"]),
           "d": rate(scored, lambda u: dr[u].get("verified")),
           "cost": {"translate": cache_and_cost(rows_t)[1], "direct": cache_and_cost(rows_d)[1]},
           "cache": cache_and_cost(rows_t + rows_d)[0],
           "wall_s": round(time.time() - t_start, 1),
           "rows_sha256": gv.sha256_bytes(b"\0".join(
               open(p, "rb").read() if os.path.exists(p) else b""
               for side in ("translate", "direct") for p in (xl_rows_path(run_dir, side, s) for s in seeds))),
           "void": bool(void), "notes": "; ".join(notes + (["VOID: " + "; ".join(void)] if void else []))}
    with open(os.path.join(run_dir, "row.json"), "w") as fh:
        json.dump(row, fh, indent=1)
    print(f"ae: xlang translate: run {run_id} ({a.lang}), n {row['n']} (infra {k}/{n}), "
          f"accepted sources {row['n_accepted']}, T {fmt(row['t'])}, E2E {fmt(row['e2e'])}, "
          f"D {fmt(row['d'])}{', VOID: ' + '; '.join(void) if void else ''}")
    return 1 if void else 0


def unit_infra(src, tr, d):
    """A unit is infra (spec XL-4, XLA-09) when its source row is, when its
    source was accepted and the translation row is, or when its D row is."""
    return bool(src.get("infra") or (source_accepted(src) and tr.get("infra")) or d.get("infra"))


# ---------------------------------------------------------------- xlang report (xlang-route XL-5)
# The route metrics of one `xlang run` and its `xlang translate` runs. The
# instances (task ids, per-task diffs, class families) go to the private
# <runs>/<SRC_RUN>/xlang-report.json; stdout carries aggregates only.

XLR_SCHEMA = "axon-xlang-report/1"


def xl_meta(runs, rid, kind, flag):
    """A run's dir and meta.json, refused unless it is a finished, unvoided
    `xlang <kind>` run (its row.json exists and is not VOID)."""
    d = os.path.join(runs, rid)
    mp = os.path.join(d, "meta.json")
    if "/" in rid or not os.path.exists(mp):
        raise Refused(f"{flag} {rid}: no such run under {runs}")
    m = json.load(open(mp))
    if m.get("kind") != f"xlang-{kind}":
        raise Refused(f"{flag} {rid}: not an `xlang {kind}` run")
    rp = os.path.join(d, "row.json")
    if not os.path.exists(rp):
        raise Refused(f"{flag} {rid}: no row.json (the run did not finish)")
    row = json.load(open(rp))
    if row.get("void"):
        raise Refused(f"{flag} {rid}: the run is VOID ({row.get('notes') or 'no notes'})")
    return d, m


def xl_unit_rows(run_dir, side, seeds, what):
    """{(id, seed): row} of one side of a run, refused on a duplicate unit."""
    out = {}
    for s in seeds:
        for r in read_rows(xl_rows_path(run_dir, side, s)):
            if (r["id"], s) in out:
                raise Refused(f"{what}: {side} holds two rows for one unit")
            out[(r["id"], s)] = r
    return out


def kn_rate(units, f):
    """k/n of `f` over `units`, the rate and its Wilson 95% interval."""
    k, n = sum(bool(f(u)) for u in units), len(units)
    ci = [round(x, 6) for x in G.wilson(k, n)] if n else None
    return {"k": k, "n": n, "rate": G.rate(k, n), "ci95": ci}


def unit_signflip(units, f, g, family_of):
    """mean(f) - mean(g) paired by unit: per-task diffs averaged over seeds,
    then the family-clustered `signflip`. (result, {task: diff})."""
    acc = {}
    for u in units:
        acc.setdefault(u[0], []).append(int(bool(f(u))) - int(bool(g(u))))
    diffs = {i: sum(v) / len(v) for i, v in acc.items()}
    return signflip(diffs, family_of), diffs


def row_tokens(r):
    return (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)


def cache_hit_rows(rows):
    """[rows holding a cache hit, rows]: a hit's wall is a replay's, not a call's."""
    return [sum(bool(r.get("cache_hits")) for r in rows), len(rows)]


def route_cost(tokens, verified, wall):
    """Model tokens (cached replies count: each was a call) per verified Axon
    program; wall only for a fresh route with no cache hit (None otherwise)."""
    per = lambda x: round(x / verified, 1) if verified and x is not None else None
    return {"tokens": tokens, "verified": verified, "tokens_per_verified": per(tokens),
            "wall_s": None if wall is None else round(wall, 1), "wall_s_per_verified": per(wall)}


def xl_direct(a, runs, dsets, seeds):
    """D's rows: --direct-from's (an `xlang translate` run of SRC_RUN, whose
    D ran fresh or passed the reuse proofs there), else the translate runs',
    which must agree unit by unit. (rid, meta, rows) or None."""
    if a.direct_from:
        d, m = xl_meta(runs, a.direct_from, "translate", "--direct-from")
        if m.get("from") != a.src_run:
            raise Refused(f"--direct-from {a.direct_from}: translates {m.get('from')}, not {a.src_run}")
        return a.direct_from, m, xl_unit_rows(d, "direct", seeds, f"--direct-from {a.direct_from}")
    if not dsets:
        return None
    key = lambda rows: {u: (bool(r.get("verified")), bool(r.get("infra"))) for u, r in rows.items()}
    for rid, _, rows in dsets[1:]:
        if key(rows) != key(dsets[0][2]):
            raise Refused(f"D differs between --translate {dsets[0][0]} and {rid}: "
                          "pass --direct-from to pick one")
    return dsets[0]


def cmd_xlang_report(a):
    runs = private_path(a.runs_dir or os.path.join(PRIVATE, "runs"), "--runs-dir")
    sdir, smeta = xl_meta(runs, a.src_run, "run", "SRC_RUN")
    seeds = smeta["model"]["seeds"]
    langs = list(smeta["langs"])  # `xlang run` lists a reused python here too
    src = {lang: xl_unit_rows(sdir, lang, seeds, f"SRC_RUN {a.src_run}") for lang in langs}
    units = sorted(src[langs[0]], key=lambda u: (u[1], u[0]))
    if not units or any(set(src[lang]) != set(units) for lang in langs):
        raise Refused(f"SRC_RUN {a.src_run}: no units, or its languages cover different ones")
    tr, trun, dsets = {}, {}, []
    for rid in a.translate:
        d, m = xl_meta(runs, rid, "translate", "--translate")
        if m.get("from") != a.src_run:
            raise Refused(f"--translate {rid}: translates {m.get('from')}, not {a.src_run}")
        if m["lang"] in tr:
            raise Refused(f"--translate {rid}: a second {m['lang']} translate run")
        tr[m["lang"]] = xl_unit_rows(d, "translate", seeds, f"--translate {rid}")
        trun[m["lang"]] = (rid, d, m)
        dsets.append((rid, m, xl_unit_rows(d, "direct", seeds, f"--translate {rid}")))
    direct = xl_direct(a, runs, dsets, seeds)
    D = direct[2] if direct else None
    for what, rows in [(f"--translate {trun[x][0]}", tr[x]) for x in tr] + \
            ([("D", D)] if D is not None else []):
        if set(rows) != set(units):
            raise Refused(f"{what}: covers {len(set(rows) & set(units))} of SRC_RUN's {len(units)} units")

    # Infra over the union of units (spec XL-4, XLA-09): any source row, an
    # accepted source's translation, or D. Tempting tasks sit outside every
    # denominator, as in genviab (`scored_rows`).
    first = src[langs[0]]
    pool = [u for u in units if not first[u].get("tempting")]
    bad = {u for u in pool if any(src[x][u].get("infra") for x in langs)
           or any(source_accepted(src[x][u]) and tr[x][u].get("infra") for x in tr)
           or (D is not None and D[u].get("infra"))}
    k, n = len(bad), len(pool)
    scored = [u for u in pool if u not in bad]
    family_of = {u[0]: first[u].get("family") or u[0] for u in units}
    d_ok = (lambda u: D[u].get("verified")) if D is not None else None
    rules = class_rules()
    per, e2e_of = {}, {}
    for x in langs:
        s = src[x]
        acc = lambda u, s=s: source_accepted(s[u])
        reused = x == "python" and bool(smeta.get("python"))
        b = {"S1": kn_rate(scored, lambda u: s[u].get("b_verified")),
             "S3": kn_rate(scored, lambda u: s[u].get("verified")),
             "A": kn_rate(scored, acc), "source_reused": reused}
        if x in tr:
            t, (rid, tdir, tmeta) = tr[x], trun[x]
            ok = lambda u, t=t: t[u].get("route_failed") is None and t[u].get("verified")
            e2e_of[x] = e2e = lambda u, acc=acc, ok=ok: acc(u) and ok(u)
            accepted = [u for u in scored if acc(u)]
            failed = [t[u] for u in accepted if not ok(u)]
            card = card_text(a.bin or tmeta["bin"]["dir"])
            cls, _, n0, fail0 = tally_run(tdir, "translate", failed, card, rules)
            final = {}
            for r in failed:
                st = (r.get("round_stages") or ["none"])[-1]
                final[st] = final.get(st, 0) + 1
            summed = [s[u] for u in scored] + [t[u] for u in accepted]
            b["cache_hits"] = hits = cache_hit_rows(summed)
            wall = None if reused or hits[0] else sum((r.get("wall_s") or 0) for r in summed)
            b.update({
                "translate_run": rid,
                "T": kn_rate(accepted, ok),
                "T_verified_source": kn_rate([u for u in accepted if s[u].get("verified")], ok),
                "E2E": kn_rate(scored, e2e),
                "budget_stop_T": sum(bool(t[u].get("budget_stop")) for u in accepted),
                "cost": route_cost(sum(row_tokens(s[u]) for u in scored)
                                   + sum(row_tokens(t[u]) for u in accepted),
                                   sum(bool(e2e(u)) for u in scored), wall),
                "classes": {"card": card is not None, "failed": n0, "round0_failing": fail0,
                            "keys": {key: {"class": e["class"], "area": e["area"], "n": e["n"],
                                           "families": sorted(e["families"]), "seeds": sorted(e["seeds"])}
                                     for key, e in sorted(cls.items())},
                            "final_round_stages": dict(sorted(final.items()))}})
            if D is not None:
                b["delta"], b["diffs"] = unit_signflip(scored, e2e, d_ok, family_of)
        per[x] = b
    out = {"schema": XLR_SCHEMA, "src_run": a.src_run, "seeds": seeds,
           "translate": {x: trun[x][0] for x in tr}, "infra": [k, n],
           "tempting_excluded": len(units) - len(pool), "n": len(scored),
           "invalid": bool(n and k / n > INFRA_MAX), "per_lang": per, "direct": None,
           "units": [{"id": u[0], "seed": u[1], "infra": u in bad} for u in pool]}
    if D is not None:
        fresh = direct[1].get("direct") is None
        hits = cache_hit_rows([D[u] for u in scored])
        out["direct"] = {
            "from": direct[0], "reused_from": None if fresh else direct[1]["direct"].get("reused_from"),
            "D": kn_rate(scored, d_ok),
            "budget_stop": sum(bool(D[u].get("budget_stop")) for u in scored),
            "cache_hits": hits,
            "cost": route_cost(sum(row_tokens(D[u]) for u in scored), sum(bool(d_ok(u)) for u in scored),
                               sum((D[u].get("wall_s") or 0) for u in scored) if fresh and not hits[0]
                               else None)}
    if "rust" in e2e_of and "python" in e2e_of:
        out["delta_rp"], out["diffs_rp"] = unit_signflip(scored, e2e_of["rust"], e2e_of["python"], family_of)
    path = os.path.join(sdir, "xlang-report.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(xl_report_text(out, path))
    return 1 if out["invalid"] else 0


def xl_report_text(out, path):
    """The report's stdout: rates, CIs, counts and class keys, never a task id."""
    kn = lambda m: f"{G.pct(m['k'], m['n'])} (n {m['n']})"
    sf = lambda p: "-" if p is None else (f"{p['delta']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                                          f"p {p['p_two_sided']:.3f}, {p['n_tasks']} tasks, "
                                          f"{p['n_families']} families")
    def cost(c, hits, reused):
        wall = ("not reported (reused)" if reused else
                f"n/a (cache hits {hits[0]}/{hits[1]})" if hits[0] else f"{c['wall_s']} s")
        return f"tokens/verified {fmt(c['tokens_per_verified'])}, wall {wall}"
    k, n = out["infra"]
    lines = [f"ae xlang report: {out['src_run']}, seeds {out['seeds']}, n {out['n']} "
             f"(infra {k}/{n}{', INVALID: infra > 5%' if out['invalid'] else ''}"
             f"{', tempting excluded ' + str(out['tempting_excluded']) if out['tempting_excluded'] else ''})"]
    for x, b in out["per_lang"].items():
        lines.append(f"- {x}{' (source reused)' if b['source_reused'] else ''}: S1 {kn(b['S1'])}, "
                     f"S3 {kn(b['S3'])}, A {kn(b['A'])}")
        if "T" in b:
            lines.append(f"  T {kn(b['T'])}, T on verified sources {kn(b['T_verified_source'])} "
                         f"(descriptive), E2E {kn(b['E2E'])}, budget stops {b['budget_stop_T']}, "
                         f"{cost(b['cost'], b['cache_hits'], b['source_reused'])}")
            if "delta" in b:
                lines.append(f"  Delta_{x} = E2E - D: {sf(b['delta'])}")
            c = b["classes"]
            lines.append(f"  failed translations {c['failed']} (round 0 failing {c['round0_failing']}"
                         f"{'' if c['card'] else ', no card: --bin gone'}); final-round stages "
                         + ", ".join(f"{st} {v}" for st, v in c["final_round_stages"].items()))
            for key, e in sorted(c["keys"].items(), key=lambda kv: -kv[1]["n"]):
                lines.append(f"    {e['n']:3d} ({len(e['families'])} fam) [{e['class']}] {key}")
    if out["direct"]:
        dd = out["direct"]
        lines.append(f"- D (card 4, no reference; from {dd['from']}"
                     f"{', reused from ' + dd['reused_from'] if dd['reused_from'] else ''}): {kn(dd['D'])}, "
                     f"budget stops {dd['budget_stop']}, "
                     f"{cost(dd['cost'], dd['cache_hits'], dd['reused_from'])}")
    if "delta_rp" in out:
        lines.append(f"- Delta_RP = E2E_rust - E2E_python: {sf(out['delta_rp'])}")
    lines.append(f"- instances: {path}")
    return "\n".join(lines)


# ---------------------------------------------------------------- failure classes (AE-5)

QUOTED = re.compile(r"(['`])([^'`\s]{1,60})\1")
# A double-quoted span is a value (a string literal, a map key `{key:?}`), never
# a name: it can come from a hidden example, so every key drops it (spec AE-5).
DQUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')


def own_name(name, src):
    """Is `name` defined by the candidate program itself (fn, let, param, type)?"""
    e = re.escape(name)
    return bool(re.search(rf"\b(?:fn|let|struct|enum|type|for)\s+{e}\b", src or "")
                or re.search(rf"[(,]\s*{e}\s*:", src or ""))


def normalise(msg, src):
    """The first 80 chars of a diagnostic message, the program's own names
    stripped to `_`, numbers to N: a class key, not a task's text."""
    s = QUOTED.sub(lambda m: f"{m.group(1)}_{m.group(1)}" if own_name(m.group(2), src)
                   else m.group(0), DQUOTED.sub('"_"', msg)[:80])
    return re.sub(r"\d+", "N", s)


def card_text(bins_dir):
    try:
        r = subprocess.run([os.path.join(bins_dir, "axon"), "card"], capture_output=True,
                           text=True, timeout=60)
        return r.stdout if r.returncode == 0 else None
    except OSError:
        return None


# A card habit row (card 2+): `- <key>: you may write <wrong> -> Axon writes <right>`.
# Its wrong side quotes other languages' names (`arr_new()`, `int(s)`); only the
# right side is Axon.
HABIT_ROW = re.compile(r"^- \w+: you may write .*? -> Axon writes (.*)$", re.M)


def name_in_card(name, card):
    """Whether `name` occurs as a word in the card, not counting a habit
    row's wrong forms (authoring-gap AG-1: card 2 quotes them)."""
    return bool(re.search(rf"\b{re.escape(name)}\b", HABIT_ROW.sub(r"\1", card)))


def class_rules():
    return json.load(open(CLASSES))["rules"]


def area_of(rules, **facts):
    for r in rules:
        if all(facts.get(k) == v or (k == "code_prefix" and str(facts.get("code", "")).startswith(v))
               for k, v in r.items() if k not in ("class", "area")):
            return r["class"], r["area"]
    return "unassigned", "unassigned"


def construct_of(reason):
    """A panic reason as a class key: only the construct, never data. Every
    quoted span (', `, ") becomes `_` (a key or a value can come from a hidden
    example), numbers N; a reason that matches no PANIC_KINDS pattern, or an
    explicit panic's free text, is reduced to its kind word."""
    s = (reason or "").strip()
    kind = gv.panic_kind(s)
    if kind == "other":
        return "other"
    if re.match(r"panic\b", s):
        return "panic(_)"
    s = re.sub(r"(['`])[^'`]*\1", r"\1_\1", DQUOTED.sub('"_"', s))
    return re.sub(r"\d+", "N", s)[:80]


def tally_run(run_dir, name, rows, card, rules):
    """Round-0 failure classes of one binary's rows: {key: {...}} plus the
    stall counts per check code and the scored / failing round-0 totals."""
    out, stall, scored, fail0 = {}, {}, 0, 0
    for r in G.scored_rows(rows):
        scored += 1
        fail0 += not r.get("b_verified")
        tr_path = os.path.join(run_dir, name, f"s{r['trial']}", "transcripts", f"{r['id']}.a.json")
        tr = json.load(open(tr_path)) if os.path.exists(tr_path) else {}
        rep = ((tr.get("rounds") or [{}])[0].get("report") or {})
        keys = {}
        for d in rep.get("diagnostics") or []:
            try:
                j = json.loads(d) if isinstance(d, str) else d
            except ValueError:
                continue
            if not isinstance(j, dict) or j.get("severity") != "error" or not j.get("code"):
                continue
            msg = j.get("message") or ""
            q = QUOTED.search(msg)
            in_card = None if card is None or not q else name_in_card(q.group(2), card)
            cls, area = area_of(rules, code=j["code"], name_in_card=in_card)
            keys[f"{j['code']} {normalise(msg, rep.get('source'))}"] = (cls, area)
        if r.get("b_ccp"):
            for run in (r.get("b_grade") or {}).get("runs") or []:
                if run.get("ended_class") == "panic":
                    m2 = "M2s" if run.get("panic_kind") == "type-class" else "M2"
                    cls, area = area_of(rules, kind=m2.lower(), panic_kind=run.get("panic_kind"))
                    keys[f"{m2} {run.get('panic_kind')}: {construct_of(run.get('panic_reason'))}"] = (cls, area)
        if r.get("b_runtime_fail"):
            for run in (r.get("b_grade") or {}).get("runs") or []:
                if run.get("ended_class") in G.RUNTIME_FAIL:
                    keys[f"M2f {run['ended_class']}"] = area_of(rules, kind="m2f",
                                                               ended=run["ended_class"])
        if not r.get("b_verified") and r.get("b_check_ok") and not keys:
            ended = {run.get("ended_class") for run in (r.get("b_grade") or {}).get("runs") or []}
            if "wrong-output" in ended or "exit-mismatch" in ended:
                keys["wrong output"] = area_of(rules, ended="wrong-output")
        for k, (cls, area) in keys.items():
            e = out.setdefault(k, {"class": cls, "area": area, "n": 0, "families": set(),
                                   "seeds": set(), "instances": []})
            e["n"] += 1
            e["families"].add(r.get("family") or r["id"])
            e["seeds"].add(r["trial"])
            if k.startswith("M2s "):
                e["instances"].append((r.get("family") or r["id"], r["trial"],
                                       ((r.get("b_grade") or {}).get("program_sha256") or "?")[:12]))
        codes = r.get("diag_codes_per_round") or []
        for i in range(len(codes) - 1):
            for c in set(codes[i] or []):
                s = stall.setdefault(c, [0, 0])
                s[1] += 1
                s[0] += c in (codes[i + 1] or [])
    return out, stall, scored, fail0


def opaque(family):
    return "fam-" + gv.sha256_bytes(family.encode())[:8]


def classes(run_ids, runs, history, min_share=0.03, min_families=5):
    """AE-5: class table, stall rates and draft opportunities stanzas (text)."""
    rules = class_rules()
    agg, stall, scored, fail0, versions, texts = {}, {}, 0, 0, set(), []
    for rid in run_ids:
        row, meta, paths, _ = load_run(runs, rid, history)
        versions.add((meta["set"]["version"], meta["set"]["manifest_sha256"]))
        texts += [open(os.path.join(meta["set_dir"], t, "intent.md")).read()
                  for t in sorted({r["id"] for r in read_rows(paths["rows"]["cand"])})
                  if os.path.exists(os.path.join(meta["set_dir"], t, "intent.md"))]
        card = card_text(meta["bins"]["cand"]["dir"])
        t, st, sc, f0 = tally_run(paths["dir"], "cand", read_rows(paths["rows"]["cand"]), card, rules)
        scored += sc
        fail0 += f0
        for k, e in t.items():
            a = agg.setdefault(k, {"class": e["class"], "area": e["area"], "n": 0,
                                   "families": set(), "seeds": set(), "runs": set(), "instances": []})
            a["n"] += e["n"]
            a["families"] |= e["families"]
            a["seeds"] |= e["seeds"]
            a["runs"].add(rid)
            a["instances"] += [(rid,) + i for i in e["instances"]]
        for c, (k, n) in st.items():
            s = stall.setdefault(c, [0, 0])
            s[0] += k
            s[1] += n
    if len(versions) > 1:
        raise Refused(f"the runs span set versions {sorted(versions)}: classes aggregate one version")
    out = [f"## failure classes (round 0, candidate binary): {len(run_ids)} run(s), "
           f"{scored} scored task-trials, {fail0} failing round 0",
           "| class key | class | area | task-trials | share | families | runs | seeds |",
           "|---|---|---|---|---|---|---|---|"]
    ranked = sorted(agg.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
    for k, e in ranked:
        out.append(f"| {k} | {e['class']} | {e['area']} | {e['n']} | "
                   f"{e['n'] / scored if scored else 0:.3f} | {len(e['families'])} | "
                   f"{len(e['runs'])} | {sorted(e['seeds'])} |")
    out.append("## stall rate per check code (the code reappears in the next round)")
    out.append("| code | stalled | rounds | rate |")
    out.append("|---|---|---|---|")
    for c, (k, n) in sorted(stall.items(), key=lambda kv: (-kv[1][0] / kv[1][1], kv[0])):
        out.append(f"| {c} | {k} | {n} | {k / n:.3f} |")
    out.append("## M2s instances (every one, regardless of rate; a checker-soundness bug report each)")
    m2s = [(k, i) for k, e in ranked for i in e["instances"]]
    out += [f"- {k}: run {i[0]} family {opaque(i[1])} seed {i[2]} program {i[3]}" for k, i in m2s]
    if not m2s:
        out.append("- none")
    out.append("## draft opportunities stanzas (printed only; never written to opportunities.md)")
    promoted = 0
    for k, e in ranked:
        share = e["n"] / scored if scored else 0
        if not ((share >= min_share or len(e["families"]) >= min_families)
                and len(e["runs"]) >= 2 and len(e["seeds"]) >= 2):
            continue
        promoted += 1
        key = QUOTED.sub(lambda m: m.group(0) if not any(m.group(2) in x for x in texts)
                         else f"{m.group(1)}_{m.group(1)}", k)
        fams = ", ".join(sorted(opaque(f) for f in e["families"])[:12])
        out += [f"### (draft) authoring-eval class `` {key} ``",
                f"- Class: {e['class']} (owner area: {e['area']}); round-0 task-trials {e['n']}/{scored} "
                f"({share:.1%}); {len(e['families'])} families ({fams}); "
                f"{len(e['runs'])} runs, seeds {sorted(e['seeds'])}.",
                f"- Upper bound on FT-pass gain: {e['n'] / fail0 if fail0 else 0:.1%} "
                "(the class's share of round-0 failures). Measured on CERE Qwen only.",
                "- Measured effect: none yet; after the fix, this class's task subset (fixed now) is "
                "re-run as a fresh paired pair (spec AE-5)."]
    if not promoted:
        out.append("(no class meets the promotion rule: >= 3% of scored round-0 task-trials or "
                   ">= 5 families, in >= 2 runs with different seeds)")
    return "\n".join(out)


# ---------------------------------------------------------------- report

def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def d4_diff(paths_a, paths_b):
    """Replies whose sha differs between two runs, call by call (D4)."""
    diffs = []
    for b in BINS + ("python",):
        root_a, root_b = os.path.dirname(paths_a["rows"][b]), os.path.dirname(paths_b["rows"][b])
        for dirpath, _, files in os.walk(root_a):
            if os.path.basename(dirpath) != "calls":
                continue
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(dirpath, f), root_a)
                ra = G.call_rows(os.path.join(root_a, rel))
                rb = G.call_rows(os.path.join(root_b, rel))
                for i in range(max(len(ra), len(rb))):
                    sa = ra[i].get("reply_sha256") if i < len(ra) else None
                    sb = rb[i].get("reply_sha256") if i < len(rb) else None
                    if sa != sb:
                        diffs.append(f"{b}/{rel}#{i}: {(sa or '-')[:12]} vs {(sb or '-')[:12]}")
    return diffs


def report(run_id, runs, history_path, against=None):
    history = read_history(history_path)
    row, meta, paths, in_hist = load_run(runs, run_id, history)
    if rows_digest(paths) != row["rows_sha256"]:
        raise Refused(f"run {run_id}: rows_sha256 does not match its private rows "
                      "(edited or partial rows; the row is refused)")
    rows = {b: read_rows(p) for b, p in paths["rows"].items()}
    s = row["set"]
    out = [f"{s['version']}, drafted by {drafted_text(s['drafted_by'])}",
           f"run {run_id}: label {row['label']}, design {row['design']}"
           + (f" (confirms {row['confirms']})" if row["confirms"] else "")
           + f", paired_mode {row['paired_mode']}, model {row['model']['series']}, "
           f"seeds {row['model']['seeds']} (k {row['model']['k']}), "
           + ("in history.jsonl" if in_hist else "NOT in history.jsonl (private row only)")]
    mb, mc, p = row["metrics"]["base"], row["metrics"]["cand"], row["paired"]
    flag = resolve_flag(row, history)
    if p:
        out.append(f"FT-pass {fmt(mb['ft_pass'])} -> {fmt(mc['ft_pass'])}: "
                   f"Δ {p['delta_ft_pass']:+.3f} [95% CI {p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}], "
                   f"p (two-sided) {p['p_two_sided']:.3f}, {p['n_tasks']} tasks / "
                   f"{p['n_families']} families -> {flag}"
                   + (" T1-REGRESSION" if row["t1_regression"] else "")
                   + (" (advisory: never blocks)" if row["advisory"] else ""))
        out.append(f"Solve@3 Δ {p['delta_solve3']:+.3f} (secondary, D2)")
    else:
        out.append("FT-pass: no paired task (every pair infra)")
    for b in ("cand", "base"):
        out.append(f"## {b} ({row[b]['git_head']}, card {row[b]['card_sha256'][:12]})")
        out.extend(G.metric_lines(rows[b]) if rows[b] else ["- no rows"])
    out.append("- per tier (descriptive, never flags): " + ("; ".join(
        f"{t} FT-pass {fmt((mb['per_tier'].get(t) or {}).get('ft_pass'))} -> "
        f"{fmt((mc['per_tier'].get(t) or {}).get('ft_pass'))} (n {(mc['per_tier'].get(t) or {}).get('n', 0)})"
        for t in TIERS if t in (mc["per_tier"] or {})) or "none"))
    py = row["python"]
    if py:
        family_of = {r["id"]: r.get("family") or r["id"] for r in rows["cand"]}
        # §2 M5: arm c - arm a (per_task_diffs(x, y) is y - x).
        g = signflip(per_task_diffs(rows["cand"], rows["python"], "b_verified"), family_of)
        out.append(f"- Python (arm c, M5): FT-pass {fmt(py['ft_pass'])}, Solve@3 {fmt(py['solve3'])}; "
                   f"gap FT (Python - Axon cand) {fmt(py['gap_ft'])}"
                   + (f" [95% CI {g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] over {g['n_tasks']} tasks"
                      if g else "")
                   + f"; gap Solve@3 {fmt(py['gap_solve3'])}; drift_vs_last {fmt(py['drift_vs_last'])}")
    else:
        out.append("- Python (arm c): no rows")
    c, k = row["cache"], row["cost"]
    out.append(f"- infra: {row['infra'][0]}/{row['infra'][1]}; cache: {c['hits']} hits, {c['misses']} "
               f"misses, {c['replayed']} replayed, {c['mismatches']} mismatches; cost: {k['calls']} calls, "
               f"tokens {k['tokens_in']} in / {k['tokens_out']} out ($0, CERE); wall {row['wall_s']} s")
    if row["notes"]:
        out.append(f"- notes: {row['notes']}")
    rules = class_rules()
    card = card_text(meta["bins"]["cand"]["dir"])
    tb = tally_run(paths["dir"], "base", rows["base"], card, rules)[0]
    tc = tally_run(paths["dir"], "cand", rows["cand"], card, rules)[0]
    top = sorted(set(tb) | set(tc), key=lambda x: (-max((tb.get(x) or {}).get("n", 0),
                                                        (tc.get(x) or {}).get("n", 0)), x))[:10]
    out.append("- top failure classes (round 0, task-trials; AE-5):")
    out.append("  | class key | area | base | cand |")
    out.append("  |---|---|---|---|")
    for x in top:
        e = tc.get(x) or tb.get(x)
        out.append(f"  | {x} | {e['area']} | {(tb.get(x) or {}).get('n', 0)} | "
                   f"{(tc.get(x) or {}).get('n', 0)} |")
    if against:
        orow, _, opaths, _ = load_run(runs, against, history)
        om = orow["metrics"]["cand"]["ft_pass"], orow["metrics"]["base"]["ft_pass"]
        diffs = d4_diff(paths, opaths)
        same = om == (mc["ft_pass"], mb["ft_pass"])
        out.append(f"- D4 against {against}: FT-pass cand {fmt(om[0])} / base {fmt(om[1])} "
                   f"({'reproduced exactly' if same else 'DIFFERS'}); replies whose sha differs: "
                   f"{len(diffs)}")
        out += [f"  - {d}" for d in diffs]
    return "\n".join(out)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set-dir", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--base-bin")
    r.add_argument("--cand-bin")
    r.add_argument("--seeds", default=DEFAULT_SEEDS)
    r.add_argument("--confirm")
    r.add_argument("--expect-card-change", action="store_true")
    r.add_argument("--cand-lever", choices=LEVERS, default=None)
    r.add_argument("--advisory", action="store_true")
    r.add_argument("--pilot", action="store_true")
    r.add_argument("--generator", choices=("http", "oracle", "empty"), default="http")
    r.add_argument("--provider", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--max-tokens", type=int, default=8192)
    r.add_argument("--cache-dir", default=os.path.join(PRIVATE, "cache"))
    r.add_argument("--runs-dir")
    r.add_argument("--history")
    r.add_argument("--prereg", default=PREREG_AE)
    r.add_argument("--parallel", type=int, default=2)
    r.add_argument("--until")
    r.add_argument("--ignore-blackout", action="store_true")
    for name in ("report", "classes"):
        p = sub.add_parser(name)
        p.add_argument("run_ids", nargs="+" if name == "classes" else 1)
        p.add_argument("--runs-dir")
        p.add_argument("--history", default=HISTORY)
        if name == "report":
            p.add_argument("--against")
    c = sub.add_parser("check-canaries")
    c.add_argument("--set-dir", required=True)
    s = sub.add_parser("slice-sets")
    s.add_argument("--set-dir", required=True)
    s.add_argument("--bin", required=True)
    s.add_argument("--parallel", type=int, default=4)
    x = sub.add_parser("xlang").add_subparsers(dest="xcmd", required=True)
    xr = x.add_parser("run")
    xr.add_argument("--set-dir", required=True)
    xr.add_argument("--label", required=True)
    xr.add_argument("--langs", required=True)
    xr.add_argument("--seeds", default=DEFAULT_SEEDS)
    xr.add_argument("--python-from")
    xt = x.add_parser("translate")
    xt.add_argument("--from", dest="from_run", required=True)
    xt.add_argument("--lang", choices=tuple(XL_ARM), required=True)
    xt.add_argument("--bin", required=True)
    xt.add_argument("--label", required=True)
    xt.add_argument("--direct-from")
    xt.add_argument("--seeds", default=None)
    xt.add_argument("--set-dir", default=None)
    for p in (xr, xt):
        p.add_argument("--generator", choices=("http", "oracle", "empty"), default="http")
        p.add_argument("--provider", default=None)
        p.add_argument("--model", default=None)
        p.add_argument("--temperature", type=float, default=0.7)
        p.add_argument("--max-tokens", type=int, default=8192)
        p.add_argument("--cache-dir", default=os.path.join(PRIVATE, "cache"))
        p.add_argument("--runs-dir")
        p.add_argument("--prereg", default=PREREG_AE)
        p.add_argument("--pilot", action="store_true")
        p.add_argument("--parallel", type=int, default=2)
        p.add_argument("--until")
        p.add_argument("--ignore-blackout", action="store_true")
    xp = x.add_parser("report")
    xp.add_argument("src_run")
    xp.add_argument("--translate", nargs="+", default=[])
    xp.add_argument("--direct-from")
    xp.add_argument("--bin")
    xp.add_argument("--runs-dir")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    try:
        runs = getattr(a, "runs_dir", None) or os.path.join(PRIVATE, "runs")
        if a.cmd == "xlang" and a.xcmd == "run":
            return cmd_xlang_run(a)
        if a.cmd == "xlang" and a.xcmd == "translate":
            return cmd_xlang_translate(a)
        if a.cmd == "xlang" and a.xcmd == "report":
            return cmd_xlang_report(a)
        if a.cmd == "run":
            return cmd_run(a)
        if a.cmd == "report":
            print(report(a.run_ids[0], runs, a.history, a.against))
            return 0
        if a.cmd == "classes":
            print(classes(a.run_ids, runs, read_history(a.history)))
            return 0
        if a.cmd == "slice-sets":
            tasks = [gv.load_task(d, require_ax=False) for d in gv.task_dirs(a.set_dir)]
            print(slice_sets(tasks, bins_of(a.bin), a.parallel))
            return 0
        tasks = [gv.load_task(d, require_ax=False) for d in gv.task_dirs(a.set_dir)]
        leaks = canary_leaks(public_root(), set_canaries(tasks))
        print(f"ae: {len(tasks)} canaries; tracked files holding one: {leaks or 'none'}")
        return 1 if leaks else 0
    except Refused as e:
        print(f"ae: REFUSED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
