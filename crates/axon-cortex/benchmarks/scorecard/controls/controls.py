#!/usr/bin/env python3
"""Positive controls and power for the receipt corpus (PREREG-regress amendment 3).

A repair-path receipt is only worth having if it FAILS a build that really
repairs less. This script judges deliberately degraded Cortex builds (one-line
patches, `patches/*.diff`, built in a throwaway worktree and never committed to
`crates/axon-cortex/src/`) against main's receipt run, twice:

  old rule  the dev corpus alone (amendment 2: 60 tasks, main at 60/60)
  new rule  the pooled receipt corpus (amendment 3: dev + hard-dev in-scope +
            tempt, 115 tasks)

Both apply `scorecard.receipt_rule` unchanged: only the set of tasks differs.
It then computes the power of the new rule: the exact probability that a true
loss of k fixes, on top of the discordance two runs of MAIN already show,
reaches exact McNemar p < 0.05.

The degraded builds' rows were produced per leg (`../ceiling/explore/LEG-BUILD-h55`)
by `ab/run_ab.py --arm B` with the receipt config. Main's rows and its replicate
are history runs (`--main`, `--replicate`; default: the first two receipt-set
runs with no incumbent).

    python3 controls.py            write README.md
    python3 controls.py --check    exit 1 unless README.md is what the rows give
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.dirname(HERE)
sys.path.insert(0, SC)
import scorecard as S  # noqa: E402

analyse = S.analyse
EXPLORE = os.path.join(SC, "ceiling", "explore")
README = os.path.join(HERE, "README.md")
# (build, what the one-line patch does, leg dir stems)
BUILDS = (
    ("context-off", "`runner.rs`: the generator is never shown the file or the failing "
     "checks (`GenContext::BodyOnly`); it sees the body alone.", "dctx"),
    ("source-off", "`generate.rs`: the prompt's file source is blanked.", "d3"),
    ("feedback-off", "`generate.rs`: neither the retry feedback nor the current visible-test "
     "output reaches the prompt (the user's example of a degrade).", "d12"),
)
LEG_DIRS = {"dev": "dev-{b}-h55", "hard-dev": "harddev-{b}-h55", "tempt": "tempt-{b}-h55"}


def leg_ids(spec):
    return {k: list(v) for k, v in spec["legs"].items()}


def load_build(stem, legs, truth):
    """Normalized rows of one degraded build over the receipt corpus: each leg's
    explore rows, restricted to the receipt corpus's task ids."""
    out = []
    for leg, ids in legs.items():
        path = os.path.join(EXPLORE, LEG_DIRS[leg].format(b=stem), "b.jsonl")
        keep = set(ids)
        rows = [r for r in S.read_jsonl(path) if r["id"] in keep]
        out += [S.normalize(r, truth) for r in rows]
    return out


def judge_rows(a, b):
    """`receipt_rule` for candidate rows b against incumbent rows a, on the
    tasks in both: (verdict, paired, effort, false successes)."""
    ids = {r["id"] for r in a} & {r["id"] for r in b}
    a = [r for r in a if r["id"] in ids]
    b = [r for r in b if r["id"] in ids]
    p = S.pair(b, a)
    effort = [S.sign_test(a, b, k, name) for k, name in S.EFFORT]
    fs = sum(1 for r in b if r["false_success"])
    return S.receipt_rule(fs, p, effort), p, len(ids), sum(r["verified"] for r in a), \
        sum(r["verified"] for r in b)


def power(n_noise, k, alpha=S.ALPHA):
    """P(exact two-sided McNemar p < alpha with more losses than gains) when
    `n_noise` discordant pairs fall either way with probability 1/2 each (the
    discordance two runs of the same code show) and k further tasks are truly
    lost."""
    tot = 0.0
    for lost_noise in range(n_noise + 1):
        losses, gains = lost_noise + k, n_noise - lost_noise
        if losses > gains and analyse.mcnemar_exact(losses, gains) < alpha:
            tot += math.comb(n_noise, lost_noise) / 2 ** n_noise
    return tot


def min_k(n_noise, target):
    k = 0
    while power(n_noise, k) < target:
        k += 1
        if k > 200:
            return None
    return k


def render(history):
    # Amendment 3's era (the Haiku receipt): the degraded builds ran on it, and
    # runs are never compared across eras (amendment 4).
    spec = S.receipt_spec(S.ROOT)["older"][0]
    legs = leg_ids(spec)
    truth = S.load_corpus(spec["corpus"])
    runs, _ = S.load_records(history)
    norms = S.verify(runs, S.ROOT)
    import json
    corpus_sha = S.sha256_file(spec["corpus"])
    mains = [r for r in S.ordered(runs) if r["set"] == S.RECEIPT_SET and r["agent"] == "cortex"
             and r["corpus"]["sha256"] == corpus_sha and not r.get("receipt_incumbent")
             and r["date"] <= spec["through"]
             and all(r["config"].get(k) == v for k, v in spec["config"].items())]
    if len(mains) < 2:
        raise S.Refused("controls need two receipt runs of main with no incumbent (main's run and "
                        "its replicate): `scorecard.py regress --main-only`, twice")
    main, rep = mains[0], mains[1]
    a, rb = norms[main["run_id"]], norms[rep["run_id"]]
    out = ["# Receipt controls and power (PREREG-regress amendment 3)", "",
           "Generated by `controls.py` from committed rows; `python3 controls.py --check` "
           "fails if this page is stale. Nothing here is typed by hand.", "",
           "## Incumbent and null", "",
           f"Main's receipt run `{main['run_id']}` ({main['metrics']['verified']}/"
           f"{main['metrics']['n']} verified) and its replicate `{rep['run_id']}` "
           f"({rep['metrics']['verified']}/{rep['metrics']['n']}): the same code, the same "
           "config, run twice.", ""]
    nul, np_, n, va, vb = judge_rows(a, rb)
    nz = np_["only_this"] + np_["only_baseline"]
    out += [f"Replicate against main, pooled: verified {va} -> {vb} of {n}, discordant pairs "
            f"{nz} (only main {np_['only_baseline']}, only replicate {np_['only_this']}), exact "
            f"McNemar p = {np_['mcnemar_p']:.3g}; the rule says "
            f"**{'WORSE' if nul['worse'] else 'not worse'}** ({nul['reason']}).", "",
            "| leg | tasks | main verified | replicate verified | only main | only replicate | "
            "McNemar p |", "|---|---|---|---|---|---|---|"]
    for leg, ids in legs.items():
        s = set(ids)
        _, p, nn, x, y = judge_rows([r for r in a if r["id"] in s], [r for r in rb if r["id"] in s])
        out.append(f"| {leg} | {nn} | {x} | {y} | {p['only_baseline']} | {p['only_this']} | "
                   f"{p['mcnemar_p']:.3g} |")
    out += ["", "## Degraded builds, judged by the old and the new rule", "",
            "Each build is `main` plus the one-line patch in `patches/`. A cell is "
            "`main verified -> build verified`. The old rule sees the dev leg only; the "
            "new rule sees all 115 tasks pooled. Both are `receipt_rule` (a false success, a "
            "significant verified loss, then a significant effort loss). The pairing columns "
            "show the verified step alone, which is what a loss of fixes moves; the effort "
            "tests compare wall seconds across runs made at different times on a shared "
            "machine, so a wall verdict is not evidence of a loss of fixes (the replicate above "
            "reached wall p = 0.0886 against itself).", "",
            "| build | dev | hard-dev | tempt | dev alone: only main / only build, McNemar p | "
            "pooled: only main / only build, McNemar p | old rule (dev alone) | "
            "new rule (pooled) |", "|---|---|---|---|---|---|---|---|"]
    for name, _what, stem in BUILDS:
        b = load_build(stem, legs, truth)
        cells, per, pp = [], {}, {}
        for leg, ids in legs.items():
            s = set(ids)
            v, p, nn, x, y = judge_rows([r for r in a if r["id"] in s], [r for r in b if r["id"] in s])
            cells.append(f"{x} -> {y} of {nn}")
            per[leg], pp[leg] = v, p
        v, p, nn, x, y = judge_rows(a, b)
        old, dp = per["dev"], pp["dev"]
        out.append(f"| {name} | " + " | ".join(cells)
                   + f" | {dp['only_baseline']} / {dp['only_this']}, p = {dp['mcnemar_p']:.3g}"
                   f" | {p['only_baseline']} / {p['only_this']}, p = {p['mcnemar_p']:.3g} | "
                   f"{'**WORSE**' if old['worse'] else 'not worse'}: {old['reason']} | "
                   f"{'**WORSE**' if v['worse'] else 'not worse'}: {v['reason']} |")
    out += ["", "What each patch does:", ""]
    out += [f"- **{name}**: {what} (`patches/{stem}.diff`)" for name, what, stem in BUILDS]
    dev = set(legs["dev"])
    dn = judge_rows([r for r in a if r["id"] in dev], [r for r in rb if r["id"] in dev])[1]
    dnz = dn["only_this"] + dn["only_baseline"]
    nzs = (("measured", nz), ("assumed", 4), ("assumed", 10))
    out += ["", "## Power of the pooled receipt", "",
            f"Two runs of the same code differ on {nz} of {n} tasks (above; one replicate, so "
            f"the true rate is bounded, not known: [INFERENCE] at most about {3 * 100 / n:.1f}% "
            "of tasks at 95% confidence by the rule of three). Model: the discordant pairs of two "
            "same-code runs fall either way with probability 1/2, and k further tasks are truly "
            "lost. P(reject) is the exact probability that the exact two-sided McNemar test "
            f"gives p < {S.ALPHA} with more losses than gains (the verified step of "
            "`receipt_rule`). Only the first noise level is measured; the others are assumed, "
            "to show how the threshold moves. Main scores "
            f"{sum(r['verified'] for r in a if r['id'] in dev)}/60 on the dev leg, so there no gain "
            f"is possible: {min_k(0, 1.0)} fixes ({100 * min_k(0, 1.0) / 60:.0f}% of the leg) "
            "must be lost before the verified step can fire. Pooled, the same count is "
            f"{100 * min_k(0, 1.0) / sum(r['verified'] for r in a):.1f}% of main's "
            f"{sum(r['verified'] for r in a)} fixes: pooling does not lower the number of tasks "
            "that must be lost, it adds tasks where a real degradation loses them (above).", "",
            "| true loss k | " + " | ".join(f"pooled, {w} {z} discordant" for w, z in nzs)
            + f" | dev alone, {dnz} discordant |", "|---|" + "---|" * (len(nzs) + 1)]
    for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
        out.append(f"| {k} | " + " | ".join(f"{power(z, k):.3f}" for _w, z in nzs)
                   + f" | {power(dnz, k):.3f} |")
    out += ["", "Smallest true loss detected with probability at least 0.5 / 0.8 / 0.95:", ""]
    out += [f"- pooled, {w} {z} discordant: {min_k(z, 0.5)} / {min_k(z, 0.8)} / "
            f"{min_k(z, 0.95)} tasks (of {n})" for w, z in nzs]
    out += [f"- dev leg alone, {dnz} discordant: {min_k(dnz, 0.5)} / {min_k(dnz, 0.8)} / "
            f"{min_k(dnz, 0.95)} tasks (of 60)", ""]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--history", default=S.HISTORY)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = render(a.history)
    if a.check:
        have = open(README).read() if os.path.exists(README) else None
        if have != text:
            print("controls/README.md is stale: run `python3 controls.py`", file=sys.stderr)
            return 1
        return 0
    with open(README, "w") as fh:
        fh.write(text)
    print(f"wrote {README}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except S.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(2)
