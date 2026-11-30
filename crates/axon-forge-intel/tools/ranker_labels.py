#!/usr/bin/env python3
"""Fault-localization labels for `cortex repair`, and an offline ranker comparison.

DEV SPLIT ONLY. Held-out tasks are never opened: the manifest's `split` field
is read first and every path below is built from dev task names alone.

    ranker_labels.py extract --cortex BIN --axon BIN [--run NAME=OUT=TASKS ...] [--out FILE]
    ranker_labels.py eval [--labels FILE] [--out FILE]

`extract` writes one JSON line per (dev task, function in the spectrum ranking)
to `tests/ranker/labels.jsonl`:

* the spectrum ranking itself comes from `cortex locate --json` run on a
  scratch copy of the task directory, with the task's hidden check passed as
  `--check` (so the grader is never evidence, as in `cortex repair`);
* call-graph features are recomputed here by a port of `locate.rs`'s reach
  (`scan_code`, `symbol_body`, `called_in`, depth 4). The port's Ochiai score
  must equal the one `cortex` printed for every row, or extraction stops: a
  mismatch means the features describe a different graph than the ranker saw;
* `label` is 1 for the function(s) whose body the reference fix changes
  (`references/<task>.ax` diffed against `<task>/task.ax`), else 0. That diff
  is the ground truth;
* `evidence` lists what runs D and D2 (`<run>/<arm>/<task>.cortex-repair.json`)
  did with that function: rejected, accepted, or tried without a verdict.
  Supporting evidence only; no label reads it.

`eval` reads the labels and prints top-1 and top-3 accuracy for three orders,
by leave-one-task-out cross-validation over the dev tasks:

* `spectrum`: the order `cortex locate` reports (score, then name);
* `callee-first`: score, then within a tie the candidate more of the tied
  candidates reach first (callee before caller), then name;
* `logistic`: a logistic regression over the features below, trained on the
  other dev tasks, ties broken by spectrum order.

Python 3 standard library only. Both subcommands are deterministic: rows,
keys and the training loop have a fixed order and no randomness.
"""
import argparse, difflib, hashlib, json, math, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)
CORPUS = os.path.join(CRATE, "tests", "corpus")
RANKER = os.path.join(CRATE, "tests", "ranker")
LABELS = os.path.join(RANKER, "labels.jsonl")
RESULTS = os.path.join(RANKER, "results.json")
# NAME=OUT=TASKS: a bench run's `out/` and the task directory it was given.
DEFAULT_RUNS = ["D=/var/tmp/r51-tmp/FX/rund/out=/var/tmp/r51-tmp/FX/rund/corpus/dev",
                "D2=/var/tmp/r51-tmp/FX/rund2/out=/var/tmp/r51-tmp/FX/rund2/tasks"]
MAX_CALL_DEPTH = 4  # locate.rs MAX_CALL_DEPTH


# ── A port of locate.rs's syntactic reach ────────────────────────────────────

def is_word(c):
    return c == 95 or 48 <= c <= 57 or 65 <= c <= 90 or 97 <= c <= 122


def code_mask(b):
    """runner.rs `scan_code`: code[i] for each byte; None when `b` does not lex."""
    code = [False] * len(b)
    word_start = None
    i = 0
    n = len(b)
    while i < n:
        c = b[i]
        if c == 34:  # "
            raw = False
            if word_start is not None and word_start + 1 == i and b[word_start] == ord("r"):
                raw = True
            elif word_start is not None and 48 <= b[word_start] <= 57 and b[i - 1] == ord("r"):
                return None
            word_start = None
            j = i + 1
            while True:
                if j >= n:
                    return None
                if b[j] == 34:
                    i = j + 1
                    break
                if b[j] == 92 and not raw:
                    if j + 1 >= n or b[j + 1] == 10:
                        return None
                    j += 1 + utf8_len(b[j + 1])
                else:
                    j += 1
            continue
        if c == 47 and i + 1 < n and b[i + 1] == 47:
            word_start = None
            p = b.find(b"\n", i)
            i = n if p < 0 else p
            continue
        if c == 47 and i + 1 < n and b[i + 1] == 42:
            word_start = None
            j = i + 2
            while True:
                if j >= n:
                    return None
                if b[j] == 42:
                    if j + 1 >= n:
                        return None
                    if b[j + 1] == 47:
                        i = j + 2
                        break
                    j += 1 + utf8_len(b[j + 1])
                else:
                    j += 1
            continue
        if is_word(c):
            if word_start is None:
                word_start = i
        else:
            word_start = None
        code[i] = True
        i += 1
    return code


def utf8_len(lead):
    if lead < 0x80:
        return 1
    if lead >= 0xF0:
        return 4
    if lead >= 0xE0:
        return 3
    return 2


def interpolation_holes(b, lo, hi, out):
    """locate.rs `interpolation_holes` over b[lo:hi]."""
    i = lo
    while True:
        at = next((k for k in range(i, hi) if b[k] in (123, 125)), None)
        if at is None:
            return
        nxt = b[at + 1] if at + 1 < hi else None
        if b[at] == 125 or nxt == 123:
            i = at + (2 if nxt == b[at] else 1)
            continue
        depth = 0
        close = None
        for k in range(at + 1, hi):
            if b[k] == 123:
                depth += 1
            elif b[k] == 125:
                if depth == 0:
                    close = k
                    break
                depth -= 1
        if close is None:
            return
        out.append((at + 1, close))
        i = close + 1


def hole_spans(b, start, end, out):
    """locate.rs `hole_spans`."""
    i = start
    while i < end:
        if b[i] == 34:
            raw = i >= 1 and b[i - 1] == ord("r") and (i < 2 or not is_word(b[i - 2]))
            j = i + 1
            while j < end and b[j] != 34:
                j += 2 if (b[j] == 92 and not raw) else 1
            if not raw:
                interpolation_holes(b, i + 1, min(j, end), out)
            i = j + 1
        elif b[i:i + 2] == b"/*":
            j = i + 2
            while j + 1 < end and b[j:j + 2] != b"*/":
                j += 2 if b[j] == 42 else 1
            i = j + 2
        else:
            return


def code_view(b):
    code = code_mask(b)
    if code is None:
        return None
    holes = []
    at = 0
    n = len(b)
    while True:
        start = next((k for k in range(at, n) if not code[k]), None)
        if start is None:
            break
        end = next((k for k in range(start, n) if code[k]), n)
        hole_spans(b, start, end, holes)
        at = end
    return code, holes


def code_lines(b):
    view = code_view(b)
    if view is None:
        return []
    code = view[0]
    out = []
    at = 0
    for line in b.splitlines(keepends=True):
        t = line.lstrip()
        first = at + (len(line) - len(t))
        at += len(line)
        out.append((t, first < len(b) and code[first]))
    return out


def defined_fns(b):
    out = []
    for t, in_code in code_lines(b):
        if in_code and t.startswith(b"fn "):
            name = t[3:].split(b"(")[0].strip()
            if name and all(is_word(c) or c >= 0x80 for c in name):
                out.append(name.decode())
    return out


def test_fns(b):
    lines = code_lines(b)
    out = []
    for i, (t, in_code) in enumerate(lines):
        if not in_code or not (t.startswith(b"@[test") or t.startswith(b"@[forall")):
            continue
        for n, fn_in_code in lines[i + 1:i + 5]:
            if n.startswith(b"fn "):
                if fn_in_code:
                    out.append(n[3:].split(b"(")[0].strip().decode())
                break
            if not n.startswith(b"@"):
                break
    return out


def symbol_span(b, code, name):
    """runner.rs `symbol_body`: (start of `fn NAME(`, body open, body close)."""
    needle = b"fn " + name.encode() + b"("
    fn_at = None
    opened = None
    depth = 0
    for i in range(len(b)):
        if not code[i]:
            continue
        if fn_at is None:
            if b.startswith(needle, i):
                fn_at = i
            continue
        c = b[i]
        if opened is None:
            if c == 123:
                opened, depth = i, 1
        elif c == 123:
            depth += 1
        elif c == 125:
            depth -= 1
            if depth == 0:
                return fn_at, opened + 1, i
    return None


def called_in(body, defined):
    view = code_view(body)
    if view is None:
        return []
    code, holes = view
    out = []
    for name in defined:
        needle = (name + "(").encode()
        frm = 0
        while True:
            abs_ = body.find(needle, frm)
            if abs_ < 0:
                break
            ok = abs_ == 0 or not (is_word(body[abs_ - 1]) or body[abs_ - 1] >= 0x80)
            in_hole = any(a <= abs_ < z for a, z in holes)
            if ok and (code[abs_] or in_hole) and name not in out:
                out.append(name)
                break
            frm = abs_ + len(needle)
    return out


class Program:
    def __init__(self, b):
        self.b = b
        view = code_view(b)
        if view is None:
            raise SystemExit("ranker_labels: a task source does not lex")
        self.code = view[0]
        self.defined = defined_fns(b)
        self.tests = test_fns(b)
        self.spans = {n: symbol_span(b, self.code, n) for n in self.defined}
        self.calls = {}
        for n in self.defined:
            s = self.spans[n]
            self.calls[n] = called_in(b[s[1]:s[2]], self.defined) if s else []

    def reach_depths(self, start):
        """locate.rs `reachable`, with the BFS level each name was first seen at."""
        seen = {}
        frontier = [start]
        for level in range(1, MAX_CALL_DEPTH + 1):
            nxt = []
            for f in frontier:
                for callee in self.calls.get(f, []):
                    if callee not in seen:
                        seen[callee] = level
                        nxt.append(callee)
            if not nxt:
                break
            frontier = nxt
        return seen

    def fn_of_offset(self, off):
        """The function whose `fn NAME(` .. closing `}` contains byte `off`."""
        for n, s in self.spans.items():
            if s and s[0] <= off <= s[2]:
                return n
        return None


# ── Ground truth: the reference diff ─────────────────────────────────────────

def changed_functions(task_b, ref_b):
    prog = Program(task_b)
    lines = task_b.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    ref_lines = ref_b.splitlines(keepends=True)
    changed = set()
    sm = difflib.SequenceMatcher(None, lines, ref_lines, autojunk=False)
    for tag, i1, i2, _, _ in sm.get_opcodes():
        if tag == "equal":
            continue
        # A replaced or deleted line is owned by the function containing it; an
        # insertion by the function containing the line before the gap.
        offs = [starts[k] for k in range(i1, i2)] or [starts[max(i1 - 1, 0)]]
        for off in offs:
            fn = prog.fn_of_offset(off)
            changed.add(fn if fn is not None else "<outside any fn>")
    return sorted(changed)


# ── Run evidence ─────────────────────────────────────────────────────────────

def run_evidence(runs, task, task_sha):
    """{function: [evidence...]} from every run arm that has this task's report.

    An item whose run INPUT copy of the task file (`TASKS/<task>/task.ax`; the
    copy under `OUT/<arm>/` is the patched result) is missing or differs from
    the corpus carries `task_differs`: its verdict was about other bytes."""
    ev = {}

    def add(fn, item):
        ev.setdefault(fn, []).append(item)

    for name, root, inputs in runs:
        copy = os.path.join(inputs, task, "task.ax")
        differs = not os.path.isfile(copy) or sha256_file(copy) != task_sha
        if not os.path.isdir(root):
            continue
        for arm in sorted(os.listdir(root)):
            path = os.path.join(root, arm, task + ".cortex-repair.json")
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                d = json.load(f)
            base = {"run": name, "arm": arm}
            if differs:
                base["task_differs"] = True
            seen = set()
            for a in (d.get("early_stop") or {}).get("attempts") or []:
                add(a["candidate"], dict(base, proposal=a.get("proposal"), verdict="rejected",
                                         reason=a.get("rejection")))
                seen.add(a["candidate"])
            if d.get("outcome") == "verified_done" and d.get("symbol"):
                add(d["symbol"], dict(base, verdict="accepted", reason="verified_done"))
                seen.add(d["symbol"])
            for c in d.get("attempted") or []:
                if c not in seen:
                    reason = d.get("outcome")
                    if "truncated" in (d.get("detail") or ""):
                        reason += ": reply truncated"
                    add(c, dict(base, verdict="no_verdict", reason=reason))
                    seen.add(c)
    return ev


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ── extract ──────────────────────────────────────────────────────────────────

def dev_tasks():
    with open(os.path.join(CORPUS, "manifest.json")) as f:
        m = json.load(f)
    return sorted((t for t in m["tasks"] if t["split"] == "dev"), key=lambda t: t["name"])


def locate(cortex, axon, task_dir, task_json):
    with tempfile.TemporaryDirectory(prefix="ranker-labels-") as tmp:
        ws = os.path.join(tmp, "ws")
        shutil.copytree(task_dir, ws)
        r = subprocess.run(
            [cortex, "locate", "--workspace", ws, "--file", task_json["file"],
             "--check", task_json["hidden_check"], "--axon", axon, "--json"],
            capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"ranker_labels: cortex locate failed on {task_dir}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def extract(args):
    runs = [tuple(s.split("=", 2)) for s in args.run]
    rows = []
    for t in dev_tasks():
        name = t["name"]
        task_dir = os.path.join(CORPUS, "dev", name)
        with open(os.path.join(task_dir, "task.json")) as f:
            tj = json.load(f)
        with open(os.path.join(task_dir, tj["file"]), "rb") as f:
            src = f.read()
        with open(os.path.join(CORPUS, "references", name + ".ax"), "rb") as f:
            ref = f.read()
        truth = changed_functions(src, ref)
        if truth != [t["symbol"]]:
            print(f"ranker_labels: {name}: reference changes {truth}, manifest names {t['symbol']}",
                  file=sys.stderr)
        loc = locate(args.cortex, args.axon, task_dir, tj)
        failing, passing = loc["failing"], loc["passing"]
        prog = Program(src)
        checks = set(prog.tests) | set(failing) | set(passing)
        depth, ef, ep = {}, {}, {}
        for group, is_fail in ((failing, True), (passing, False)):
            for chk in group:
                for fn, lvl in prog.reach_depths(chk).items():
                    if fn in checks:
                        continue
                    (ef if is_fail else ep)[fn] = (ef if is_fail else ep).get(fn, 0) + 1
                    if is_fail:
                        depth[fn] = min(depth.get(fn, lvl), lvl)
        ranked = loc["ranked"]
        names = [r["symbol"] for r in ranked]
        F = len(failing)
        for r in ranked:
            fn = r["symbol"]
            mine = ef.get(fn, 0) / math.sqrt(F * (ef.get(fn, 0) + ep.get(fn, 0)))
            if abs(mine - r["score"]) > 1e-12:
                raise SystemExit(f"ranker_labels: {name}/{fn}: port scores {mine}, cortex {r['score']}")
        sha = hashlib.sha256(src).hexdigest()
        evidence = run_evidence(runs, name, sha)
        top = ranked[0]["score"] if ranked else 0.0
        for k, r in enumerate(ranked):
            fn, score = r["symbol"], r["score"]
            tied = [n for n, q in zip(names, ranked) if q["score"] == score]
            span = prog.spans[fn]
            body = src[span[1]:span[2]]
            rows.append({
                "task": name,
                "split": "dev",
                "function": fn,
                "label": 1 if fn in truth else 0,
                "truth": truth,
                "features": {
                    "score": score,
                    "rank": k + 1,
                    "n_candidates": len(ranked),
                    "is_top": score == top,
                    "score_gap": top - score,
                    "tied_count": len(tied),
                    "ef": ef.get(fn, 0),
                    "ep": ep.get(fn, 0),
                    "n_failing": F,
                    "n_passing": len(passing),
                    "call_depth": depth[fn],
                    "called_by_failing_test": depth[fn] == 1,
                    "calls_failing_test": any(c in failing for c in prog.calls[fn]),
                    "callers_in_ranking": sum(fn in prog.calls[o] for o in names if o != fn),
                    "callees_in_ranking": sum(o in prog.calls[fn] for o in names if o != fn),
                    "tied_reached_by": sum(fn in prog.reach_depths(o) for o in tied if o != fn),
                    "body_lines": body.count(b"\n") + 1,
                    "body_bytes": len(body.strip()),
                },
                "evidence": evidence.get(fn, []),
                "task_sha256": sha,
            })
        missing = [fn for fn in truth if fn not in names]
        if missing:
            print(f"ranker_labels: {name}: truth {missing} absent from the ranking", file=sys.stderr)
            rows.append({"task": name, "split": "dev", "function": None, "label": 1, "truth": truth,
                         "absent": missing, "task_sha256": sha})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"ranker_labels: {len(rows)} rows, {len({r['task'] for r in rows})} dev tasks -> "
          f"{os.path.relpath(args.out)}")


# ── eval ─────────────────────────────────────────────────────────────────────

FEATURES = ["score", "score_gap", "is_top", "tied_count", "call_depth", "called_by_failing_test",
            "callers_in_ranking", "callees_in_ranking", "tied_reached_by", "log_body_lines", "log_ep"]
L2 = 1.0
NEWTON_STEPS = 50


def vec(f):
    x = dict(f)
    x["log_body_lines"] = math.log1p(f["body_lines"])
    x["log_ep"] = math.log1p(f["ep"])
    return [float(x[k]) for k in FEATURES]


def fit(X, y):
    """Class-weighted L2 logistic regression on standardized inputs, by Newton's
    method from zero (the bias is not penalized). The optimum is unique, so the
    model does not depend on step sizes or iteration order."""
    d = len(X[0])
    mu = [sum(r[j] for r in X) / len(X) for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in X) / len(X)) or 1.0 for j in range(d)]
    Z = [[(r[j] - mu[j]) / sd[j] for j in range(d)] + [1.0] for r in X]
    pos = sum(y)
    # Class weights: one positive per task among several negatives.
    cpos, cneg = len(y) / (2.0 * pos), len(y) / (2.0 * (len(y) - pos))
    k = d + 1
    w = [0.0] * k
    for _ in range(NEWTON_STEPS):
        g = [L2 * w[j] if j < d else 0.0 for j in range(k)]
        H = [[(L2 if (i == j and i < d) else 0.0) for j in range(k)] for i in range(k)]
        for z, t in zip(Z, y):
            p = sigmoid(sum(wj * zj for wj, zj in zip(w, z)))
            c = cpos if t else cneg
            e, h = c * (p - t), c * p * (1.0 - p)
            for i in range(k):
                g[i] += e * z[i]
                hz = h * z[i]
                row = H[i]
                for j in range(k):
                    row[j] += hz * z[j]
        step = solve(H, g)
        w = [wj - sj for wj, sj in zip(w, step)]
        if max(abs(s) for s in step) < 1e-12:
            break
    return mu, sd, w[:d], w[d]


def sigmoid(s):
    return 1.0 / (1.0 + math.exp(-s)) if s >= 0 else math.exp(s) / (1.0 + math.exp(s))


def solve(A, b):
    """A x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][j] * x[j] for j in range(r + 1, n))) / M[r][r]
    return x


def predict(model, x):
    mu, sd, w, b = model
    return b + sum(wj * (xj - m) / s for wj, xj, m, s in zip(w, x, mu, sd))


def spectrum_order(cands):
    return sorted(cands, key=lambda r: r["features"]["rank"])


def callee_first_order(cands):
    return sorted(cands, key=lambda r: (-r["features"]["score"], -r["features"]["tied_reached_by"],
                                        r["function"]))


def hits(order, truth):
    names = [r["function"] for r in order]
    pos = min((names.index(t) + 1 for t in truth if t in names), default=None)
    return (pos is not None and pos <= 1), (pos is not None and pos <= 3), pos


def evaluate(args):
    with open(args.labels) as f:
        rows = [json.loads(line) for line in f]
    tasks = sorted({r["task"] for r in rows})
    by_task = {t: [r for r in rows if r["task"] == t and r["function"] is not None] for t in tasks}
    truth = {r["task"]: r["truth"] for r in rows}
    d2 = sorted({r["task"] for r in rows for e in r.get("evidence", []) if e["run"] == "D2"})
    methods = {"spectrum": {}, "callee-first": {}, "logistic (LOTO)": {}}
    for t in tasks:
        cands = by_task[t]
        methods["spectrum"][t] = hits(spectrum_order(cands), truth[t])
        methods["callee-first"][t] = hits(callee_first_order(cands), truth[t])
        train = [r for u in tasks if u != t for r in by_task[u]]
        model = fit([vec(r["features"]) for r in train], [r["label"] for r in train])
        scored = sorted(cands, key=lambda r: (-predict(model, vec(r["features"])), r["features"]["rank"]))
        methods["logistic (LOTO)"][t] = hits(scored, truth[t])
    full = fit([vec(r["features"]) for t in tasks for r in by_task[t]],
               [r["label"] for t in tasks for r in by_task[t]])

    def acc(res, subset):
        n = len(subset)
        h1 = sum(res[t][0] for t in subset)
        h3 = sum(res[t][1] for t in subset)
        return {"n": n, "top1": h1, "top3": h3}

    absent = [t for t in tasks if not any(r["label"] for r in by_task[t])]
    table = {m: {"dev": acc(res, tasks), "d2": acc(res, d2)} for m, res in methods.items()}
    for m, res in methods.items():
        # Paired against spectrum on dev top-1: tasks gained and lost, exact
        # two-sided sign test. A gain smaller than chance is not a result.
        gained = sum(res[t][0] and not methods["spectrum"][t][0] for t in tasks)
        lost = sum(methods["spectrum"][t][0] and not res[t][0] for t in tasks)
        table[m]["vs_spectrum_top1"] = {"gained": gained, "lost": lost, "sign_p": sign_p(gained, lost)}
    result = {
        "schema": "forge-intel-ranker-eval/1",
        "split": "dev",
        "tasks": len(tasks),
        "d2_tasks": len(d2),
        "truth_absent_from_ranking": absent,
        "table": table,
        "per_task_rank": {m: {t: res[t][2] for t in tasks} for m, res in methods.items()},
        "logistic": {"features": FEATURES, "l2": L2, "solver": "newton", "class_weighted": True,
                     "weights_full_dev_standardized": {k: round(w, 4) for k, w in zip(FEATURES, full[2])},
                     "bias": round(full[3], 4)},
    }
    print(f"dev tasks: {len(tasks)} (D2 subset: {len(d2)}); truth absent from ranking: {len(absent)}")
    print("| order | dev top-1 | dev top-3 | D2 top-1 | D2 top-3 | dev top-1 vs spectrum |")
    print("|---|---|---|---|---|---|")
    for m, row in table.items():
        cells = []
        for part in ("dev", "d2"):
            a = row[part]
            for k in ("top1", "top3"):
                cells.append(f"{a[k]}/{a['n']} ({100.0 * a[k] / a['n']:.1f}%)" if a["n"] else "-")
        v = row["vs_spectrum_top1"]
        cells.append("-" if m == "spectrum" else f"+{v['gained']} -{v['lost']}, sign p={v['sign_p']:.3f}")
        print(f"| {m} | " + " | ".join(cells) + " |")
    changed = [t for t in tasks if methods["spectrum"][t][2] != methods["callee-first"][t][2]]
    for t in changed:
        print(f"  tie-break moves {t}: truth rank {methods['spectrum'][t][2]} -> "
              f"{methods['callee-first'][t][2]}")
    if args.out:
        with open(args.out, "w") as f:
            f.write(json.dumps(result, sort_keys=True, indent=1) + "\n")


def sign_p(a, b):
    """Exact two-sided sign test of a successes against b failures, p=0.5."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--cortex", required=True)
    e.add_argument("--axon", required=True)
    e.add_argument("--run", action="append", default=None,
                   help="NAME=OUT=TASKS: a bench run's out/ and its input task directory "
                        "(default: runs D and D2)")
    e.add_argument("--out", default=LABELS)
    v = sub.add_parser("eval")
    v.add_argument("--labels", default=LABELS)
    v.add_argument("--out", default=RESULTS)
    args = ap.parse_args()
    if args.cmd == "extract":
        args.run = args.run or DEFAULT_RUNS
        extract(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
