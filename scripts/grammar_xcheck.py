#!/usr/bin/env python3
"""LV-1 cross-check: does the served xgrammar accept each text under a GBNF grammar?

    scripts/grammar_xcheck.py --grammar crates/axon-core/grammar/axon.gbnf FILE_OR_DIR...
    scripts/grammar_xcheck.py --grammar G --expect-reject crates/axon-core/tests/grammar_fixtures/reject

Directories are searched recursively for `*.ax`. All texts go through ONE throwaway,
network-less, CPU-only container of the served image (never `prod-cere-t4`), which runs
`xgrammar.testing._is_grammar_accept_string(grammar, text)` per text.

Output: `accepted N/M` and the names of the rejected files (never their content); exit 0
iff every file is accepted. `--expect-reject` inverts it: `rejected N/M`, the names of
the accepted files, exit 0 iff every file is rejected.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

IMAGE = (
    "lovedheart/qwen38-flash-next@sha256:"
    "6af86bea9baebe6c15fe91cb23cc7d33c362943d11c01daaf65a12b8218a8c69"
)

CHECK_PY = r'''
import json, os, sys
from importlib.metadata import version
import xgrammar
from xgrammar.testing import _is_grammar_accept_string
g = open("/g/grammar.gbnf", encoding="utf-8", newline="").read()
try:
    xgrammar.Grammar.from_ebnf(g)
except Exception as e:
    print(json.dumps({"error": str(e)[:2000]}))
    sys.exit(0)
n = int(open("/g/count").read())
res = []
for i in range(n):
    t = open("/g/in/%05d.txt" % i, encoding="utf-8", newline="").read()
    res.append(bool(_is_grammar_accept_string(g, t)))
print(json.dumps({"xgrammar": version("xgrammar"), "accepted": res}))
'''


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs.sort()
                files += [os.path.join(root, n) for n in sorted(names) if n.endswith(".ax")]
        elif os.path.isfile(p):
            files.append(p)
        else:
            sys.exit(f"grammar_xcheck: no such file or directory: {p}")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grammar", required=True)
    ap.add_argument("--expect-reject", action="store_true")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    files = collect(a.paths)
    if not files:
        sys.exit("grammar_xcheck: no input files")
    tmp = tempfile.mkdtemp(prefix="gxcheck-")
    try:
        os.mkdir(os.path.join(tmp, "in"))
        shutil.copyfile(a.grammar, os.path.join(tmp, "grammar.gbnf"))
        with open(os.path.join(tmp, "check.py"), "w") as f:
            f.write(CHECK_PY)
        with open(os.path.join(tmp, "count"), "w") as f:
            f.write(str(len(files)))
        for i, p in enumerate(files):
            shutil.copyfile(p, os.path.join(tmp, "in", "%05d.txt" % i))
        for root, dirs, names in os.walk(tmp):
            os.chmod(root, 0o755)
            for n in names:
                os.chmod(os.path.join(root, n), 0o644)
        t0 = time.time()
        r = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python3",
             "-v", f"{tmp}:/g:ro", IMAGE, "/g/check.py"],
            capture_output=True, text=True,
        )
        dt = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode != 0 or not lines:
        sys.stderr.write(r.stderr[-4000:])
        sys.exit(f"grammar_xcheck: container failed (rc {r.returncode})")
    out = json.loads(lines[-1])
    if "error" in out:
        sys.exit(f"grammar_xcheck: grammar does not compile: {out['error']}")
    acc = out["accepted"]
    want = not a.expect_reject
    bad = [p for p, ok in zip(files, acc) if ok != want]
    good = len(files) - len(bad)
    print(f"{'accepted' if want else 'rejected'} {good}/{len(files)}")
    for p in bad:
        print(p)
    print(f"(xgrammar {out['xgrammar']}, container {dt:.1f}s)", file=sys.stderr)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
