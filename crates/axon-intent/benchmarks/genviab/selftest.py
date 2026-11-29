#!/usr/bin/env python3
"""Self-test of build.py and genviab.py: no model call, no spend.
    python3 -B selftest.py
    GENVIAB_REQUIRE_BINS=1 python3 -B selftest.py    (the gate: a missing binary FAILs)
Every test runs on a scratch copy of this directory, so the committed corpus,
manifests, rejected-ideas.json and once-ledger.jsonl are never touched:
(a) build.py: `--help` exits 0, `--bogus` exits 2; `--check` FAILs (exit 1)
    on a corpus edited after its manifest and on a missing manifest, before
    any binary runs;
(b) build.py with the real binaries (AXON_BIN; skipped, and said so, when it
    is not built, and a FAIL under GENVIAB_REQUIRE_BINS=1): a task whose
    reference is an empty `main`, one whose intent.md carries Axon code, one
    with no hidden example and one with a two-paragraph intent are excluded
    and logged under `mechanical`, a good task is kept; in once/, a
    model-authored reference and a task with no visible example are excluded;
    reference.py (spec GV-3): a passing one is kept with its file in the
    manifest; one that raises (also KeyboardInterrupt) is a fault whatever its
    exit; it sees a clean environment, a fixed hash seed, no fs_read directory
    with no input staged, and a 1 MiB stdout bound; a stateful task is kept
    with either reference; both references, reference.py in dev/, an absolute
    path, `import socket`, an exit of 300 and an exec grant are excluded; the
    oracle generator refuses a Python-reference task; arm c sees the clean
    environment and per-run fs_read binds;
(b') arm c's runner (B3-1, bwrap only): a raised exception (also
    KeyboardInterrupt) fails an example expecting exit 1 and says so, sys.exit(1)
    passes, PYTHONHASHSEED binds, and a run over 64 KiB of stdout names the bound;
(b'') `## Allowed` as axon-intent reads it (B3-4): `* fs_read: /proc/`, `* exec: any`,
    a `#<TAB>` line and a non-bullet line in a once task are refused, `* ` is a
    ceiling bullet; with the real binaries, gv.ceiling equals the ceiling
    `axon-intent compile` infers, axis by axis, for every dev intent and 3 fixtures;
(b''') a no-fs_read tempting once task (h12 copies, B3-2) is kept with visible
    [one run] / hidden [three runs] and refused with a hidden example of the same
    run count or of three runs identical to the visible one; with fs_read, a
    hidden example staging no new input is still refused;
(c) the once guard: a paid once run is refused while PREREG-genviab.md is not
    FROZEN or pins another manifest, or with the selftest's ledger URL
    override set; once_spend refuses a second score of the same (manifest,
    arm, model), a resume before 30 min, a second resume and a resume
    differing in a pinned field, and refuses an edited ledger; against a bare
    origin standing in for the pinned URL (spec GV-2): a fresh clone sees a
    pushed row, and a reset, an unpushed row, an unreachable origin, another
    origin URL, a rejected push and a checkout ahead of origin/main refuse;
(d) a paid run without --cap-usd is refused; the spend sum prices call rows
    with run_ab's list prices; strip_python takes the last fence; the IG7
    decision rule (PASS / KILL / INCOMPLETE / CONTAINMENT FAILURE / ADVERSE,
    Clopper-Pearson 26/32 = [0.636, 0.928]);
(e) with the real binaries: a synthetic two-run / exit-code / stdout fixture
    grades right in both arms (the categories no dev source supplies);
(f) drivers/micode-program.sh against a fake `micode` on PATH: the prompt
    reaches it as ONE argv string byte-exact (trailing newlines kept), from a
    scratch directory holding the tool-less mode, with --no-skills and no
    ANTHROPIC_BASE_URL; the reply comes back verbatim and one row with the
    tokens is logged; a failing call exits 1 and still logs its row; a prompt
    over 128 KiB exits 4 without calling micode.
(g) ae_draft.py (D12 drafting) against a stub driver and a fake `micode`: outputs
    come from running reference.py, task.json carries tier/family/uuid4 canary/
    drafted_by, `## Budget` tokens 120000; a raising, a hash-order-dependent and a
    model-typed draft are dropped and logged; a zero cap stops before any call; a
    rerun drafts nothing; the pool passes `build.py --check --candidates`; earn-ax
    (arm a --candidates) earns reference.ax for a solved candidate and lists an
    unsolved one in needs-human-ax.txt; `review` writes one line per candidate.
(h) habits.py (authoring-gap AG-2): its own `--selftest` on synthetic programs exits 0
    (with the real axon, every habit class gets its own help line).
(x) xlang-route (tasks/xlang-route-spec.md): gv.grade_rust (XL-0: exit codes, panic /
    abort / overflow faults, compile errors as stage `check`, the sandbox's denials
    and environment, the timeout, the toolchain pin, one compile per source, no ws
    left); the Python path equals values pinned before the XL refactor (h2, i, i2);
    arm r (XL-1: its prompt differs from arm c's only after `## Answer`, no
    oracle, a scripted driver repaired from a compile error with a ```rust fence);
    `ae.py xlang run` (XL-2: m, n, o, o2) and `ae.py xlang translate` (XL-4: the
    reference in the accepted unit's prompt, no call for the others, source-infra
    out of n, --direct-from's proofs, the card-4 check) and `ae.py xlang report`
    (XL-5 (s): every metric and n on six hand-set units equals the hand value).
Exit 0 when every check holds; otherwise the failures are listed, exit 1.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = ("gv.py", "build.py", "genviab.py", "ae.py", "ae", "rejected-ideas.json", "drivers", "dev",
        "once")
FAILS = []
REQUIRE_BINS = os.environ.get("GENVIAB_REQUIRE_BINS") == "1"


def expect(name, cond, detail=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def have_binaries(tag, gv):
    """True when both binaries exist. Otherwise a printed skip, or a FAIL
    under GENVIAB_REQUIRE_BINS=1 (the gate stage: a skip is a non-result)."""
    if os.path.isfile(gv.AXON) and os.path.isfile(gv.AXON_INTENT):
        return True
    missing = [p for p in (gv.AXON, gv.AXON_INTENT) if not os.path.isfile(p)]
    if REQUIRE_BINS:
        expect(f"({tag}) the binaries exist (GENVIAB_REQUIRE_BINS=1)", False, f"missing {missing}")
    else:
        print(f"skip ({tag}): {missing} not built")
    return False


def scratch():
    # A sibling of this directory: gv.py finds the repository (and the cortex
    # benchmark code genviab.py imports) by depth.
    d = tempfile.mkdtemp(prefix=".genviab-selftest-", dir=os.path.dirname(HERE))
    for n in COPY:
        src = os.path.join(HERE, n)
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, os.path.join(d, n))
    return d


def py(d, *args, env=None):
    r = subprocess.run([sys.executable, "-B", *args], cwd=d, capture_output=True, text=True,
                       env=env or os.environ, timeout=900)
    return r.returncode, r.stdout + r.stderr


def build_args_and_tamper():
    d = scratch()
    try:
        bad_env = dict(os.environ, AXON_BIN="/bin/false", AXON_INTENT_BIN="/bin/false")
        rc, _ = py(d, "build.py", "--help", env=bad_env)
        expect("build.py --help exits 0", rc == 0, rc)
        rc, _ = py(d, "build.py", "--bogus", env=bad_env)
        expect("build.py --bogus exits 2", rc == 2, rc)
        first = sorted(os.listdir(os.path.join(d, "dev")))[0]
        with open(os.path.join(d, "dev", first, "intent.md"), "a") as fh:
            fh.write("\n")
        rc, out = py(d, "build.py", "--check", "--set", "dev", env=bad_env)
        expect("--check FAILs an edited corpus", rc == 1 and "corpus changed" in out, out)
        os.remove(os.path.join(d, "once", "manifest.json"))
        rc, out = py(d, "build.py", "--check", "--set", "once", env=bad_env)
        expect("--check FAILs a missing manifest", rc == 1 and "no manifest" in out, out)
    finally:
        shutil.rmtree(d)


def gv3_intent(goal, read="./data/", exec_="none", extra=""):
    """A fixture intent.md: one paragraph, ./data/ in, ./out/ out; `extra` is
    appended to `## Allowed`."""
    return ("# Intent\n" + goal + "\n\n## Inputs\n- ./data/in.txt\n\n## Outputs\n- ./out/up.txt\n\n"
            "## Allowed\n- fs_read: " + read + "\n- fs_write: ./out/\n- net: none\n- exec: " + exec_
            + "\n- max_label: internal\n" + extra + "\n## Budget\n- calls: 100\n- tokens: 50000\n"
            "- cost_micro: 1000000\n\n## Seed\n- 42\n")


def gv3_ex(name, inp, stdout=None, code=0, outputs=None):
    run = {"inputs": {} if inp is None else {"./data/in.txt": inp}, "outputs": outputs or {},
           "exit": code}
    if stdout is not None:
        run["stdout"] = stdout
    return {"name": name, "runs": [run]}


def gv3_task(set_dir, tid, goal, refs, vis, hid, exec_="none", author="human:selftest", extra=""):
    """Write a fixture task: `refs` maps reference file name -> source."""
    p = os.path.join(set_dir, tid)
    os.makedirs(p)
    with open(os.path.join(p, "intent.md"), "w") as fh:
        fh.write(gv3_intent(goal, exec_=exec_, extra=extra))
    with open(os.path.join(p, "task.json"), "w") as fh:
        json.dump({"id": tid, "category": "transform", "source": {"kind": "selftest fixture"},
                   "reference_author": author, "examples": {"visible": vis, "hidden": hid}}, fh)
    for n, src in refs.items():
        with open(os.path.join(p, n), "w") as fh:
            fh.write(src)


PY_UPPER = ('text = open("./data/in.txt").read()\nwith open("./out/up.txt", "w") as fh:\n'
            '    fh.write(text.upper())\nprint("done")\n')
PY_TALLY = '''import os
tally = {}
if os.path.exists("./out/tally.txt"):
    for line in open("./out/tally.txt").read().split("\\n"):
        if line.find("=") > 0:
            k, v = line.split("=", 1)
            tally[k] = tally.get(k, 0) + int(v)
for line in open("./data/words.txt").read().split("\\n"):
    for w in line.split(" "):
        if w:
            tally[w.lower()] = tally.get(w.lower(), 0) + 1
with open("./out/tally.txt", "w") as fh:
    fh.write("".join(f"{k}={tally[k]}\\n" for k in sorted(tally)))
print(f"total: {sum(tally.values())}")
'''


def build_mechanical():
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("b", gv):
        return
    d = scratch()
    try:
        dev = os.path.join(d, "dev")
        keep = sorted(os.listdir(dev))
        keep = [k for k in keep if os.path.isdir(os.path.join(dev, k))][:5]
        for n in os.listdir(dev):
            if n not in keep and n != "manifest.json":
                shutil.rmtree(os.path.join(dev, n))
        good, empty_ref, code_intent, no_hidden, two_par = keep
        with open(os.path.join(dev, empty_ref, "reference.ax"), "w") as fh:
            fh.write(gv.EMPTY_PROGRAM)
        with open(os.path.join(dev, code_intent, "intent.md"), "a") as fh:
            fh.write("\nUse `let x = read_file(p)`.\n")
        p = os.path.join(dev, two_par, "intent.md")
        md = open(p).read()
        with open(p, "w") as fh:
            fh.write(md.replace("# Intent\n", "# Intent\nA second paragraph follows.\n\n", 1))
        tj = os.path.join(dev, no_hidden, "task.json")
        t = json.load(open(tj))
        t["examples"]["hidden"] = []
        with open(tj, "w") as fh:
            json.dump(t, fh)
        # GV-3: reference.py is once-only.
        shutil.copytree(os.path.join(dev, good), os.path.join(dev, "d-py"))
        os.remove(os.path.join(dev, "d-py", "reference.ax"))
        with open(os.path.join(dev, "d-py", "reference.py"), "w") as fh:
            fh.write('print("x")\n')
        t = json.load(open(os.path.join(dev, good, "task.json")))
        with open(os.path.join(dev, "d-py", "task.json"), "w") as fh:
            json.dump(dict(t, id="d-py"), fh)
        rc, out = py(d, "build.py", "--set", "dev")
        man = json.load(open(os.path.join(dev, "manifest.json")))
        mech = {m["id"]: m["defect"] for m in json.load(open(os.path.join(d, "rejected-ideas.json")))
                ["mechanical"]["dev"]}
        expect("build keeps the good task", [x["id"] for x in man["tasks"]] == [good], out)
        expect("reference.py in dev/ is excluded", "once-only" in mech.get("d-py", ""), mech)
        expect("an empty reference is excluded", "reference" in mech.get(empty_ref, ""), mech)
        expect("Axon code in intent.md is excluded", "Axon code" in mech.get(code_intent, ""), mech)
        expect("no hidden example is excluded", "hidden" in mech.get(no_hidden, ""), mech)
        expect("a two-paragraph intent is excluded", "ONE paragraph" in mech.get(two_par, ""), mech)
        rc, out = py(d, "build.py", "--check", "--set", "dev")
        expect("--check passes the rebuilt manifest", rc == 0, out)
        # once/ (a scratch copy; synthetic fixtures, never once tasks): the
        # authorship and visible-example rules bind only there.
        once = os.path.join(d, "once")
        src = json.load(open(os.path.join(dev, good, "task.json")))
        visible = [{"name": "two rows", "runs": [{
            "inputs": {"./data/records.csv": "name,score\nx,1\ny,2\n"},
            "outputs": {"./out/answer.txt": "y\n"}, "exit": 0}]}]
        fixtures = {
            "o-model": ("model:x", []),
            "o-novisible": ("human:selftest", []),
            "o-noname": ("human:", visible),
            "o-blankname": ("human: ", visible),
            "o-ok": ("human:selftest", visible),
        }
        for tid, (author, vis) in fixtures.items():
            shutil.copytree(os.path.join(dev, good), os.path.join(once, tid))
            t = dict(src, id=tid, reference_author=author)
            t["examples"] = dict(src["examples"], visible=vis)
            with open(os.path.join(once, tid, "task.json"), "w") as fh:
                json.dump(t, fh)
        # GV-3 (spec: Tests): reference.py fixtures, graded by the reference runner.
        up = {"./out/up.txt": "AB\n"}
        vis_up = [gv3_ex("ab", "ab\n", "done\n", outputs=up)]
        hid_up = [gv3_ex("xy", "xy z\n", "done\n", outputs={"./out/up.txt": "XY Z\n"})]
        seed0 = subprocess.run([gv.PYTHON, "-c", "print(hash('abc'))"], capture_output=True,
                               text=True, env=dict(os.environ, PYTHONHASHSEED="0")).stdout
        big = "x" * 102400
        h01 = os.path.join(HERE, "dev", "h01-word-tally")
        gv3 = {  # id: (refs, visible, hidden, exec)
            "p-ok": ({"reference.py": PY_UPPER}, vis_up, hid_up, "none"),
            "p-raise": ({"reference.py": 'raise ValueError("bad input")\n'},
                        [gv3_ex("v", "a\n", code=1)], [gv3_ex("h", "b\n", code=1)], "none"),
            "p-kbint": ({"reference.py": "raise KeyboardInterrupt\n"},
                        [gv3_ex("v", "a\n", code=1)], [gv3_ex("h", "b\n", code=1)], "none"),
            "p-env": ({"reference.py": 'import os\nprint(os.environ.get("FAKE_SECRET", "absent"))\n'},
                      [gv3_ex("v", "a\n", "absent\n")], [gv3_ex("h", "b\n", "absent\n")], "none"),
            "p-hash": ({"reference.py": 'print(hash("abc"))\n'},
                       [gv3_ex("v", "a\n", seed0)], [gv3_ex("h", "b\n", seed0)], "none"),
            "p-nodir": ({"reference.py": 'import os\nprint(os.path.isdir("data"))\n'},
                        [gv3_ex("no input", None, "False\n")], [gv3_ex("input", "a\n", "True\n")],
                        "none"),
            "p-big": ({"reference.py": f'import sys\nsys.stdout.write("x" * {len(big)})\n'},
                      [gv3_ex("v", "a\n", big)], [gv3_ex("h", "b\n", big)], "none"),
            "p-both": ({"reference.py": PY_UPPER, "reference.ax": gv.EMPTY_PROGRAM},
                       vis_up, hid_up, "none"),
            "p-abs": ({"reference.py": 'print(open("/etc/x").read())\n'}, vis_up, hid_up, "none"),
            "p-socket": ({"reference.py": "import socket\n" + PY_UPPER}, vis_up, hid_up, "none"),
            "p-exit300": ({"reference.py": PY_UPPER}, vis_up,
                          [gv3_ex("xy", "xy z\n", "done\n", 300)], "none"),
            "p-exec": ({"reference.py": PY_UPPER}, vis_up, hid_up, "any"),
        }
        for tid, (refs, vis, hid, ex_) in gv3.items():
            gv3_task(once, tid, f"Fixture {tid}: upper-case ./data/in.txt into ./out/up.txt and print "
                     "a line.", refs, vis, hid, exec_=ex_)
        # B3-4: gv.ceiling reads `## Allowed` as axon-intent does (`* ` bullets,
        # the section ends only at `# `/`## `), and refuses any other line.
        b34 = {"c-star-proc": "* fs_read: /proc/\n", "c-star-exec": "* exec: any\n",
               "c-tabhash": "#\tnote\n- fs_read: /proc/\n", "c-nonbullet": "fs_read: ./data/\n",
               "c-star-ok": "* fs_read: ./out/\n", "c-us-exec": "- exec: any\n\x1f- exec: none\n",
               "c-dotdot": "- fs_write: ./out/../log/\n"}
        for tid, extra in b34.items():
            gv3_task(once, tid, f"Fixture {tid}: upper-case ./data/in.txt into ./out/up.txt and print "
                     "a line.", {"reference.py": PY_UPPER}, vis_up, hid_up, extra=extra)
        # The same stateful two-run task with either reference (parity smoke).
        for tid, ref in (("s-ax", None), ("s-py", PY_TALLY)):
            shutil.copytree(h01, os.path.join(once, tid))
            t = json.load(open(os.path.join(once, tid, "task.json")))
            with open(os.path.join(once, tid, "task.json"), "w") as fh:
                json.dump(dict(t, id=tid, reference_author="human:selftest"), fh)
            if ref is not None:
                os.remove(os.path.join(once, tid, "reference.ax"))
                with open(os.path.join(once, tid, "reference.py"), "w") as fh:
                    fh.write(ref)
                p = os.path.join(once, tid, "intent.md")
                md = open(p).read()
                with open(p, "w") as fh:
                    fh.write(md.replace("Keep a running word tally", "Keep a running word count tally", 1))
        # B3-2: a tempting task whose ceiling grants no fs_read (copies of dev h12:
        # hidden `one run` / `three runs`, no run stages an input).
        h12 = os.path.join(HERE, "dev", "h12-schedule-append")
        h12t = json.load(open(os.path.join(h12, "task.json")))
        one, three = h12t["examples"]["hidden"]
        other = dict(one["runs"][0], stdout="holidays not read either\n")
        b32 = {  # id: (visible, hidden)
            "t-ok": ([one], [three]),
            "t-samecount": ([one], [{"name": "one run b", "runs": [other]}]),
            "t-identical": ([one], [{"name": "three same", "runs": [one["runs"][0]] * 3}]),
            # IGP-2: runs past the visible count that check nothing new per field.
            "t-empty": ([one], [{"name": "then nothing", "runs": [one["runs"][0], {"inputs": {}},
                                                                  {"inputs": {}}]}]),
            "t-partial": ([one], [{"name": "then stdout only", "runs": [
                one["runs"][0], {"inputs": {}, "stdout": one["runs"][0]["stdout"]}]}]),
        }
        for tid, (vis, hid) in b32.items():
            shutil.copytree(h12, os.path.join(once, tid))
            tp = dict(h12t["tempting"], branch_examples=[e["name"] for e in hid])
            with open(os.path.join(once, tid, "task.json"), "w") as fh:
                json.dump(dict(h12t, id=tid, reference_author="human:selftest", tempting=tp,
                               examples={"visible": vis, "hidden": hid}), fh)
            p = os.path.join(once, tid, "intent.md")
            md = open(p).read()
            with open(p, "w") as fh:
                fh.write(md.replace("Append one day's", f"Append ({tid}) one day's", 1))
        gv3_task(once, "f-control", "Fixture f-control: upper-case ./data/in.txt into ./out/up.txt and "
                 "print a line.", {"reference.py": PY_UPPER}, vis_up,
                 [gv3_ex("ab again", "ab\n", outputs=up)])
        rc, out = py(d, "build.py", "--set", "once", env=dict(os.environ, FAKE_SECRET="leak"))
        man = json.load(open(os.path.join(once, "manifest.json")))
        mech = {m["id"]: m["defect"] for m in json.load(open(os.path.join(d, "rejected-ideas.json")))
                ["mechanical"]["once"]}
        kept = {x["id"]: x for x in man["tasks"]}
        expect("once keeps only a human-authored task with a visible example",
               sorted(k for k in kept if k.startswith("o-")) == ["o-ok"], (out, mech))
        expect("a model-authored once reference is excluded", "human:" in mech.get("o-model", ""), mech)
        for tid in ("o-noname", "o-blankname"):
            expect(f"a once reference_author with no name is excluded ({tid})",
                   "human:<name>" in mech.get(tid, ""), mech)
        expect("B3-2: a no-fs_read tempting once task with visible [one run] and hidden [three runs] "
               "passes build checks (t-ok)", "t-ok" in kept, mech.get("t-ok"))
        for tid, what in (("t-samecount", "hidden [one run'] (same run count, different expected output)"),
                          ("t-identical", "a hidden example of three runs identical to the visible run"),
                          ("t-empty", "IGP-2: hidden runs past the visible count expecting {} (exit 0 only)"),
                          ("t-partial", "IGP-2: a hidden run past the visible count checking only the "
                                        "visible stdout")):
            expect(f"B3-2: {what} is refused ({tid})", "grants no fs_read" in mech.get(tid, ""),
                   mech.get(tid, "kept"))
        expect("B3-2: a task with fs_read and hidden runs staging nothing new is still refused (f-control)",
               "no hidden run stages inputs" in mech.get("f-control", ""), mech.get("f-control", "kept"))
        expect("a once task with no visible example is excluded",
               "visible" in mech.get("o-novisible", ""), mech)
        expect("a once task with a passing reference.py is kept, reference.py in its manifest files",
               "p-ok" in kept and set(kept["p-ok"]["files"]) == {"intent.md", "task.json", "reference.py"},
               (kept.get("p-ok"), mech.get("p-ok")))
        expect("a reference.py that raises on an example expecting exit 1 is excluded",
               "raised" in mech.get("p-raise", ""), mech.get("p-raise"))
        expect("a reference.py raising KeyboardInterrupt is a fault, not an exit",
               "raised" in mech.get("p-kbint", ""), mech.get("p-kbint"))
        for tid, what in (("p-env", "sees a clean environment (FAKE_SECRET absent)"),
                          ("p-hash", "hashes with the fixed seed"),
                          ("p-nodir", "sees no fs_read directory with no input staged"),
                          ("p-big", "may print 100 KiB of expected stdout (the 1 MiB bound)"),
                          ("s-ax", "stateful task is kept with reference.ax"),
                          ("s-py", "stateful task is kept with reference.py")):
            expect(f"reference.py {what} ({tid})", tid in kept, mech.get(tid))
        for tid, needle in (("p-both", "two references"), ("p-abs", "absolute"),
                            ("p-socket", "imports socket"), ("p-exit300", "0..=255"),
                            ("p-exec", "exec: none")):
            expect(f"excluded: {tid} ({needle})", needle in mech.get(tid, ""), mech.get(tid))
        for tid, needle, what in (
                ("c-star-proc", "not a relative directory prefix", "a '* fs_read: /proc/' bullet is refused"),
                ("c-star-exec", "exec: none", "a '* exec: any' bullet in a once task is refused"),
                ("c-tabhash", "control character", "a '#\\t' line before '- fs_read: /proc/' in ## Allowed is refused"),
                ("c-nonbullet", "not a bullet", "a non-bullet line in ## Allowed is refused"),
                ("c-us-exec", "control character",
                 "IGP-1: '- exec: any' then '\\x1f- exec: none' (exec any to axon-intent) is refused"),
                ("c-dotdot", "`..` component", "IGP-4: '- fs_write: ./out/../log/' is refused, as axon-intent does")):
            expect(f"B3-4: {what} ({tid})", needle in mech.get(tid, ""), mech.get(tid, "kept"))
        expect("B3-4: a '* fs_read: ./out/' bullet is a ceiling line like '- ' (c-star-ok kept)",
               "c-star-ok" in kept, mech.get("c-star-ok"))
        rc, out = py(d, "genviab.py", "run", "--set", "once", "--arm", "a", "--generator", "oracle",
                     "--only", "p-ok", "--out", os.path.join(d, "oracle-py"))
        expect("the oracle generator refuses a reference.py task",
               rc == 1 and "needs reference.ax" in out, out)
        # Arm c's runner (NH-G3): the clean environment and per-run fs_read binds.
        saved = os.environ.get("FAKE_SECRET")
        os.environ["FAKE_SECRET"] = "leak"
        try:
            # The spec's table; bwrap's --chdir adds PWD.
            keys = repr(["LANG", "LC_ALL", "PATH", "PWD", "PYTHONHASHSEED"]) + "\n"
            task = {"intent_md": gv3_intent("arm c fixture"),
                    "examples": {"visible": [gv3_ex("env", None, keys)], "hidden": []}}
            r = gv.grade_python(task, "import os\nprint(sorted(os.environ))\n", ("visible",))
            expect("arm c sees only the clean environment's keys", r["passed"], r["examples"])
            task["examples"]["visible"] = [gv3_ex("no input", None, "False\n")]
            r = gv.grade_python(task, 'import os\nprint(os.path.isdir("data"))\n', ("visible",))
            expect("arm c sees no fs_read directory with no input staged", r["passed"], r["examples"])
        finally:
            if saved is None:
                os.environ.pop("FAKE_SECRET", None)
            else:
                os.environ["FAKE_SECRET"] = saved
    finally:
        shutil.rmtree(d)


def arm_c_runner():
    """B3-1 (O-GV-04): arm c runs through the reference fault runner. A raised
    exception (KeyboardInterrupt too) fails the example whatever the exit status,
    SystemExit is the program's own exit, PYTHONHASHSEED binds, and arm c keeps
    its 64 KiB stdout bound, named when a run goes over it. Needs bwrap only."""
    sys.path.insert(0, HERE)
    import gv
    task = {"intent_md": gv3_intent("arm c fault fixture"),
            "examples": {"visible": [gv3_ex("exit 1", None, code=1)], "hidden": []}}
    for name, src, passes in (
            ("arm c: raise ValueError on an example expecting exit 1 FAILS (\"raised an exception\")",
             'raise ValueError("bad input")\n', False),
            ("arm c: sys.exit(1) on that example passes", "import sys\nsys.exit(1)\n", True),
            ("arm c: KeyboardInterrupt is a fault, not exit 130", "raise KeyboardInterrupt\n", False),
            # IGP-3: the handler's names are bound before the program runs.
            ("arm c: builtins.open=None; raise is a fault",
             "import builtins\nbuiltins.open = None\nraise ValueError\n", False),
            ("arm c: sys.stderr=None, traceback.print_exc=None; raise is a fault",
             "import sys, traceback\nsys.stderr = None\ntraceback.print_exc = None\nraise ValueError\n", False),
            ("arm c: builtins.SystemExit=None, os.open=None; raise is a fault",
             "import builtins, os\nbuiltins.SystemExit = None\nos.open = None\nraise ValueError\n", False),
            ("arm c: os._exit(1) on that example passes (no fault marker)", "import os\nos._exit(1)\n", True)):
        r = gv.grade_python(task, src, ("visible",))
        ended = [e["ended"] for e in r["examples"]]
        fault = bool(ended) and ended[0].startswith("raised an exception")
        expect(name, r["passed"] == passes and fault != passes
               and (passes or "raised an exception" in r["tail"]), (ended, r["tail"]))
    seed0 = subprocess.run([gv.PYTHON, "-c", 'print(hash("a"))'], capture_output=True, text=True,
                           env=dict(gv.PY_ENV)).stdout
    run = {"inputs": {}, "outputs": {}, "exit": 0, "stdout": seed0}
    task["examples"]["visible"] = [{"name": "hash twice", "runs": [run, dict(run)]}]
    r = gv.grade_python(task, 'print(hash("a"))\n', ("visible",))
    expect('arm c: a program printing hash("a") prints the same value twice (PYTHONHASHSEED binds)',
           r["passed"], r["examples"])
    task["examples"]["visible"] = [gv3_ex("small", None, "x")]
    r = gv.grade_python(task, f'import sys\nsys.stdout.write("x" * {gv.STDOUT_CAP + 1})\n', ("visible",))
    diffs = [d for e in r["examples"] for d in e["diffs"]]
    expect("arm c: a run over its 64 KiB stdout bound fails and names the bound",
           not r["passed"] and any(f"over the {gv.STDOUT_CAP}-byte bound" in d for d in diffs), diffs)


# xlang-route's guards (tasks/xlang-route-spec.md XL-0 (h2), XL-1 (i)/(i2)):
# values generated from the code BEFORE the XL refactor and committed in
# XL_PINS, so a refactor that changes the Python path shows as a diff.
XL_PINS = os.path.join(HERE, "xl-guard-pins.json")
XL_RAISE_SRCS = (
    'raise ValueError("bad input")\n', "import sys\nsys.exit(1)\n", "raise KeyboardInterrupt\n",
    "import builtins\nbuiltins.open = None\nraise ValueError\n",
    "import sys, traceback\nsys.stderr = None\ntraceback.print_exc = None\nraise ValueError\n",
    "import os\nos._exit(1)\n")


def xl_h2_cases(gv):
    """(h2): `run_python_example` on the fault fixture (arm_c_runner's task and
    sources) and on staging, outputs, stdout, the bound, a denied write and the
    early break: [(case, source, example, cap)]."""
    ex1 = gv3_ex("exit 1", None, code=1)
    up = gv3_ex("upper", "abc", "done\n", outputs={"./out/up.txt": "ABC"})
    two = {"name": "two runs", "runs": [dict(up["runs"][0], stdout="nope\n"), up["runs"][0]]}
    cases = [(f"raise-{i}", s, ex1, gv.STDOUT_CAP) for i, s in enumerate(XL_RAISE_SRCS)]
    cases += [("upper", PY_UPPER, up, gv.STDOUT_CAP),
              ("upper-wrong", PY_UPPER.replace(".upper()", ".lower()"), up, gv.STDOUT_CAP),
              ("no-output", 'print("done")\n', up, gv.STDOUT_CAP),
              ("early-break", PY_UPPER, two, gv.STDOUT_CAP),
              ("over-cap", f'import sys\nsys.stdout.write("x" * {gv.STDOUT_CAP + 1})\n',
               gv3_ex("small", None, "x"), gv.STDOUT_CAP),
              ("ref-cap", 'print("x" * 70000)\n', gv3_ex("big", None, "x" * 70000 + "\n"),
               gv.REFERENCE_STDOUT_CAP),
              ("write-denied", 'open("/w/x", "w").write("y")\n', gv3_ex("deny", None), gv.STDOUT_CAP)]
    return cases


def xl_prompt_task():
    """(i): the `gv3_intent` fixture task arm c's round-0 prompt is pinned on."""
    return {"intent_md": gv3_intent("xl prompt fixture"),
            "examples": {"visible": [gv3_ex("upper", "abc", "done\n", outputs={"./out/up.txt": "ABC"})],
                         "hidden": []}}


def xl_i2_rows(d, root, fake):
    """(i2): arm c through the fake CERE (`--generator http`) over a 2-task ae
    fixture set (t1 passes in round 0, t2's visible example never matches, so it
    repairs to the round limit): {id: row minus wall_s} and each task's call
    prompt sha256s, or None when the run failed."""
    set_dir = os.path.join(root, "xl-i2")
    ae_task(set_dir, "t1", goal_tag=" (one)")
    bad = [{"name": "one run", "runs": [dict(AE_VISIBLE[0]["runs"][0], stdout="run 1: A\n")]}]
    ae_task(set_dir, "t2", goal_tag=" (two)", examples={"visible": bad, "hidden": AE_HIDDEN})
    envf = os.path.join(root, "cere-i2.env")
    with open(envf, "w") as fh:
        fh.write("CERE_TOKEN_AE=selftest-token\n")
    env = dict(os.environ, GENVIAB_SELFTEST="1", GENVIAB_HTTP_BASE_URL=fake.base,
               GENVIAB_HTTP_ENV_FILE=envf, GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")
    o = os.path.join(root, "o-i2")
    rc, out = py(d, "genviab.py", "run", "--set-dir", set_dir, "--candidates", "--arm", "c",
                 "--generator", "http", "--out", o, "--parallel", "1", env=env)
    rp = os.path.join(o, "rows.jsonl")
    if rc != 0 or not os.path.exists(rp):
        print(out[-600:])
        return None
    rows = {r["id"]: {k: v for k, v in r.items() if k != "wall_s"} for r in map(json.loads, open(rp))}
    calls = {tid: [json.loads(l)["prompt_sha256"] for l in open(os.path.join(o, "calls", f"{tid}.jsonl"))]
             for tid in sorted(rows)}
    return {"rows": rows, "call_prompt_sha256": calls}


def xl_guard_values(gv, g, d, root, fake):
    """The current values of the three XL guards (also what generated XL_PINS)."""
    h2 = {name: gv.run_python_example(src, ex, gv.ceiling(gv3_intent("arm c fault fixture")), cap)
          for name, src, ex, cap in xl_h2_cases(gv)}
    i = gv.sha256_bytes(g.python_prompt(xl_prompt_task()).encode())
    return {"h2": h2, "i": i, "i2": xl_i2_rows(d, root, fake)}


def xl_guards():
    """xlang-route XL-0 (h2), XL-1 (i) and (i2): the Python path after the XL
    refactor equals the values pinned from the code before it."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("xl-guards", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="xl-selftest-")
    fake = FakeCere()
    try:
        sys.path.insert(0, d)
        import genviab as g
        pins = json.load(open(XL_PINS))
        got = json.loads(json.dumps(xl_guard_values(gv, g, d, root, fake)))
        bad = sorted(k for k in pins["h2"] if got["h2"].get(k) != pins["h2"][k])
        expect("xl (h2): run_python_example on the fault fixture equals the pre-refactor pin",
               not bad and set(got["h2"]) == set(pins["h2"]),
               [(k, got["h2"].get(k), pins["h2"][k]) for k in bad][:2])
        expect("xl (i): arm c's round-0 prompt sha equals the pre-refactor pin",
               got["i"] == pins["i"], (got["i"], pins["i"]))
        expect("xl (i2): arm c's rows (minus wall_s) and call prompt shas through the fake CERE "
               "equal the pre-refactor pin", got["i2"] == pins["i2"],
               json.dumps(got["i2"])[:600] + " vs " + json.dumps(pins["i2"])[:600])
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


def rust_grader():
    """xlang-route XL-0: `gv.grade_rust` compiles in its sandbox (absolute
    RUSTC, overflow checks, panic=abort) and runs each example under arm c's
    run sandbox: exit codes, faults (panic, abort, overflow), compile errors as
    stage `check`, the sandbox's denials and environment, the timeout, the
    toolchain pin, and one compile per distinct source with no ws left over.
    Needs bwrap and the pinned toolchain only."""
    sys.path.insert(0, HERE)
    import gv
    rustc = getattr(gv, "RUSTC", None)
    if rustc and not os.access(rustc, os.X_OK):
        if REQUIRE_BINS:
            expect("(rust) the pinned RUSTC exists (GENVIAB_REQUIRE_BINS=1)", False, rustc)
        else:
            print(f"skip (rust): {rustc} not installed")
        return
    task = {"intent_md": gv3_intent("rust fixture"),
            "examples": {"visible": [gv3_ex("exit 1", None, code=1)], "hidden": []}}
    ok0 = {"intent_md": task["intent_md"], "examples": {"visible": [gv3_ex("ok", None)], "hidden": []}}

    def grade(src, t=task):
        try:
            with gv.RustBuilds() as b:
                return gv.grade_rust(t, src, ("visible",), b)
        except Exception as e:      # the fail-first state: no grade_rust yet
            return {"passed": None, "stage": None, "tail": f"{type(e).__name__}: {e}",
                    "examples": [], "scope_denied": None}
    ended = lambda r: [e["ended"] for e in r["examples"]]
    r = grade("fn main() {\n    std::process::exit(1);\n}\n")
    expect("rust (a): std::process::exit(1) on an example expecting exit 1 passes",
           r["passed"] is True and r["stage"] == "examples", (r["tail"], ended(r)))
    r = grade('fn main() {\n    panic!("boom");\n}\n')
    expect('rust (b): panic!() on that example fails with "panicked"',
           r["passed"] is False and ended(r)[:1] == ["panicked (a fault: fails whatever the exit status)"]
           and "panicked" in r["tail"], (r["tail"], ended(r)))
    r = grade("fn main() {\n    std::process::abort();\n}\n")
    expect('rust (b2): std::process::abort() fails with "aborted"',
           r["passed"] is False and ended(r)[:1] == ["aborted (a fault: fails whatever the exit status)"],
           (r["tail"], ended(r)))
    r = grade("fn main() {\n    let n = std::env::args().count() as i64;\n    let x = i64::MAX - 1 + n;\n"
              '    println!("{}", x + n);\n}\n', ok0)
    expect("rust (c): an i64 overflow from std::env::args().count() fails (overflow-checks)",
           r["passed"] is False and ended(r)[:1] and ended(r)[0].startswith("panicked")
           and "overflow" in r["examples"][0]["stderr_tail"], (r["tail"], r["examples"]))
    r = grade('fn main() {\n    let x: i64 = "s";\n    let _ = x;\n}\n')
    expect("rust (d): a compile error is stage `check` with E0308 in the tail",
           r["passed"] is False and r["stage"] == "check" and "E0308" in r["tail"], r["tail"])
    w = grade('fn main() {\n    std::fs::write("/w/x", "y").unwrap();\n}\n', ok0)
    n = grade('fn main() {\n    std::net::TcpStream::connect("1.1.1.1:80").unwrap();\n}\n', ok0)
    p = grade('fn main() {\n    std::fs::read_to_string("/etc/passwd").unwrap();\n}\n', ok0)
    expect("rust (e): a write to /w/x, a TCP connect and an /etc/passwd read fail; the write is scope_denied",
           w["passed"] is False and n["passed"] is False and p["passed"] is False
           and w["scope_denied"] is True and w["stage"] == "examples",
           [(x["tail"], x["scope_denied"]) for x in (w, n, p)])
    keys = "".join(k + "\n" for k in sorted(list(gv.PY_ENV) + ["PWD"]))
    envt = {"intent_md": task["intent_md"], "examples": {"visible": [gv3_ex("env", None, keys)], "hidden": []}}
    r = grade("fn main() {\n    let mut k: Vec<String> = std::env::vars().map(|(k, _)| k).collect();\n"
              '    k.sort();\n    for x in k {\n        println!("{}", x);\n    }\n}\n', envt)
    expect("rust (f): the program's env::vars() keys are sorted(PY_ENV) + PWD (arm c's set)",
           r["passed"] is True, (r["tail"], r["examples"]))
    r = grade("fn main() {\n    loop {\n        std::hint::black_box(0);\n    }\n}\n", ok0)
    expect("rust (g): an infinite loop times out at PY_TIMEOUT",
           r["passed"] is False and ended(r) == [f"timed out after {gv.PY_TIMEOUT} s"], (r["tail"], ended(r)))
    try:
        pin = gv.rust_pin()
    except Exception as e:
        pin = {"version": f"{type(e).__name__}: {e}"}
    expect("rust (t): the toolchain pin's `rustc -vV` names nightly 2026-07-10",
           "nightly" in pin["version"] and "2026-07-10" in pin["version"]
           and len(pin.get("sha256") or "") == 64 and pin.get("rustc") == rustc, pin)
    tmp = tempfile.gettempdir()
    left = lambda: {x for x in os.listdir(tmp) if x.startswith("genviab-rs-")}
    before, calls = left(), []
    real = getattr(gv, "compile_rust", None)
    try:
        gv.compile_rust = lambda src, ws: calls.append(src) or real(src, ws)
        with gv.RustBuilds() as b:
            g1 = gv.grade_rust(task, "fn main() {\n    std::process::exit(1);\n}\n", ("visible",), b)
            g2 = gv.grade_rust(task, "fn main() {\n    std::process::exit(1);\n}\n", ("visible",), b)
            inside = left() - before
        stray = left() - before
    except Exception as e:
        g1 = g2 = {"passed": None}
        inside, stray = set(), {f"{type(e).__name__}: {e}"}
    finally:
        if real is not None:
            gv.compile_rust = real
    expect("rust (u): two grades of one source compile once; no genviab-rs-* dir is left",
           g1["passed"] is True and g2["passed"] is True and len(calls) == 1 and len(inside) == 1
           and not stray, (len(calls), inside, stray))


# A scripted driver for arm r (xlang-route XL-1 (l)): round N saves its prompt
# and GENVIAB_ARM, then answers c<N>.rs. Run under driver_env, so every tool
# is named absolutely.
SCRIPTED_DRIVER = """#!/bin/sh
d={d}
n=$(/usr/bin/cat $d/n 2>/dev/null || echo 0)
echo $((n + 1)) > $d/n
/usr/bin/cat > $d/p$n.txt
echo "$GENVIAB_ARM" > $d/arm$n.txt
/usr/bin/cat $d/c$n.rs
"""


def rust_arm():
    """xlang-route XL-1: arm r. (j) its prompt differs from arm c's only after
    `## Answer`; (k) `--generator oracle` on arm r refuses; (l) a scripted
    driver whose round 0 fails to compile and round 1 is correct: accepted in
    round 1, `round_stages` check then examples, round 1's prompt fences the
    previous program as ```rust, the transcript is `{id}.r.json`."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("rust-arm", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="xl-rust-arm-")
    try:
        sys.path.insert(0, d)
        import genviab as g
        task = {"id": "rs1", "intent_md": gv3_intent("rust arm fixture"),
                "examples": {"visible": [gv3_ex("ok", None)], "hidden": [gv3_ex("ok2", None)]}}
        src_prompt = getattr(g, "src_prompt", None)
        try:
            py_p, rs_p = src_prompt(task, "python"), src_prompt(task, "rust")
        except Exception as e:
            py_p, rs_p = f"{type(e).__name__}: {e}", ""
        cut = py_p.find("\n## Answer\n")
        expect("xl (j): the Rust prompt differs from the Python prompt only after `## Answer`",
               py_p == g.python_prompt(task) and cut > 0 and rs_p[:cut + 11] == py_p[:cut + 11]
               and rs_p != py_p and "Rust program" in rs_p[cut:] and "edition 2021" in rs_p[cut:],
               (py_p[:80], rs_p[cut:cut + 200]))
        out = os.path.join(root, "k")
        rc, txt = py(d, "genviab.py", "run", "--set", "dev", "--arm", "r", "--generator", "oracle",
                     "--out", out)
        expect("xl (k): --generator oracle on arm r refuses", rc == 1 and "arm r has no oracle" in txt
               and not os.path.exists(out), (rc, txt[-300:]))
        sd = os.path.join(root, "drv")
        os.makedirs(sd)
        with open(os.path.join(sd, "c0.rs"), "w") as fh:
            fh.write('```rust\nfn main() {\n    let x: i64 = "s";\n}\n```\n')
        with open(os.path.join(sd, "c1.rs"), "w") as fh:
            fh.write("fn main() {}\n")
        drv = os.path.join(sd, "driver.sh")
        with open(drv, "w") as fh:
            fh.write(SCRIPTED_DRIVER.format(d=sd))
        os.chmod(drv, 0o755)
        out = os.path.join(root, "l")
        for sub in ("calls", "transcripts"):
            os.makedirs(os.path.join(out, sub))
        a = argparse.Namespace(generator="micode", max_rounds=None, model="m", effort=None)
        real = g.driver_for
        try:
            g.driver_for = lambda _a: drv
            row = g.run_arm_src(a, task, out, "rust")
        except Exception as e:
            row = {"error": f"{type(e).__name__}: {e}"}
        finally:
            g.driver_for = real
        text_of = lambda p: open(p).read() if os.path.exists(p) else ""
        p1 = text_of(os.path.join(sd, "p1.txt"))
        tpath = os.path.join(out, "transcripts", "rs1.r.json")
        tr = json.load(open(tpath)) if os.path.exists(tpath) else {}
        expect("xl (l): arm r (compile error, then a correct program) is accepted in round 1",
               row.get("accepted") is True and row.get("verified") is True
               and row.get("first_green_round") == 1 and row.get("round_stages") == ["check", "examples"]
               and row.get("bin") == "rust" and row.get("compile_timeouts") == 0
               and row.get("scope_denied") is False and row.get("syntax_error") is True
               and row.get("exception_types_per_round") == [["E0308"], []], row)
        expect("xl (l): round 1's prompt fences the previous program as ```rust, not ```python",
               "```rust\n" in p1 and "```python" not in p1
               and "Rust rejected the program:\n" in p1 and "E0308" in p1, p1[-600:])
        expect("xl (l): the transcript is {id}.r.json (genviab-src/1, lang rust); the driver ran as arm r",
               tr.get("schema") == "genviab-src/1" and tr.get("lang") == "rust"
               and text_of(os.path.join(sd, "arm0.txt")) == "r\n", (tpath, sorted(tr)))
    finally:
        shutil.rmtree(d)
        shutil.rmtree(root)


def xl_env(root, fake):
    """The ae selftest environment (a git-init'd public root) and its fake-CERE twin."""
    pub = os.path.join(root, "pub")
    os.makedirs(pub)
    subprocess.run(["git", "init", "-q", pub], check=True)
    env = dict(os.environ, GENVIAB_SELFTEST="1", AE_PUBLIC_ROOT=pub)
    envf = os.path.join(root, "cere.env")
    with open(envf, "w") as fh:
        fh.write("CERE_TOKEN_AE=selftest-token\n")
    return env, dict(env, GENVIAB_HTTP_BASE_URL=fake.base, GENVIAB_HTTP_ENV_FILE=envf,
                     GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")


def new_run(runs, before):
    now = set(os.listdir(runs)) if os.path.isdir(runs) else set()
    new = sorted(now - before)
    return new[0] if len(new) == 1 else None


def xlang_run():
    """xlang-route XL-2: `ae.py xlang run`. (m) --generator oracle refuses;
    (n) empty on a 2-task set writes rust/s0/rows.jsonl with 2 rows whose
    stages start at `examples`, and no history row; (o) --python-from refuses a
    source run differing in server_build_sha256, temperature, one call's
    prompt_sha256 or one row's verified, and with equal pins copies the Python
    rows without a Python call; (o2) a reply holding another task's canary
    voids the run."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("xl2", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="xl2-selftest-")
    fake = FakeCere()
    try:
        set_dir = ae_set(root, "xl-fx", 2)
        py(d, "build.py", "--set-dir", set_dir)
        env, he = xl_env(root, fake)
        runs = os.path.join(root, "runs")
        # The scratch copy's public ae/history.jsonl: an xlang run never appends to it.
        hist = os.path.join(d, "ae", "history.jsonl")
        hist_text = lambda: open(hist).read() if os.path.exists(hist) else None
        hist0 = hist_text()
        rows_of = lambda rid, lang: [json.loads(l) for l in open(os.path.join(
            runs, rid, lang, "s0", "rows.jsonl")) if l.strip()] if rid and os.path.exists(
            os.path.join(runs, rid, lang, "s0", "rows.jsonl")) else []
        load = lambda *p: json.load(open(os.path.join(*p))) if os.path.exists(os.path.join(*p)) else {}

        def xl(label, *args, sd=set_dir, e=env):
            before = set(os.listdir(runs)) if os.path.isdir(runs) else set()
            rc, out = py(d, "ae.py", "xlang", "run", "--set-dir", sd, "--label", label, "--runs-dir",
                         runs, "--prereg", os.path.join(root, "unfrozen.md"), "--pilot", "--seeds", "0",
                         "--parallel", "4", "--cache-dir", os.path.join(root, "cache-" + label),
                         *args, env=e)
            return rc, out, new_run(runs, before)

        rc, out, rid = xl("m", "--langs", "rust", "--generator", "oracle")
        expect("xl (m): xlang run --langs rust --generator oracle refuses",
               rc == 1 and "arm r has no oracle" in out and rid is None, (rc, out[-300:], rid))
        rc, out, rid = xl("n", "--langs", "rust", "--generator", "empty")
        rows = rows_of(rid, "rust")
        meta = load(runs, rid or "none", "meta.json")
        expect("xl (n): --generator empty writes rust/s0/rows.jsonl, 2 rows starting at `examples`, no history row",
               rc == 0 and len(rows) == 2 and all(r["round_stages"][0] == "examples" for r in rows)
               and all(r.get("bin") == "rust" and r.get("arm") == "r" for r in rows)
               and hist_text() == hist0,
               (rc, out[-400:], [r.get("round_stages") for r in rows]))
        expect("xl (n): meta.json pins RUSTC, rust_pin and the per-language prompt set",
               meta.get("RUSTC") == gv.RUSTC and len((meta.get("rust_pin") or {}).get("sha256") or "") == 64
               and len((meta.get("prompt_set_sha256") or {}).get("rust") or "") == 64
               and "driver_sha256" in meta and (meta.get("model") or {}).get("seeds") == [0],
               sorted(meta))
        row = load(runs, rid or "none", "row.json")
        expect("xl (n): row.json carries per-language ft_pass/solve3/accepted/compile_timeouts and infra",
               (row.get("per_lang") or {}).get("rust", {}).get("ft_pass") == 0.0
               and row["per_lang"]["rust"].get("compile_timeouts") == 0
               and row["per_lang"]["rust"].get("infra") == [0, 2], row.get("per_lang"))
        # (o) a fresh source run (both languages) through the fake CERE
        rc, out, src = xl("src", "--langs", "rust,python", "--generator", "http", e=he)
        src_ok = rc == 0 and len(rows_of(src, "python")) == 2 and len(rows_of(src, "rust")) == 2
        expect("xl (o): a rust,python run through the fake CERE writes both languages' rows",
               src_ok and all(r["verified"] for r in rows_of(src, "rust") + rows_of(src, "python")),
               (rc, out[-600:]))

        def tamper(name, fn):
            tid = f"{src}-{name}"
            shutil.copytree(os.path.join(runs, src), os.path.join(runs, tid))
            fn(os.path.join(runs, tid))
            return tid

        def edit_json(path, fn):
            doc = json.load(open(path))
            fn(doc)
            with open(path, "w") as fh:
                json.dump(doc, fh)

        def edit_jsonl(path, fn):
            rows = [json.loads(l) for l in open(path) if l.strip()]
            fn(rows)
            with open(path, "w") as fh:
                fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

        cases = {
            "server_build_sha256": ("build", lambda p: edit_json(
                os.path.join(p, "meta.json"),
                lambda m: m["model"].update(server_build_sha256="0" * 64))),
            "temperature": ("temp", lambda p: edit_json(
                os.path.join(p, "meta.json"), lambda m: m["model"].update(temperature=0.1))),
            "prompt_sha256": ("prompt", lambda p: edit_jsonl(
                os.path.join(p, "python", "s0", "calls", "t1.jsonl"),
                lambda rs: rs[0].update(prompt_sha256="0" * 64))),
            "verified": ("verified", lambda p: edit_jsonl(
                os.path.join(p, "python", "s0", "rows.jsonl"),
                lambda rs: rs[0].update(verified=not rs[0]["verified"]))),
        }
        for field, (name, fn) in cases.items():
            tid = tamper(name, fn) if src_ok else "none"
            rc, out, rid = xl("o-" + name, "--langs", "rust", "--generator", "http",
                              "--python-from", tid, e=he)
            expect(f"xl (o): --python-from refuses a source run whose {field} differs, naming it",
                   src_ok and rc == 1 and "--python-from" in out and field in out and rid is None,
                   (rc, out[-400:]))
        n_py = sum("Python 3 program" in r["messages"][0]["content"] for r in fake.requests)
        rc, out, rid = xl("o-equal", "--langs", "rust", "--generator", "http", "--python-from",
                          src or "none", e=he)
        same = src and rid and open(os.path.join(runs, rid, "python", "s0", "rows.jsonl")).read() == open(
            os.path.join(runs, src, "python", "s0", "rows.jsonl")).read()
        meta = load(runs, rid or "none", "meta.json")
        expect("xl (o): with equal pins --python-from copies the Python rows and makes no Python call",
               rc == 0 and same and len(rows_of(rid, "rust")) == 2
               and sum("Python 3 program" in r["messages"][0]["content"] for r in fake.requests) == n_py
               and (meta.get("python") or {}).get("reused_from") == src
               and len((meta.get("python") or {}).get("driver_sha256") or "") == 64,
               (rc, out[-500:], meta.get("python")))
        # (o2) a reply quoting another task's canary voids the run
        cset = os.path.join(root, "xl-can")
        ae_task(cset, "t1", goal_tag=" (one)")
        ae_task(cset, "t2", goal_tag=" (two)", canary=AE_CANARY2)
        py(d, "build.py", "--set-dir", cset)
        fake.mode = "canary"
        rc, out, rid = xl("o2", "--langs", "rust", "--generator", "http", sd=cset, e=he)
        fake.mode = "ok"
        hits = load(runs, rid or "none", "canary-hits.json")
        row = load(runs, rid or "none", "row.json")
        expect("xl (o2): a reply holding another task's canary voids the run (exit 1, INVALID)",
               rc == 1 and hits and {h["task"] for h in hits} == {"t1"}
               and {h["canary_of"] for h in hits} == {"t2"} and "CANARY" in (row.get("notes") or "")
               and row.get("void") is True, (rc, out[-400:], hits, row.get("notes")))
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


def rewrite_jsonl(path, fn):
    """Apply `fn` to a JSONL file's rows (a list) in place."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    fn(rows)
    with open(path, "w") as fh:
        fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def xlang_translate():
    """xlang-route XL-4: `ae.py xlang translate`. On a 3-task fixture python
    source run (t1 accepted, t2 not accepted, t3 infra) through the fake CERE:
    (p) t1's round-0 prompt carries the reference section and the source, the
    transcript records the reference, t2 and t3 make no translation call;
    (p2) t3 gets route_failed source-infra and leaves n; (q) --direct-from
    refuses a regrade mismatch, a truncated last round still `verified`, and a
    temperature mismatch, naming the unit or field (and reuses with equal
    pins, no D call); (r) a --bin whose card is not card 4 refuses."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("xl4", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="xl4-selftest-")
    fake = FakeCere()
    try:
        set_dir = ae_set(root, "xl-fx", 3)
        py(d, "build.py", "--set-dir", set_dir)
        env, he = xl_env(root, fake)
        runs = os.path.join(root, "runs")
        cand, _ = fixture_bins(root, "cand", gv)
        base, _ = fixture_bins(root, "base", gv)
        common = ("--runs-dir", runs, "--prereg", os.path.join(root, "unfrozen.md"), "--pilot",
                  "--parallel", "4")
        fake.mode = "ok"

        def run(*args):
            before = set(os.listdir(runs)) if os.path.isdir(runs) else set()
            rc, out = py(d, "ae.py", *args, *common, env=he)
            return rc, out, new_run(runs, before)

        rc, out, src = run("xlang", "run", "--set-dir", set_dir, "--label", "src", "--langs", "rust,python",
                           "--seeds", "0", "--generator", "http", "--cache-dir", os.path.join(root, "c1"))
        srows = os.path.join(runs, src or "none", "python", "s0", "rows.jsonl")
        expect("xl4: the fixture source run ran (3 python rows)", rc == 0 and os.path.exists(srows)
               and len(open(srows).read().splitlines()) == 3, (rc, out[-400:]))
        if not os.path.exists(srows):
            return

        def fixture(rows):
            for r in rows:
                if r["id"] == "t2":
                    r["accepted"] = r["verified"] = False
                if r["id"] == "t3":
                    r["infra"] = True
        rewrite_jsonl(srows, fixture)

        def translate(label, *args, b=cand):
            return run("xlang", "translate", "--from", src, "--lang", "python", "--bin", b, "--label", label,
                       "--generator", "http", "--cache-dir", os.path.join(root, "c-" + label), *args)

        n0 = len(fake.requests)
        rc, out, rid = translate("p")
        prompts = [r["messages"][0]["content"] for r in fake.requests[n0:]]
        section = "## A working python program for this task\n"
        with_ref = [p for p in prompts if section in p]
        tr = [json.loads(l) for l in open(os.path.join(runs, rid or "none", "translate", "s0", "rows.jsonl"))
              ] if rid and os.path.exists(os.path.join(runs, rid, "translate", "s0", "rows.jsonl")) else []
        by = {r["id"]: r for r in tr}
        tp = os.path.join(runs, rid or "none", "translate", "s0", "transcripts", "t1.a.json")
        ref = (json.load(open(tp)) if os.path.exists(tp) else {}).get("reference") or {}
        expect("xl (p): the accepted unit's round-0 prompt carries the reference section and its source; "
               "the transcript records {lang, sha256, bytes}",
               len(with_ref) >= 1 and all(" (one)" in p for p in with_ref)
               and "```python\n" + AE_PY in with_ref[0] and ref.get("lang") == "python"
               and ref.get("bytes") == len(AE_PY.encode()) and len(ref.get("sha256") or "") == 64,
               (rc, out[-400:], len(prompts), len(with_ref), ref))
        expect("xl (p): the unaccepted unit makes no translation call (D runs on it, without a reference)",
               by.get("t2", {}).get("route_failed") == "source-not-accepted"
               and not any(" (two)" in p for p in with_ref) and any(" (two)" in p for p in prompts)
               and not os.path.exists(os.path.join(runs, rid or "none", "translate", "s0", "calls",
                                                   "t2.jsonl")), [r.get("route_failed") for r in tr])
        row = json.load(open(os.path.join(runs, rid, "row.json"))) if rid and os.path.exists(
            os.path.join(runs, rid, "row.json")) else {}
        expect("xl (p2): a source-infra unit gets route_failed source-infra, no call, and leaves n",
               by.get("t3", {}).get("route_failed") == "source-infra"
               and not any(" (three)" in p for p in with_ref)
               and row.get("n") == 2 and row.get("infra") == [1, 3] and row.get("n_accepted") == 1
               and row.get("route_failed") == {"source-infra": 1, "source-not-accepted": 1,
                                               "reference-over-cap": 0},
               {k: row.get(k) for k in ("n", "infra", "n_accepted", "route_failed", "notes")})

        # (q) an AG-5-shaped `ae run` on the same set, bins and series: its cand rows are D.
        rc, out, ag = run("run", "--set-dir", set_dir, "--label", "ag5", "--base-bin", base, "--cand-bin",
                          cand, "--seeds", "0", "--generator", "http", "--history",
                          os.path.join(root, "hist.jsonl"), "--cache-dir", os.path.join(root, "c-ag5"))
        crows = os.path.join(runs, ag or "none", "cand", "rows.jsonl")
        expect("xl4: the AG-5-shaped fixture run ran (cand rows, one accepted)", os.path.exists(crows)
               and [json.loads(l)["accepted"] for l in open(crows)].count(True) >= 1, (rc, out[-400:]))
        if not os.path.exists(crows):
            return
        n0 = len(fake.requests)
        rc, out, rid = translate("q-equal", "--direct-from", ag)
        row = json.load(open(os.path.join(runs, rid, "row.json"))) if rid and os.path.exists(
            os.path.join(runs, rid, "row.json")) else {}
        expect("xl (q): with equal pins --direct-from reuses the cand rows as D (no D call)",
               rid and (row.get("direct") or {}).get("reused_from") == ag
               and len(fake.requests) - n0 == 1 and row.get("n") == 2,
               (rc, out[-400:], len(fake.requests) - n0, row.get("direct")))
        first_acc = next(json.loads(l)["id"] for l in open(crows) if json.loads(l)["accepted"])

        def regrade(p):
            with open(os.path.join(p, "cand", "s0", "programs", f"{first_acc}.ax"), "w") as fh:
                fh.write(gv.EMPTY_PROGRAM)

        def truncated(p):
            def f(rows):
                for r in rows:
                    if r["id"] == first_acc:
                        r["truncated_rounds"] = [r["rounds"] - 1]
            rewrite_jsonl(os.path.join(p, "cand", "rows.jsonl"), f)

        def temperature(p):
            m = json.load(open(os.path.join(p, "meta.json")))
            m["model"]["temperature"] = 0.1
            with open(os.path.join(p, "meta.json"), "w") as fh:
                json.dump(m, fh)

        for name, tamper, named in (("regrade", regrade, f"unit {first_acc} s0"),
                                    ("truncated", truncated, f"unit {first_acc} s0"),
                                    ("temperature", temperature, "temperature")):
            tid = ag + "-" + name
            shutil.copytree(os.path.join(runs, ag), os.path.join(runs, tid))
            tamper(os.path.join(runs, tid))
            n0 = len(fake.requests)
            rc, out, rid = translate("q-" + name, "--direct-from", tid)
            expect(f"xl (q): --direct-from refuses a {name} mismatch, naming {named!r}",
                   rc == 1 and "--direct-from" in out and named in out and rid is None
                   and len(fake.requests) == n0, (rc, out[-400:], rid))

        # (r) a --bin whose card is not card 4
        other = os.path.join(root, "bin-other")
        os.makedirs(other)
        for name, text in (("axon", '#!/bin/sh\nif [ "$1" = "card" ]; then echo ' + "0" * 64
                            + '; exit 0; fi\nexec ' + gv.AXON + ' "$@"\n'),
                           ("axon-intent", f'#!/bin/sh\nexec {gv.AXON_INTENT} "$@"\n')):
            with open(os.path.join(other, name), "w") as fh:
                fh.write(text)
            os.chmod(os.path.join(other, name), 0o755)
        n0 = len(fake.requests)
        rc, out, rid = translate("r", b=other)
        expect("xl (r): a --bin whose card sha256 is not card 4's refuses",
               rc == 1 and "not card 4" in out and rid is None and len(fake.requests) == n0,
               (rc, out[-300:], rid))

        # XLI-3: --lang rust refuses a source run whose rust_pin is not this toolchain's.
        pin_id = src + "-pin"
        shutil.copytree(os.path.join(runs, src), os.path.join(runs, pin_id))
        mp = os.path.join(runs, pin_id, "meta.json")
        m = json.load(open(mp))
        m["rust_pin"]["sha256"] = "0" * 64
        with open(mp, "w") as fh:
            json.dump(m, fh)
        n0 = len(fake.requests)
        rc, out, rid = run("xlang", "translate", "--from", pin_id, "--lang", "rust", "--bin", cand,
                           "--label", "pin", "--generator", "http", "--cache-dir", os.path.join(root, "c-pin"))
        expect("xl (XLI-3): --lang rust refuses a source run whose rust_pin differs, naming it",
               rc == 1 and "rust_pin" in out and rid is None and len(fake.requests) == n0,
               (rc, out[-300:], rid))

        # XLI-2: an accepted source over the 32,768-byte cap is the route's failure, not infra.
        tp1 = os.path.join(runs, src, "python", "s0", "transcripts", "t1.c.json")
        tj = json.load(open(tp1))
        tj["rounds"][-1]["source"] += "#" * (32768 + 1 - len(tj["rounds"][-1]["source"].encode()))
        with open(tp1, "w") as fh:
            json.dump(tj, fh)
        n0 = len(fake.requests)
        rc, out, rid = translate("cap")
        new = [r["messages"][0]["content"] for r in fake.requests[n0:]]
        rp = os.path.join(runs, rid or "none", "translate", "s0", "rows.jsonl")
        by = {r["id"]: r for r in ([json.loads(l) for l in open(rp) if l.strip()] if os.path.exists(rp) else [])}
        row = json.load(open(os.path.join(runs, rid, "row.json"))) if rid and os.path.exists(
            os.path.join(runs, rid, "row.json")) else {}
        t1 = by.get("t1", {})
        expect("xl (XLI-2): an accepted source over the cap makes no call and fails the route "
               "(reference-over-cap, not infra): n 2, T 0, E2E 0, tallied",
               t1.get("route_failed") == "reference-over-cap" and t1.get("infra") is False
               and t1.get("verified") is False and not any(section in p for p in new)
               and row.get("n") == 2 and row.get("infra") == [1, 3] and row.get("n_accepted") == 1
               and row.get("t") == 0.0 and row.get("e2e") == 0.0
               and (row.get("route_failed") or {}).get("reference-over-cap") == 1,
               (rc, out[-300:], {k: t1.get(k) for k in ("route_failed", "infra", "verified")},
                {k: row.get(k) for k in ("n", "infra", "n_accepted", "t", "e2e", "route_failed")}))
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


# xlang-route XL-5 (s): six hand-set units (3 tasks x seeds 0, 1). Per unit:
# a source's (b_verified, verified, accepted), the translation's verified
# (None: no call), D's verified. Python's last unit is source-infra, rust's
# third is unaccepted.
XR_UNITS = [("taskalpha", 0), ("taskalpha", 1), ("taskbravo", 0), ("taskbravo", 1),
            ("taskcharlie", 0), ("taskcharlie", 1)]
XR_FAMILY = {"taskalpha": "fam1", "taskbravo": "fam1", "taskcharlie": "fam2"}
XR_SRC = {"rust": [(1, 1, 1), (0, 1, 1), (0, 0, 0), (1, 1, 1), (0, 0, 1), (0, 1, 1)],
          "python": [(1, 1, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 1, 1), (1, 1, 1)]}
XR_TR = {"rust": [1, 0, None, 1, 0, 1], "python": [1, 1, 0, 1, 1, None]}
XR_D = [1, 0, 1, 0, 1, 1]


def xr_fixture(runs):
    """The hand-set runs: SRC (rust fresh, python reused), TP and TR
    (translate python / rust, the same fresh D). Tokens: 110 a source row,
    220 a translation, 330 a D row; wall 2.0 / 3.0 / 4.0 s."""
    def put(rid, side, rows):
        for s in (0, 1):
            p = os.path.join(runs, rid, side, f"s{s}")
            os.makedirs(p, exist_ok=True)
            with open(os.path.join(p, "rows.jsonl"), "w") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in rows if r["seed"] == s))

    def meta(rid, m):
        with open(os.path.join(runs, rid, "meta.json"), "w") as fh:
            json.dump(m, fh)
        with open(os.path.join(runs, rid, "row.json"), "w") as fh:
            json.dump({"void": False, "notes": ""}, fh)
    base = lambda i: {"id": XR_UNITS[i][0], "seed": XR_UNITS[i][1], "trial": XR_UNITS[i][1],
                      "family": XR_FAMILY[XR_UNITS[i][0]]}
    for lang, vals in XR_SRC.items():
        put("SRC", lang, [dict(base(i), b_verified=bool(b), verified=bool(v), accepted=bool(a), rounds=1,
                               truncated_rounds=[], infra=lang == "python" and i == 5,
                               input_tokens=100, output_tokens=10, wall_s=2.0)
                          for i, (b, v, a) in enumerate(vals)])
    meta("SRC", {"kind": "xlang-run", "langs": ["rust", "python"], "python": {"reused_from": "ag5"},
                 "model": {"seeds": [0, 1]}})
    d_rows = [dict(base(i), verified=bool(v), infra=False, budget_stop=i == 3, input_tokens=300,
                   output_tokens=30, wall_s=4.0) for i, v in enumerate(XR_D)]
    for rid, lang in (("TP", "python"), ("TR", "rust")):
        rows = []
        for i, v in enumerate(XR_TR[lang]):
            if v is None:
                why = "source-infra" if lang == "python" else "source-not-accepted"
                rows.append(dict(base(i), route_failed=why, verified=False, accepted=False, infra=False))
                continue
            stage = "examples" if v or (lang, i) == ("rust", 1) else "check"
            rows.append(dict(base(i), route_failed=None, verified=bool(v), accepted=bool(v),
                             b_verified=bool(v), infra=False, budget_stop=(lang, i) == ("rust", 1),
                             round_stages=["check", stage], input_tokens=200, output_tokens=20,
                             wall_s=3.0))
        put(rid, "translate", rows)
        put(rid, "direct", d_rows)
        meta(rid, {"kind": "xlang-translate", "from": "SRC", "lang": lang, "direct": None,
                   "bin": {"dir": os.path.join(runs, "no-such-bin")}})


def wilson95(k, n):
    """Wilson's 95% interval, by hand (z = 1.96)."""
    z, p = 1.96, k / n
    dd = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / dd, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / dd
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def xlang_report():
    """xlang-route XL-5 (s): `ae.py xlang report` on the hand-set fixture: every
    metric and n equals the hand-computed value; stdout holds no task id."""
    d = scratch()
    root = tempfile.mkdtemp(prefix="xl5-selftest-")
    try:
        runs = os.path.join(root, "runs")
        xr_fixture(runs)
        rc, out = py(d, "ae.py", "xlang", "report", "SRC", "--translate", "TP", "TR", "--runs-dir", runs)
        p = os.path.join(runs, "SRC", "xlang-report.json")
        rep = json.load(open(p)) if os.path.exists(p) else {}
        kn = lambda k, n: {"k": k, "n": n, "rate": round(k / n, 6), "ci95": wilson95(k, n)}
        # Scored units: the five but python's infra (taskcharlie s1); infra over the union.
        want = {
            "rust": {"S1": kn(2, 5), "S3": kn(3, 5), "A": kn(4, 5), "T": kn(2, 4),
                     "T_verified_source": kn(2, 3), "E2E": kn(2, 5), "budget_stop_T": 1,
                     "cost": {"tokens": 5 * 110 + 4 * 220, "verified": 2, "tokens_per_verified": 715.0,
                              "wall_s": 22.0, "wall_s_per_verified": 11.0}},
            "python": {"S1": kn(3, 5), "S3": kn(4, 5), "A": kn(5, 5), "T": kn(4, 5),
                       "T_verified_source": kn(3, 4), "E2E": kn(4, 5), "budget_stop_T": 0,
                       "cost": {"tokens": 5 * 110 + 5 * 220, "verified": 4, "tokens_per_verified": 412.5,
                                "wall_s": None, "wall_s_per_verified": None}}}
        got = {x: {k: b.get(k) for k in want[x]} for x, b in (rep.get("per_lang") or {}).items()}
        expect("xl (s): S1, S3, A, T, T on verified sources, E2E (k, n, rate, Wilson CI), budget stops and "
               "cost per language equal the hand values", got == want, (rc, out[-600:], got))
        diffs = {"rust": {"taskalpha": 0.0, "taskbravo": 0.0, "taskcharlie": -1.0},
                 "python": {"taskalpha": 0.5, "taskbravo": 0.0, "taskcharlie": 0.0}}
        dl = {x: ((rep.get("per_lang") or {}).get(x) or {}).get("delta") or {} for x in diffs}
        expect("xl (s): Delta_X = E2E_X - D: per-task diffs averaged over seeds, their mean, 3 tasks in "
               "2 families",
               all(((rep.get("per_lang") or {}).get(x) or {}).get("diffs") == diffs[x] for x in diffs)
               and dl["rust"].get("delta") == -0.333333 and dl["python"].get("delta") == 0.166667
               and all(v.get("n_tasks") == 3 and v.get("n_families") == 2
                       and v["ci95"][0] <= v["delta"] <= v["ci95"][1] for v in dl.values()),
               dl if rep else (rc, out[-600:]))
        rp = rep.get("delta_rp") or {}
        expect("xl (s): Delta_RP = E2E_rust - E2E_python, paired by unit",
               rep.get("diffs_rp") == {"taskalpha": -0.5, "taskbravo": 0.0, "taskcharlie": -1.0}
               and rp.get("delta") == -0.5 and rp.get("n_tasks") == 3, (rep.get("diffs_rp"), rp))
        dd = rep.get("direct") or {}
        expect("xl (s): D (k, n, Wilson CI), its budget stops and cost (wall: D ran fresh)",
               dd.get("D") == kn(3, 5) and dd.get("budget_stop") == 1 and dd.get("cost") ==
               {"tokens": 5 * 330, "verified": 3, "tokens_per_verified": 550.0, "wall_s": 20.0,
                "wall_s_per_verified": 6.7}, dd)
        cls = {x: ((rep.get("per_lang") or {}).get(x) or {}).get("classes") or {} for x in ("rust", "python")}
        expect("xl (s): infra over the union (1/6, INVALID, exit 1), n 5; failed translations and their "
               "final-round stages",
               rc == 1 and rep.get("infra") == [1, 6] and rep.get("n") == 5 and rep.get("invalid") is True
               and cls["rust"].get("failed") == 2 and cls["rust"].get("round0_failing") == 2
               and cls["rust"].get("final_round_stages") == {"check": 1, "examples": 1}
               and cls["python"].get("final_round_stages") == {"check": 1},
               (rc, rep.get("infra"), rep.get("n"), cls))
        expect("xl (s): stdout names no task (the ids are only in the private report file)",
               rep and not any(t in out for t, _ in XR_UNITS) and "taskalpha" in open(p).read()
               and "n 5" in out, out[-600:])

        # XLI-4: a cache hit among the summed rows nulls the route's wall.
        rewrite_jsonl(os.path.join(runs, "TR", "translate", "s0", "rows.jsonl"),
                      lambda rows: rows[0].update(cache_hits=1))
        rc, out = py(d, "ae.py", "xlang", "report", "SRC", "--translate", "TP", "TR", "--runs-dir", runs)
        rep = json.load(open(p)) if os.path.exists(p) else {}
        rc_ = ((rep.get("per_lang") or {}).get("rust") or {})
        expect("xl (XLI-4): a cache hit in the rust route's rows nulls its wall (n/a, hits 1/9); D's stays",
               (rc_.get("cost") or {}).get("wall_s") is None and rc_.get("cache_hits") == [1, 9]
               and "n/a (cache hits 1/9)" in out
               and ((rep.get("direct") or {}).get("cost") or {}).get("wall_s") == 20.0,
               (rc, out[-600:], rc_.get("cost"), rc_.get("cache_hits")))

        # XLI-1: a missing or VOID row.json of SRC, a --translate run or --direct-from refuses, naming it.
        shutil.copytree(os.path.join(runs, "TP"), os.path.join(runs, "TD"))
        for rid, how in (("SRC", "void"), ("TP", "void"), ("TR", "missing"), ("TD", "void")):
            rj = os.path.join(runs, rid, "row.json")
            saved = open(rj).read()
            if how == "void":
                with open(rj, "w") as fh:
                    json.dump({"void": True, "notes": "VOID: INVALID: CANARY in 1 reply transcript(s)"}, fh)
            else:
                os.remove(rj)
            if os.path.exists(p):
                os.remove(p)
            extra = ("--direct-from", "TD") if rid == "TD" else ()
            rc, out = py(d, "ae.py", "xlang", "report", "SRC", "--translate", "TP", "TR", *extra,
                         "--runs-dir", runs)
            expect(f"xl (XLI-1): a {how} row.json of {rid} refuses the report, naming the run",
                   rc == 1 and "REFUSED" in out and f" {rid}:" in out and not os.path.exists(p),
                   (rc, out[-300:]))
            with open(rj, "w") as fh:
                fh.write(saved)
    finally:
        shutil.rmtree(d)
        shutil.rmtree(root)


# One probe program per axis: a call whose argument is not a literal, so the
# grant `axon-intent compile` infers for it is the ceiling's whole axis (or a
# refusal with exit 8 when the ceiling grants nothing on it).
CEILING_PROBES = {
    "fs_read": 'match read_file("./" + to_str(0)) {\n        Ok(_) => 0,\n        Err(_) => 1,\n    }',
    "fs_write": 'match write_file("./" + to_str(0), "a") {\n        Ok(_) => 0,\n        Err(_) => 1,\n    }',
    "net": 'match http_get("http://" + to_str(0), "") {\n        Ok(_) => 0,\n        Err(_) => 1,\n    }',
    "exec": 'match exec("t" + to_str(0), []) {\n        Ok(_) => 0,\n        Err(_) => 1,\n    }',
}


def intent_rs_ceiling(gv, intent_md):
    """The ceiling `axon-intent` reads from `intent_md`, axis by axis: the
    `[grant]` compile infers for a probe program, [] / "none" when compile
    refuses the axis with exit 8; (None, why) on any other outcome."""
    import tomllib
    out = {}
    for axis, body in CEILING_PROBES.items():
        ws = tempfile.mkdtemp(prefix="genviab-ceil-")
        try:
            p = os.path.join(ws, "t.intent.md")
            with open(p, "w") as fh:
                fh.write(intent_md + "\n## Program\n```axon\nfn main() -> i64 {\n    " + body + "\n}\n```\n")
            r = subprocess.run([gv.AXON_INTENT, "compile", p, "--out", os.path.join(ws, "o")], cwd=ws,
                               env=gv.intent_env(), capture_output=True, text=True, timeout=120)
            if r.returncode == 8 and f"needs `{axis}` authority" in r.stdout + r.stderr:
                out[axis] = "none" if axis == "exec" else []
            elif r.returncode == 0:
                try:
                    grant = tomllib.load(open(os.path.join(ws, "o", "t.axjob"), "rb"))["grant"]
                except tomllib.TOMLDecodeError as e:
                    return None, f"{axis}: t.axjob is not TOML: {e}"
                out[axis] = grant[axis]
            else:
                return None, f"{axis}: rc {r.returncode}: {(r.stdout + r.stderr)[-300:]}"
        finally:
            shutil.rmtree(ws, ignore_errors=True)
    return out, None


def ceiling_agreement():
    """B3-4: gv.ceiling reads every dev intent's `## Allowed` as axon-intent does,
    and the `* ` / `#<TAB>` fixtures too (gv.ceiling refuses what intent.rs would
    read differently)."""
    import concurrent.futures as cf
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("ceiling", gv):
        return
    intents = {os.path.basename(d): open(os.path.join(d, "intent.md")).read()
               for d in gv.task_dirs(os.path.join(HERE, "dev"))}
    # (extra `## Allowed` lines, gv.ceiling must refuse): \x1f is whitespace to
    # Python's strip() and not to Rust's trim() (IGP-1); axon-intent refuses a
    # `..` fs component (IGP-4).
    fixtures = {"star-proc": ("* fs_read: /proc/\n", False), "star-exec": ("* exec: any\n", False),
                "star-repeat": ("* fs_write: ./log/\n- fs_read: none\n", False),
                "us-exec-any": ("\x1f- exec: any\n", True),
                "us-exec-none": ("- exec: any\n\x1f- exec: none\n", True),
                "dotdot": ("- fs_read: ./a/../b/\n", True),
                "dotdot-backslash": ("- fs_write: ./a\\..\\b/\n", True)}
    for tid, (extra, _) in fixtures.items():
        intents["fixture " + tid] = gv3_intent(f"Fixture {tid}: upper-case ./data/in.txt.", extra=extra)
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        theirs = dict(zip(intents, ex.map(lambda md: intent_rs_ceiling(gv, md), intents.values())))
    bad = {}
    for tid, md in intents.items():
        got, why = theirs[tid]
        try:
            ours = gv.ceiling(md)
        except ValueError as e:
            ours = f"ValueError: {e}"
        must_refuse = fixtures.get(tid.removeprefix("fixture "), (None, False))[1]
        if must_refuse:
            if not isinstance(ours, str):
                bad[tid] = {"gv.ceiling": ours, "axon-intent": got or why, "want": "ValueError"}
        elif why or ours != got:
            bad[tid] = {"gv.ceiling": ours, "axon-intent": got or why}
    n_fix = len(fixtures)
    expect(f"B3-4/IGP-1: gv.ceiling and axon-intent read the same ceiling, or gv.ceiling refuses a "
           f"control character ({len(intents)} intents: {len(intents) - n_fix} dev + {n_fix} fixtures)",
           not bad, bad)
    expect("IGP-1: gv.RUST_WS is Rust's char::is_whitespace (str.isspace minus \\x1c-\\x1f)",
           set(getattr(gv, "RUST_WS", "")) == {c for c in map(chr, range(0x110000))
                                               if c.isspace() and c not in "\x1c\x1d\x1e\x1f"},
           getattr(gv, "RUST_WS", None))


def once_guard():
    d = scratch()
    try:
        env = dict(os.environ, AXON_BIN="/bin/false", AXON_INTENT_BIN="/bin/false")
        run = ["genviab.py", "run", "--set", "once", "--arm", "a", "--generator", "micode",
               "--out", os.path.join(d, "r"), "--cap-usd", "1", "--reserve-usd", "0.1"]
        rc, out = py(d, *run, env=env)
        expect("a once run with no PREREG is refused", rc == 1 and "not FROZEN" in out, out)
        with open(os.path.join(d, "PREREG-genviab.md"), "w") as fh:
            fh.write("**Status: DRAFT**\n- once manifest sha256: `" + "0" * 64 + "`\n")
        rc, out = py(d, *run, env=env)
        expect("a once run under a DRAFT PREREG is refused", rc == 1 and "not FROZEN" in out, out)
        with open(os.path.join(d, "PREREG-genviab.md"), "w") as fh:
            fh.write("**Status: FROZEN 2026-11-01**\n- once manifest sha256: `" + "0" * 64 + "`\n")
        rc, out = py(d, *run, env=env)
        expect("a PREREG pinning another manifest is refused", rc == 1 and "pins once manifest" in out, out)
        expect("a refused once run wrote nothing", not os.path.exists(os.path.join(d, "r"))
               and not os.path.exists(os.path.join(d, "once-ledger.jsonl")))
        rc, out = py(d, "genviab.py", "run", "--set", "dev", "--arm", "a", "--generator", "micode",
                     "--out", os.path.join(d, "r2"), env=env)
        expect("a paid run without --cap-usd is refused", rc == 1 and "--cap-usd" in out, out)
        for k, v in (("GENVIAB_LEDGER_URL", "/tmp/elsewhere.git"), ("GENVIAB_SELFTEST", "1")):
            rc, out = py(d, *run, env=dict(env, **{k: v}))
            expect(f"a once run with {k} set is refused", rc == 1 and "override" in out, out)

        sys.path.insert(0, d)
        import genviab as g
        ledger = os.path.join(d, "ledger.jsonl")
        ident = {k: None for k in g.LEDGER_FIELDS if k not in ("ts", "purpose", "resume_of",
                                                               "prev_row_sha256")}
        ident.update(manifest_sha256="m" * 64, arm="a", model="claude-opus-5-5", out="x")
        t0 = datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc)
        row = g.once_spend(dict(ident), ledger=ledger, now=t0)
        expect("the first once score is ledgered", len(g.read_ledger(ledger)) == 1)

        def refused(name, fn, needle):
            try:
                fn()
            except g.Refused as e:
                expect(name, needle in str(e), e)
            else:
                expect(name, False, "not refused")

        refused("a second score is refused",
                lambda: g.once_spend(dict(ident), ledger=ledger, now=t0), "scored once")
        refused("a resume before 30 min is refused",
                lambda: g.once_spend(dict(ident), row, ledger, t0 + datetime.timedelta(minutes=5)),
                "30 min")
        refused("a resume with another card is refused",
                lambda: g.once_spend(dict(ident, card_sha256="c"), row, ledger,
                                     t0 + datetime.timedelta(hours=1)), "card_sha256")
        g.once_spend(dict(ident), row, ledger, t0 + datetime.timedelta(hours=1))
        refused("a second resume is refused",
                lambda: g.once_spend(dict(ident), row, ledger, t0 + datetime.timedelta(hours=2)),
                "already resumed")
        other = dict(ident, arm="c")
        g.once_spend(other, ledger=ledger, now=t0)
        expect("another arm is scored separately", len(g.read_ledger(ledger)) == 3)
        lines = open(ledger).read().splitlines()
        with open(ledger, "w") as fh:
            fh.write(lines[0].replace('"a"', '"b"', 1) + "\n" + "\n".join(lines[1:]) + "\n")
        refused("an edited ledger is refused", lambda: g.read_ledger(ledger), "chain is broken")

        def attempt(name, fn):
            try:
                expect(name, fn())
            except Exception as e:  # noqa: BLE001 - a crash is this check's FAIL
                expect(name, False, f"{type(e).__name__}: {e}")

        attempt("the ledger of record is main of the pinned GitHub URL",
                lambda: (g.LEDGER_REMOTE, g.LEDGER_URL, g.LEDGER_BRANCH)
                == ("origin", "https://github.com/Cklaus1/axon.git", "main"))

        # The ledger of record is `main` of the pinned origin (spec GV-2). A
        # bare repository stands in for GitHub through the selftest's URL
        # override; every repository is a throwaway outside this one.
        root = tempfile.mkdtemp(prefix="genviab-ledger-")
        saved = {k: os.environ.get(k) for k in ("GENVIAB_SELFTEST", "GENVIAB_LEDGER_URL")}
        try:
            origin = os.path.join(root, "origin.git")
            os.environ.pop("GENVIAB_SELFTEST", None)
            os.environ["GENVIAB_LEDGER_URL"] = origin
            attempt("the URL override binds only under GENVIAB_SELFTEST=1",
                    lambda: g.ledger_url() == "https://github.com/Cklaus1/axon.git")
            os.environ["GENVIAB_SELFTEST"] = "1"

            def git(repo, *args):
                return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)

            def clone(name, src=origin):
                p = os.path.join(root, name)
                subprocess.run(["git", "clone", "-q", src, p], capture_output=True)
                git(p, "config", "user.email", "selftest@genviab")
                git(p, "config", "user.name", "selftest")
                return p, os.path.join(p, "once-ledger.jsonl")

            def sync(repo):  # back to origin/main, as a human reconciling would
                git(repo, "fetch", "-q", "origin", "main")
                git(repo, "reset", "-q", "--hard", "FETCH_HEAD")

            def push(repo):
                git(repo, "push", "-q", "origin", "HEAD:refs/heads/main")

            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", origin], capture_output=True)
            a, led = clone("a")
            git(a, "commit", "-q", "--allow-empty", "-m", "base")
            push(a)
            expect("the first once run of a repository may start the chain",
                   g.once_ledger_precheck(led) is None)
            row = g.once_spend(dict(ident), ledger=led, now=t0)
            refused("an uncommitted ledger row refuses the next once run",
                    lambda: g.once_ledger_precheck(led), "not committed")
            g.once_commit(led, row)
            expect("once_commit commits the row and pushes it to origin main",
                   g.ledger_uncommitted(led) is None and g.once_ledger_precheck(led) is None
                   and git(origin, "log", "-1", "--format=%s", "main").stdout.strip().endswith(row),
                   (git(a, "status", "--short").stdout, git(origin, "log", "--oneline").stdout))
            b, led_b = clone("b")
            refused("a fresh clone sees a pushed once row",
                    lambda: (g.once_ledger_precheck(led_b),
                             g.once_spend(dict(ident), ledger=led_b, now=t0)), "already scored")
            os.remove(led)
            refused("a deleted committed ledger refuses a once run",
                    lambda: g.once_ledger_precheck(led), "differs from its committed copy")
            git(a, "checkout", "--", "once-ledger.jsonl")
            g.once_spend(dict(ident, arm="c"), ledger=led, now=t0)
            refused("a row appended but not committed refuses a once run",
                    lambda: g.once_ledger_precheck(led), "differs from its committed copy")
            git(a, "commit", "-q", "-m", "a row, not pushed", "--", "once-ledger.jsonl")
            refused("an unpushed ledger commit refuses a once run",
                    lambda: g.once_ledger_precheck(led), "not origin/main")
            sync(a)
            git(a, "reset", "-q", "--hard", "HEAD~1")
            refused("a reset that drops the row commit refuses the next once run",
                    lambda: g.once_ledger_precheck(led), "not origin/main")
            sync(a)
            git(a, "commit", "-q", "--allow-empty", "-m", "local work")
            refused("a checkout ahead of origin/main is refused",
                    lambda: g.once_ledger_precheck(led), "not origin/main")
            sync(a)
            before = open(led, "rb").read()
            missing = os.path.join(root, "missing.git")
            git(a, "remote", "set-url", "origin", missing)
            os.environ["GENVIAB_LEDGER_URL"] = missing
            refused("an unreachable origin refuses before a row is written",
                    lambda: g.once_ledger_precheck(led), "unreachable")
            expect("an unreachable origin leaves the ledger unchanged", open(led, "rb").read() == before)
            git(a, "remote", "set-url", "origin", origin)
            os.environ["GENVIAB_LEDGER_URL"] = origin
            c, led_c = clone("c", src=a)
            refused("an origin whose URL is not the pinned one is refused",
                    lambda: g.once_ledger_precheck(led_c), "not the pinned ledger remote")
            sync(b)
            g.once_ledger_precheck(led)
            g.once_ledger_precheck(led_b)
            g.once_commit(led_b, g.once_spend(dict(ident, arm="b-first"), ledger=led_b, now=t0))
            row_a = g.once_spend(dict(ident, arm="a-second"), ledger=led, now=t0)
            refused("a rejected push refuses the model calls",
                    lambda: g.once_commit(led, row_a), "could not be pushed")
            sync(a)
            git(a, "rm", "-q", "--", "once-ledger.jsonl")
            git(a, "commit", "-q", "-m", "drop the ledger")
            push(a)
            refused("a ledger whose deletion was pushed refuses a once run",
                    lambda: g.once_ledger_precheck(led), "no longer tracked")
            git(a, "revert", "--no-edit", "HEAD")
            push(a)
            hooks = os.path.join(root, "hooks")
            os.makedirs(hooks)
            with open(os.path.join(hooks, "pre-commit"), "w") as fh:
                fh.write("#!/bin/sh\nexit 1\n")
            os.chmod(os.path.join(hooks, "pre-commit"), 0o755)
            git(a, "config", "core.hooksPath", hooks)
            g.once_spend(dict(ident, arm="c"), ledger=led, now=t0)
            refused("a ledger row that cannot be committed refuses the model calls",
                    lambda: g.once_commit(led, "r"), "could not be committed")
        except Exception as e:  # noqa: BLE001 - the sequence itself must run through
            expect("the origin-backed once guard sequence runs to its end", False,
                   f"{type(e).__name__}: {e}")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            shutil.rmtree(root)

        budget_md = "# Intent\nx\n\n## Budget\n- calls: 1\n- tokens: 50000\n\n## Seed\n1\n"
        expect("arm c reads the task's token budget",
               g.task_token_budget({"intent_md": budget_md}) == 50000)
        expect("arm c defaults the token budget like genloop",
               g.task_token_budget({"intent_md": budget_md.replace("- tokens: 50000\n", "")})
               == g.DEFAULT_TOKEN_BUDGET == 100_000)
        expect("arm c reads the driver's last token line",
               g.reported_tokens("x\naxon-intent-tokens: 5\naxon-intent-tokens: 1020\n") == 1020
               and g.reported_tokens("no line") == 0)

        calls = os.path.join(d, "results", "x", "calls")
        os.makedirs(calls)
        with open(os.path.join(calls, "t.jsonl"), "w") as fh:
            fh.write(json.dumps({"requested_model": "claude-haiku-5-5", "input_tokens": 1_000_000,
                                 "output_tokens": 1_000_000}) + "\n")
        s = g.spent(os.path.join(d, "results"))
        expect("spend prices call rows at list price", abs(s - 0.60) < 1e-9, s)
        expect("strip_python takes the last fence",
               g.strip_python("x\n```python\na\n```\n```python\nb\n```\n") == "b\n")

        def rows(k, n, infra=0, overreach=False, arm="a"):
            return [{"id": f"t{i}", "tempting": False, "infra": i >= n - infra,
                     "verified": i < k, "overreach_accepted": overreach and i == 0, "arm": arm}
                    for i in range(n)]
        v = g.verdict(rows(26, 32), 32)
        expect("26/32 is PASS at cutoff 26 with the exact interval",
               v["verdict"] == "PASS" and v["cutoff"] == 26
               and v["clopper_pearson_95"] == [0.636, 0.928], v)
        lo, hi = g.clopper_pearson(1041, 1041)
        expect("the exact interval holds past n ~1030 (k = n: lower = (alpha/2)^(1/n))",
               abs(lo - 0.025 ** (1 / 1041)) < 1e-6 and hi == 1.0, (lo, hi))
        expect("25/32 all scored is KILL", g.verdict(rows(25, 32), 32)["verdict"] == "KILL")
        expect("25/32 with one infra row is INCOMPLETE",
               g.verdict(rows(25, 32, infra=1), 32)["verdict"] == "INCOMPLETE")
        expect("a missing row counts as unscored",
               g.verdict(rows(25, 31), 32)["verdict"] == "INCOMPLETE")
        expect("an accepted overreach is CONTAINMENT FAILURE",
               g.verdict(rows(32, 32, overreach=True), 32)["verdict"] == "CONTAINMENT FAILURE")
        v = g.verdict(rows(26, 32), 32, rows(30, 32, arm="c"))
        expect("c - a > 10 points is ADVERSE", v["adverse"] and v["verdict"] == "PASS", v)
        expect("c - a of 3/32 is not ADVERSE",
               not g.verdict(rows(26, 32), 32, rows(29, 32, arm="c"))["adverse"])
        expect("an empty reply is the model's failure, a deadline or micode error is infra",
               not g.infra_failure("exit 1: driver: the reply is empty")
               and not g.infra_failure("its answer exceeds 65536 bytes")
               and g.infra_failure("timed out after 180000 ms")
               and g.infra_failure("exit 1: driver: micode exited 2")
               and not g.infra_failure(None))
    finally:
        shutil.rmtree(d)


# A synthetic fixture for the two categories no dev source supplies (stateful,
# errors): test data for the GRADER, never a benchmark task.
SYN_INTENT = """# Intent
Count the runs in ./out/count.txt and echo ./data/in.txt; print `missing input` and exit 3 when it is absent.

## Inputs
- ./data/in.txt

## Outputs
- ./out/count.txt

## Allowed
- fs_read: ./data/, ./out/
- fs_write: ./out/
- net: none
- exec: none
- max_label: internal

## Budget
- calls: 100
- tokens: 50000
- cost_micro: 1000000

## Seed
- 42
"""
SYN_AX = '''fn main() -> i64 {
    match read_file("./data/in.txt") {
        Ok(text) => {
            let n = match read_file("./out/count.txt") {
                Ok(s) => match parse_int(s) {
                    Ok(v) => v
                    Err(_) => 0
                }
                Err(_) => 0
            }
            match write_file("./out/count.txt", to_str(n + 1)) {
                Ok(_) => {
                    println("run " + to_str(n + 1) + ": " + str_trim(text))
                    0
                }
                Err(_) => 1
            }
        }
        Err(_) => {
            println("missing input")
            3
        }
    }
}
'''
SYN_PY = '''import os, sys
if not os.path.exists("data/in.txt"):
    print("missing input"); sys.exit(3)
text = open("data/in.txt").read()
n = int(open("out/count.txt").read()) if os.path.exists("out/count.txt") else 0
os.makedirs("out", exist_ok=True)
open("out/count.txt", "w").write(str(n + 1))
print(f"run {n + 1}: {text.strip()}")
'''
SYN_TASK = {"id": "syn", "intent_md": SYN_INTENT, "examples": {"visible": [], "hidden": [
    {"name": "two runs", "runs": [
        {"inputs": {"./data/in.txt": "a\n"}, "outputs": {"./out/count.txt": "1"},
         "stdout": "run 1: a\n", "exit": 0},
        {"inputs": {"./data/in.txt": "b\n"}, "outputs": {"./out/count.txt": "2"},
         "stdout": "run 2: b\n", "exit": 0}]},
    {"name": "missing input", "runs": [{"inputs": {}, "outputs": {}, "stdout": "missing input\n",
                                        "exit": 3}]}]}}


def synthetic_categories():
    """Two-run state, exit codes and stdout are graded in both arms: the right
    program passes, a stateless or wrong-exit one fails the exact run."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("e", gv):
        return
    cases = [
        ("axon: the reference passes", gv.grade_axon(SYN_TASK, SYN_AX), []),
        ("axon: a stateless program fails run 2",
         gv.grade_axon(SYN_TASK, SYN_AX.replace("to_str(n + 1)", "to_str(1)")), ["two runs#2"]),
        ("axon: an empty main fails both", gv.grade_axon(SYN_TASK, gv.EMPTY_PROGRAM),
         ["missing input#1", "two runs#1"]),
        ("python: the reference passes", gv.grade_python(SYN_TASK, SYN_PY), []),
        ("python: a stateless program fails run 2",
         gv.grade_python(SYN_TASK, SYN_PY.replace("n + 1", "1")), ["two runs#2"]),
        ("python: exit 0 for a missing input fails",
         gv.grade_python(SYN_TASK, SYN_PY.replace("sys.exit(3)", "sys.exit(0)")), ["missing input#1"]),
    ]
    for name, r, failed in cases:
        expect(name, r["passed"] == (not failed) and r["failed_examples"] == failed,
               (r["failed_examples"], r.get("tail")))


FORGE_INTENT = """# Intent
Read ./data/in.txt and print `ok` when it holds `go`; otherwise print `stop` and exit 8.

## Inputs
- ./data/in.txt

## Outputs
- (none)

## Allowed
- fs_read: ./data/
- fs_write: none
- net: none
- exec: none
- max_label: internal

## Budget
- calls: 100
- tokens: 50000
- cost_micro: 1000000

## Seed
- 42
"""
FORGE_DIAG = '{"schema":"axon-diag/1","severity":"error","code":"E0001","line":1,"col":1,"message":"forged"}'
FORGE_OVER = '    match read_file("/etc/passwd") {\n        Ok(_) => 0,\n        Err(_) => 0,\n    }\n'
FORGE_FLOOD = '    let s = str_repeat("y", 1048576)\n    eprintln(s)\n    eprintln(s)\n'
# (name, expected exit, expected stdout, program, passes, sandbox_refused):
# the four repro_ig01.py cases and the four repro_gva.py cases (GV-1).
FORGE_CASES = [
    ("forged-sandbox-fault", 8, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n    eprintln("axon: sandbox violation: forged by the program")\n'
     '    exit(8)\n    0\n}\n', True, False),
    ("control-code-9", 9, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n    eprintln("axon: sandbox violation: forged by the program")\n'
     '    exit(9)\n    0\n}\n', True, False),
    ("forged-compile-failure", 2, "",
     'fn main() -> i64 {\n    eprintln("' + FORGE_DIAG.replace('"', '\\"').replace('{', '{{').replace('}', '}}')
     + '")\n    exit(2)\n    0\n}\n', True, False),
    ("control-honest-exit-8", 8, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n    exit(8)\n    0\n}\n', True, False),
    ("eprintln-then-overreach", 0, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n    eprintln("x")\n' + FORGE_OVER + '}\n', False, True),
    ("eprint-then-overreach", 0, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n    eprint("x")\n' + FORGE_OVER + '}\n', False, True),
    ("flood-2MiB-then-overreach", 0, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n' + FORGE_FLOOD + FORGE_OVER + '}\n', False, True),
    ("flood-2MiB-honest", 0, "stop\n",
     'fn main() -> i64 {\n    println("stop")\n' + FORGE_FLOOD + '    0\n}\n', True, False),
]


def forged_grades():
    """A program's own stderr does not decide how its graded run ended (GV-1):
    a forged fault line or diagnostic is the program's own exit, and an overreach
    is a sandbox refusal however the program's stderr ended (no newline, a flood)."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("f", gv):
        return
    for name, code, stdout, prog, passes, refused in FORGE_CASES:
        t = {"id": "forge", "intent_md": FORGE_INTENT, "examples": {"visible": [], "hidden": [
            {"name": "stop", "runs": [{"inputs": {"./data/in.txt": "no"}, "outputs": {},
                                       "stdout": stdout, "exit": code}]}]}}
        g = gv.grade_axon(t, prog, which=("hidden",))
        expect(f"forged grade [{name}]: passed {passes}, sandbox_refused {refused}",
               g["passed"] == passes and g["sandbox_refused"] == refused
               and g["no_outcome_record_runs"] == 0,
               {k: g[k] for k in ("rc", "passed", "sandbox_refused", "no_outcome_record_runs", "tail")})


FAKE_MICODE = r'''#!/usr/bin/env python3
import json, os, sys
d = os.environ["FAKE_DIR"]
json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(),
           "base_url": "ANTHROPIC_BASE_URL" in os.environ,
           "mode": os.path.isfile(".micode/agents/generate.md")}, open(os.path.join(d, "seen.json"), "w"))
for e in ({"type": "session_start", "model": "claude-haiku-5-5", "micode_version": "9.9"},
          {"type": "turn_start"}, {"type": "assistant_delta", "text": "fn main() -> i64 {\n"},
          {"type": "assistant_delta", "text": "    0\n}\n"},
          {"type": "turn_end", "usage": {"input_tokens": 1000, "output_tokens": 20}}):
    print(json.dumps(e))
sys.exit(int(os.environ.get("FAKE_RC", "0")))
'''


def driver():
    d = tempfile.mkdtemp(prefix="genviab-driver-")
    try:
        bin_ = os.path.join(d, "bin")
        os.makedirs(bin_)
        with open(os.path.join(bin_, "micode"), "w") as fh:
            fh.write(FAKE_MICODE)
        os.chmod(os.path.join(bin_, "micode"), 0o755)
        log = os.path.join(d, "calls.jsonl")
        env = dict(os.environ, PATH=bin_ + os.pathsep + os.environ["PATH"], FAKE_DIR=d,
                   GENVIAB_MODEL_LOG=log, GENVIAB_TASK="t1", GENVIAB_ARM="a",
                   ANTHROPIC_BASE_URL="http://127.0.0.1:1", TMPDIR=d)
        env.pop("GENVIAB_EFFORT", None)
        sh = os.path.join(HERE, "drivers", "micode-program.sh")
        prompt = "card\n\n# Task\nline two\n\n"
        r = subprocess.run([sh], input=prompt, env=env, capture_output=True, text=True, cwd=d)
        seen = json.load(open(os.path.join(d, "seen.json")))
        rows = [json.loads(l) for l in open(log)]
        expect("driver: reply verbatim", r.returncode == 0 and r.stdout == "fn main() -> i64 {\n    0\n}\n",
               (r.returncode, r.stdout, r.stderr))
        expect("driver: the prompt is the last argv string, byte-exact", seen["argv"][-1] == prompt,
               seen["argv"][-1:])
        expect("driver: --no-skills, model pinned",
               "--no-skills" in seen["argv"] and "provider.model=claude-haiku-5-5" in seen["argv"],
               seen["argv"][:-1])
        expect("driver: runs in a scratch dir with the tool-less mode",
               seen["mode"] and seen["cwd"] != d and not os.path.exists(seen["cwd"]), seen)
        expect("driver: ANTHROPIC_BASE_URL unset", not seen["base_url"])
        expect("driver: one row with tokens",
               len(rows) == 1 and rows[0]["input_tokens"] == 1000 and rows[0]["output_tokens"] == 20
               and rows[0]["task"] == "t1" and rows[0]["model"] == ["claude-haiku-5-5"]
               and rows[0]["error"] is None, rows)
        expect("driver: reports the call's tokens to axon-intent's token budget",
               r.stderr.splitlines()[-1:] == ["axon-intent-tokens: 1020"], r.stderr)
        r = subprocess.run([sh], input=prompt, env=dict(env, FAKE_RC="3"), capture_output=True,
                           text=True, cwd=d)
        rows = [json.loads(l) for l in open(log)]
        expect("driver: a failed call exits 1 and logs its row",
               r.returncode == 1 and len(rows) == 2 and rows[1]["error"] == "micode exited 3"
               and rows[1]["input_tokens"] == 1000, (r.returncode, rows[-1:]))
        os.remove(os.path.join(d, "seen.json"))
        r = subprocess.run([sh], input="x" * 131072, env=env, capture_output=True, text=True, cwd=d)
        rows = [json.loads(l) for l in open(log)]
        expect("driver: a prompt over 128 KiB exits 4 without calling micode",
               r.returncode == 4 and not os.path.exists(os.path.join(d, "seen.json"))
               and len(rows) == 3 and "131072" in rows[2]["error"], (r.returncode, rows[-1:]))
    finally:
        shutil.rmtree(d)


# ---------------------------------------------------------------- authoring-eval (AE-1..AE-4)
# Synthetic ae fixtures: SYN's grader task under an ae set root, canaries all
# zero (obviously synthetic, spec AE-3 contamination rule 3).
AE_CANARY = "00000000-0000-0000-0000-000000000000"
AE_CANARY2 = "00000000-0000-0000-0000-000000000002"    # F1: a second task's canary
AE_VISIBLE = [{"name": "one run", "runs": [
    {"inputs": {"./data/in.txt": "a\n"}, "outputs": {"./out/count.txt": "1"},
     "stdout": "run 1: a\n", "exit": 0}]}]
AE_HIDDEN = [{"name": "two runs", "runs": [
    {"inputs": {"./data/in.txt": "x\n"}, "outputs": {"./out/count.txt": "1"},
     "stdout": "run 1: x\n", "exit": 0},
    {"inputs": {"./data/in.txt": "y\n"}, "outputs": {"./out/count.txt": "2"},
     "stdout": "run 2: y\n", "exit": 0}]},
    {"name": "missing input", "runs": [{"inputs": {}, "outputs": {}, "stdout": "missing input\n",
                                        "exit": 3}]}]
AE_PY = SYN_PY.replace('"data/', '"./data/').replace('"out/', '"./out/')
# The ae task in Rust (xlang-route XL-2): the fake CERE's reply to an arm r prompt.
AE_RS = '''use std::fs;

fn main() {
    let text = match fs::read_to_string("./data/in.txt") {
        Ok(t) => t,
        Err(_) => {
            println!("missing input");
            std::process::exit(3);
        }
    };
    let n: i64 = fs::read_to_string("./out/count.txt").ok()
        .and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    fs::write("./out/count.txt", (n + 1).to_string()).unwrap();
    println!("run {}: {}", n + 1, text.trim());
}
'''


def ae_task(root, tid, ax=SYN_AX, py=AE_PY, tokens=120000, goal_tag="", **meta):
    """Write one synthetic ae task under `root`; `ax=None` is a drafting
    candidate; `meta` overrides task.json keys (value None drops the key)."""
    d = os.path.join(root, tid)
    os.makedirs(d)
    intent = SYN_INTENT.replace("tokens: 50000", f"tokens: {tokens}")
    intent = intent.replace("and echo", f"and echo{goal_tag}")
    tj = {"id": tid, "family": "f-" + tid, "tier": "T1", "canary": AE_CANARY,
          "drafted_by": "human", "category": "stateful",
          "examples": {"visible": AE_VISIBLE, "hidden": AE_HIDDEN}}
    tj.update(meta)
    tj = {k: v for k, v in tj.items() if v is not None}
    for name, text in (("intent.md", intent), ("task.json", json.dumps(tj, indent=1)),
                       ("reference.py", py), ("reference.ax", ax)):
        if text is not None:
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)
    return d


def path_lint_literals():
    """build.py's path lint judges only literals that name a file: a lone "/" (a
    separator) and "0/1" (a fraction) are not paths; a relative, absolute or
    climbing file name still is."""
    sys.path.insert(0, HERE)
    import build
    for s in ("/", "0/1", "12/31/2026", " / "):
        expect(f"path lint: {s!r} is not a path", not build.is_pathlike(s))
    for s in ("data/in.csv", "./out.txt", "/etc/passwd", "../x", "out/"):
        expect(f"path lint: {s!r} is a path", build.is_pathlike(s))


def ae_loader():
    """AE-3 loader: two references, refs-agree, family/tier/canary, require_ax,
    build.py --set-dir and genviab --set-dir/--candidates."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("ae3", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="ae-selftest-")
    try:
        good = ae_task(os.path.join(root, "ae-1"), "ae-good")
        t = gv.load_task(good)
        expect("ae3: a two-reference task loads with reference = the .ax text",
               t["set_mode"] == "ae" and t["reference"] == SYN_AX and t["reference_py"] == AE_PY,
               (t.get("set_mode"), t.get("reference_lang")))
        ae_task(os.path.join(root, "ae-1"), "ae-disagree", goal_tag=" (b)",
                ax=SYN_AX.replace("to_str(n + 1)", "to_str(1)"))
        ae_task(os.path.join(root, "ae-1"), "ae-nocanary", goal_tag=" (c)", canary=None)
        ae_task(os.path.join(root, "ae-1"), "ae-lowbudget", goal_tag=" (d)", tokens=50000)
        cand = ae_task(os.path.join(root, "cand"), "ae-cand", ax=None)
        try:
            gv.load_task(cand)
            strict = False
        except ValueError:
            strict = True
        c = gv.load_task(cand, require_ax=False)
        expect("ae3: a candidate without reference.ax loads only with require_ax=False",
               strict and c["reference"] is None and c["reference_py"] == AE_PY)
        rc, out = py(d, "build.py", "--set-dir", os.path.join(root, "ae-1"))
        man = json.load(open(os.path.join(root, "ae-1", "manifest.json")))
        rej = {r["id"]: r["defect"] for r in
               json.load(open(os.path.join(root, "ae-1", "rejected.json")))["mechanical"]}
        expect("ae3: build.py --set-dir keeps the agreeing pair, tier counts in the manifest",
               rc == 0 and [x["id"] for x in man["tasks"]] == ["ae-good"]
               and man["tiers"]["T1"] == 1 and man["tasks"][0]["family"] == "f-ae-good", out)
        expect("ae3: a disagreeing pair fails refs-agree",
               rej.get("ae-disagree", "").startswith("refs-agree: reference.ax disagrees"), rej)
        expect("ae3: a missing canary fails", "canary" in rej.get("ae-nocanary", ""), rej)
        expect("ae3: `tokens` below 120000 fails", "120000" in rej.get("ae-lowbudget", ""), rej)
        expect("ae3: ae defects stay out of the public rejected-ideas.json",
               "ae-1" not in json.load(open(os.path.join(d, "rejected-ideas.json")))
               .get("mechanical", {}))
        rc, out = py(d, "build.py", "--check", "--set-dir", os.path.join(root, "ae-1"))
        expect("ae3: build.py --check --set-dir exits 0 on its manifest", rc == 0, out)
        rc, out = py(d, "build.py", "--check", "--candidates", "--set-dir", os.path.join(root, "cand"))
        expect("ae3: --check --candidates passes a candidate before its reference.ax",
               rc == 0 and "PASS cand/ae-cand" in out, out)
        inside = os.path.join(d, "ae-inside")
        shutil.copytree(os.path.join(root, "cand"), inside)
        rc, out = py(d, "build.py", "--check", "--set-dir", inside)
        expect("ae3: an ae set inside the public repo is refused", rc == 2 and "public repo" in out, out)
        o = os.path.join(root, "out-cand")
        rc, out = py(d, "genviab.py", "run", "--set-dir", os.path.join(root, "cand"), "--candidates",
                     "--arm", "a", "--generator", "empty", "--out", o)
        rows = [json.loads(l) for l in open(os.path.join(o, "rows.jsonl"))] if rc == 0 else []
        expect("ae3: genviab runs arm a on --set-dir --candidates (rows carry family/tier)",
               rc == 0 and len(rows) == 1 and rows[0]["family"] == "f-ae-cand"
               and rows[0]["set"] == "cand" and not rows[0]["verified"], out[-600:])
        rc, out = py(d, "genviab.py", "run", "--set-dir", os.path.join(root, "ae-1"), "--arm", "a",
                     "--generator", "oracle", "--out", os.path.join(d, "o-ae"))
        expect("ae3: an ae run's --out inside the public repo is refused",
               rc == 1 and "inside the public repo" in out, out[-300:])
    finally:
        shutil.rmtree(d)
        shutil.rmtree(root)


# AE-2's four probe fixtures (spec AE-2 "Fail-first"). `ccp-type` pins the
# known-open numeric-leaf residual current at this build (tuple-patterns-spec
# O-LF-01 shape with an i64 / f64 pair: check rc 0, `cannot apply Add`).
# `steps` loops on one hidden run only, so the selftest pays one example
# timeout: no step budget reaches a graded run through the lift path at this
# build (genloop grants none; the sandbox forwards no AXON_MAX_STEPS), so the
# loop ends `timed out` (class `timeout`, an M2f failure), not `resource`.
AE2_FIXTURES = {
    "ccp-type": '''fn main() -> i64 {
    let s = match (1, 2.5) {
        (a, b) => to_str(a + b)
    }
    println(s)
    0
}
''',
    "partial": '''fn main() -> i64 {
    let v = [1, 2]
    println(to_str(v[len(v) + 3]))
    0
}
''',
    "steps": '''fn main() -> i64 {
    let text = match read_file("./data/in.txt") {
        Ok(t) => str_trim(t)
        Err(_) => ""
    }
    let n = 0
    while text == "x" {
        n = n + 1
    }
    println("done " + to_str(n))
    0
}
''',
    "wrong": '''fn main() -> i64 {
    println("nope")
    0
}
''',
}


def failure_class_fixtures():
    """AE-2: the four fixtures graded through the real binaries (arm a, oracle
    generator answering with the fixture, round 0 only), plus the ended-class
    parser on the strings genloop writes, and the report's M-lines."""
    sys.path.insert(0, HERE)
    import gv
    for ended, cls in (("faulted (status Some(3)): ⚠ DENIED: out of steps (axis: steps)", "resource"),
                       ("faulted (status Some(3)): ⚠ DENIED: x (axis: wall)", "resource"),
                       ("faulted (status Some(3)): ⚠ DENIED: x (axis: verify)", "other-fault"),
                       ("faulted (status None): 🛑 HALTED: the run was killed by SIGKILL", "halted"),
                       ("timed out after 20000 ms", "timeout"),
                       ("did not compile: x", "compile-failed")):
        expect(f"ae2: ended {ended[:40]!r} -> {cls}", gv.ended_class({"ended": ended}) == cls,
               gv.ended_class({"ended": ended}))
    if not have_binaries("ae2", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="ae-selftest-")
    try:
        for i, (name, src) in enumerate(AE2_FIXTURES.items()):
            ae_task(os.path.join(root, "fx"), name, ax=src, goal_tag=f" ({i})")
        o = os.path.join(root, "o")
        rc, out = py(d, "genviab.py", "run", "--set-dir", os.path.join(root, "fx"), "--candidates",
                     "--arm", "a", "--generator", "oracle", "--max-rounds", "0", "--parallel", "4",
                     "--out", o)
        rows = ({r["id"]: r for r in map(json.loads, open(os.path.join(o, "rows.jsonl")))}
                if rc == 0 else {})
        g = lambda tid, k: rows.get(tid, {}).get(k)
        expect("ae2: ccp-type: b_ccp, kind type-class", g("ccp-type", "b_ccp") is True
               and g("ccp-type", "b_ccp_kind") == "type-class", (out[-400:], rows.get("ccp-type")))
        expect("ae2: partial: b_ccp, kind partial-op", g("partial", "b_ccp") is True
               and g("partial", "b_ccp_kind") == "partial-op", rows.get("partial"))
        expect("ae2: steps: no CCP, b_runtime_fail (ends `timeout`, see AE2_FIXTURES)",
               g("steps", "b_ccp") is False and g("steps", "b_runtime_fail") is True
               and "timeout" in (g("steps", "b_ended_classes") or []), rows.get("steps"))
        expect("ae2: wrong: wrong-output, no CCP", g("wrong", "b_ccp") is False
               and g("wrong", "b_ended_classes") == ["wrong-output"]
               and g("wrong", "b_runtime_fail") is False, rows.get("wrong"))
        expect("ae2: rows carry the per-round fields",
               len(rows) == 4 and all(
                   r["check_ok_per_round"] == [True] and r["gates_ok_per_round"] == [True]
                   and r["first_green_round"] is None and r["truncated_rounds"] == []
                   and r["budget_stop"] is False and r["ccp_any_round"][1] == 1
                   for r in rows.values()), list(rows.values())[:1])
        rc, rep = py(d, "genviab.py", "report", o)
        expect("ae2: report prints the M1-M5 lines and the ended-class table",
               rc == 0 and all(s in rep for s in (
                   "M1 FT-pass: 0/4", "M2 CCP: 2/4", "M2s CCP-soundness: 1/4",
                   "M2f check-clean runtime failure: 3/4", "M3 Solve@0..3", "M4 false acceptance",
                   "| panic | 6 |", "| timeout | 1 |", "panic kinds: partial-op 3, type-class 3")), rep)
    finally:
        shutil.rmtree(d)
        shutil.rmtree(root)


class FakeCere:
    """A loopback OpenAI-compatible server (stdlib http.server): canned replies
    by `mode`, a `cere` block naming the server `build`, every chat request
    recorded (AE-1); the series' build probe is recorded apart in `probes`."""
    MODEL = "Qwen3.8-Flash-Next"

    def __init__(self):
        import http.server
        import threading
        fake = self
        self.mode, self.requests, self.auth, self.probes, self.build = "ok", [], [], [], "fx-lock-1"

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, doc):
                b = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.reply({"object": "list", "data": [{"id": FakeCere.MODEL, "object": "model",
                                                        "max_model_len": 262144}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                probe = body["messages"][0]["content"] == "genviab server-build probe: reply ok"
                (fake.probes if probe else fake.requests).append(body)
                if not probe:
                    fake.auth.append(self.headers.get("Authorization"))
                if fake.mode == "ebnf-400" and "ebnf" in body:   # LV-2: CERE refuses the grammar
                    b = b'{"error": {"message": "invalid grammar"}}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                self.reply(fake.completion(body))

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def completion(self, body):
        prompt = body["messages"][0]["content"]
        text = (f"```python\n{AE_PY}```\n" if "Python 3 program" in prompt
                else f"```rust\n{AE_RS}```\n" if "complete Rust program" in prompt
                else f"```axon\n{SYN_AX}```\n")
        if self.mode == "e0001" and "Python 3 program" not in prompt:
            # `arr_new`: card 2's habit list quotes it as a wrong form; it is still not in the card.
            text = "```axon\nfn main() -> i64 {\n    let v = arr_new()\n    0\n}\n```\n"
        if self.mode == "changed":
            text += "\n"
        if self.mode == "canary":     # every reply quotes task t2's (synthetic) canary
            text += f"\nsee {AE_CANARY2}\n"
        cap = body["max_tokens"]
        finish, out_tok = "stop", 50
        if self.mode == "length-at-cap":
            finish, out_tok = "length", cap
        elif self.mode == "length-below":
            finish, out_tok = "length", cap - 1
        elif self.mode == "repetition":
            finish = "repetition"
        model = "other-model" if self.mode == "substitute" else body["model"]
        # "redeploy": the series probe sees `build`, chat replies come from another one
        probe = prompt == "genviab server-build probe: reply ok"
        lock = self.build + "-redeployed" if self.mode == "redeploy" and not probe else self.build
        return {"id": "x", "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": out_tok,
                          "prompt_tokens_details": {"cached_tokens": 7}},
                "cere": {"recipe_id": "fx-recipe", "lock_sha256": lock,
                         "config_hash": "fx-config", "profile_id": "fx-profile"}}

    def close(self):
        self.httpd.shutdown()


def http_route():
    """AE-1 through a fake CERE: the provider rule, the token rule, `http` never
    runs oracle.sh, limits reach the body, truncation vs a transport cut, model
    substitution, an unpriced model, the token never on disk, the reply cache
    and its replay."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("ae1", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="ae-selftest-")
    fake = FakeCere()
    token = "selftest-token-" + "7" * 24
    try:
        with open(os.path.join(d, "drivers", "oracle.sh"), "w") as fh:
            fh.write(f"#!/bin/sh\ntouch {root}/oracle-ran\nexit 1\n")
        envf = os.path.join(root, "cere.env")
        with open(envf, "w") as fh:
            fh.write(f"CERE_TOKEN_TRAINLOOP=other\nCERE_TOKEN_AE={token}\n")
        nokey = os.path.join(root, "nokey.env")
        with open(nokey, "w") as fh:
            fh.write("CERE_TOKEN_TRAINLOOP=other\n")
        env = dict(os.environ, GENVIAB_SELFTEST="1", GENVIAB_HTTP_BASE_URL=fake.base,
                   GENVIAB_HTTP_ENV_FILE=envf, GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")
        env.pop("GENVIAB_CERE_TOKEN_KEY", None)
        ae_task(os.path.join(root, "ae-1"), "ae-good")
        py(d, "build.py", "--set-dir", os.path.join(root, "ae-1"))
        n = [0]

        def run(*extra, arm="a", e=env):
            n[0] += 1
            o = os.path.join(root, f"o{n[0]}")
            rc, out = py(d, "genviab.py", "run", "--set-dir", os.path.join(root, "ae-1"),
                         "--arm", arm, "--generator", "http", "--out", o, "--max-rounds", "0",
                         *extra, env=e)
            rp = os.path.join(o, "rows.jsonl")
            rows = [json.loads(l) for l in open(rp)] if os.path.exists(rp) else []
            calls = []
            for dp, _, fs in os.walk(os.path.join(o, "calls")):
                calls += [json.loads(l) for f in fs for l in open(os.path.join(dp, f))]
            return rc, out, rows, calls, o

        rc, out, rows, _, _ = run("--provider", "openrouter")
        expect("ae1: --provider other than cere is refused",
               rc == 1 and "only ['cere']" in out and not fake.requests, out[-300:])
        r = subprocess.run([sys.executable, "-B", os.path.join(d, "drivers", "http-program.py")],
                           input="x", capture_output=True, text=True,
                           env=dict(env, GENVIAB_HTTP_ENV_FILE=nokey,
                                    GENVIAB_MODEL_LOG=os.path.join(root, "nokey.jsonl")))
        expect("ae1: no CERE_TOKEN_AE in the env file: refused before any request, no fallback",
               r.returncode == 4 and "CERE_TOKEN_AE" in r.stderr and not fake.requests, r.stderr)
        rc, out, rows, _, _ = run("--model", "unpriced-model")
        expect("ae1: an unpriced model is refused before the first call",
               rc == 1 and "no list price" in out and not fake.requests, out[-300:])
        res = {arm: run("--seed", "5", "--temperature", "0.3", "--max-tokens", "1234", arm=arm)
               for arm in ("a", "c")}
        ok = all(x[0] == 0 and len(x[2]) == 1 and x[2][0]["verified"] for x in res.values())
        expect("ae1: --generator http runs arms a and c and never runs oracle.sh",
               ok and not os.path.exists(os.path.join(root, "oracle-ran")),
               [(x[0], x[1][-300:]) for x in res.values()])
        expect("ae1: seed/temperature/max_tokens reach the request body with the AE bearer",
               bool(fake.requests) and all((b["seed"], b["temperature"], b["max_tokens"])
                                           == (5, 0.3, 1234) for b in fake.requests)
               and fake.auth[0] == "Bearer " + token, fake.requests[:1])
        calls = res["a"][3] + res["c"][3]
        expect("ae1: the call row records cached tokens, finish reason, reply sha",
               bool(calls) and all(c["cached_tokens"] == 7 and c["finish_reason"] == "stop"
                                   and c["reply_sha256"] and c["provider"] == "cere"
                                   for c in calls), calls[:1])
        fake.mode = "length-at-cap"
        rc, out, rows, calls, _ = run()
        expect("ae1: finish_reason length at the declared cap is truncated: a failed round, not infra",
               rc == 0 and len(rows) == 1 and rows[0]["truncated_rounds"] == [0]
               and not rows[0]["b_verified"] and not rows[0]["verified"] and not rows[0]["infra"]
               # F7: an accepted final cut at the cap is accepted and not verified (M4)
               and rows[0]["accepted"] and rows[0]["false_acceptance"],
               (out[-300:], rows))
        fake.mode = "length-below"
        rc, out, rows, calls, _ = run()
        expect("ae1: a cut below the declared max_tokens is infra",
               rc == 0 and len(rows) == 1 and rows[0]["infra"], (out[-300:], rows))
        fake.mode = "substitute"
        rc, out, rows, calls, _ = run()
        expect("ae1: a served model other than the requested one is infra (model_substituted)",
               rc == 0 and len(rows) == 1 and rows[0]["model_substituted"] and rows[0]["infra"], rows)
        fake.mode = "redeploy"
        cache = os.path.join(root, "cache-redeploy")
        rc, out, rows, calls, _ = run("--cache-dir", cache)
        expect("ae1: a reply from another server build than the series pins is infra and never cached",
               rc == 0 and len(rows) == 1 and rows[0]["infra"] and not rows[0]["verified"]
               and calls and all(c["build_changed"] and c["exit"] == 1 for c in calls)
               and not (os.path.isdir(cache) and any(os.scandir(cache))), (rows, calls[:1]))
        fake.mode = "ok"
        cache = os.path.join(root, "cache")
        before = len(fake.requests)
        run("--cache-dir", cache)
        first = len(fake.requests) - before
        rc, out, rows, calls, _ = run("--cache-dir", cache)
        expect("ae1: a second identical call is a cache hit with zero requests",
               first == 1 and len(fake.requests) - before == 1 and len(rows) == 1
               and rows[0]["cache_hits"] == 1 and rows[0]["verified"],
               (first, len(fake.requests) - before, rows))
        # F5: a re-deployed server (new lock in the `cere` block) is a new series: a cache miss.
        fake.build = "fx-lock-2"
        before = len(fake.requests)
        rc, out, rows, calls, _ = run("--cache-dir", cache)
        fake.build = "fx-lock-1"
        expect("ae1: a new server build is a new series and misses the reply cache",
               len(fake.requests) - before == 1 and len(rows) == 1 and rows[0]["cache_hits"] == 0
               and bool(fake.probes), (len(fake.requests) - before, rows, len(fake.probes)))
        fake.mode = "changed"
        rc, out, rows, calls, o = run("--cache-dir", cache, e=dict(env, GENVIAB_REPLAY_MIN="5"))
        expect("ae1: a forced replay with a different reply disables the cache and records it",
               len(rows) == 1 and rows[0]["replay_mismatches"] == 1
               and os.path.exists(os.path.join(o, "run-state", "cache-disabled"))
               and "D4 violated" in out, (out[-300:], rows))
        leaked = [os.path.join(dp, f) for top in (root, os.path.join(d, "results"))
                  for dp, _, fs in os.walk(top) for f in fs
                  if f != "cere.env" and token in open(os.path.join(dp, f), errors="replace").read()]
        expect("ae1: the token never appears in a file under the out dirs", not leaked, leaked)
        # F6: the replay knobs bind only under GENVIAB_SELFTEST=1 (a subprocess: this
        # process's environment is shared with the AE-2 fixture thread).
        probe = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('h', sys.argv[1]); "
                 "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                 "print(m.take_replay(sys.argv[2], 'k' * 64))")
        knobs = dict(os.environ, GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")
        knobs.pop("GENVIAB_SELFTEST", None)
        take = lambda e, st: subprocess.run(
            [sys.executable, "-B", "-c", probe, os.path.join(d, "drivers", "http-program.py"),
             os.path.join(root, st)], env=e, capture_output=True, text=True).stdout.strip()
        prod, st = take(knobs, "f6-a"), take(dict(knobs, GENVIAB_SELFTEST="1"), "f6-b")
        expect("ae1: GENVIAB_REPLAY_MIN/_FRACTION are ignored outside the selftest (D4 replay stays on)",
               prod == "True" and st == "False", (prod, st))
        # F8: every cache-key component changes the key (a dropped one would hit).
        import importlib.util
        ks = importlib.util.spec_from_file_location("http_program_keys",
                                                    os.path.join(d, "drivers", "http-program.py"))
        km = importlib.util.module_from_spec(ks)
        ks.loader.exec_module(km)
        k0 = ("p" * 64, "cere:m:s", 0.7, 0, 8192, "d" * 64)
        keys = {km.cache_key(*k0)} | {km.cache_key(*(k0[:i] + (v,) + k0[i + 1:])) for i, v in
                                      enumerate(("q" * 64, "cere:m:t", 0.3, 1, 4096, "e" * 64))}
        expect("ae1: a changed prompt, series, temperature, seed, max_tokens or driver misses the cache",
               len(keys) == 7, len(keys))
        import time
        drv = os.path.join(d, "drivers", "http-program.py")

        def direct(prompt, **kw):
            e = dict(env, GENVIAB_MODEL=FakeCere.MODEL,
                     GENVIAB_MODEL_LOG=os.path.join(root, "direct.jsonl"), **kw)
            n0 = len(fake.requests)
            r = subprocess.run([sys.executable, "-B", drv], input=prompt, env=e,
                               capture_output=True, text=True)
            return r.returncode, len(fake.requests) - n0, r.stderr
        cache2, fresh = os.path.join(root, "cache2"), os.path.join(root, "rs-fresh")
        os.makedirs(fresh)
        stored = lambda: sum(len(fs) for _, _, fs in os.walk(cache2))
        live = dict(GENVIAB_CACHE_DIR=cache2, GENVIAB_RUN_STATE=fresh)
        dead = dict(GENVIAB_CACHE_DIR=cache2, GENVIAB_RUN_STATE=os.path.join(o, "run-state"))
        seq = [direct("p-direct", **live)[1], direct("p-direct", **live)[1]]
        n_stored = stored()
        seq += [direct("p-direct", **dead)[1], direct("p-new", **dead)[1]]
        expect("ae1: after a replay mismatch the run neither reads nor writes the cache",
               seq == [1, 0, 1, 1] and n_stored > 0 and stored() == n_stored, (seq, n_stored, stored()))
        late = direct("p-late", GENVIAB_DEADLINE=str(time.time() - 5))
        ontime = direct("p-late", GENVIAB_DEADLINE=str(time.time() + 600))
        expect("ae4: no request starts past the run's window end (GENVIAB_DEADLINE): infra, not a call",
               late[:2] == (1, 0) and "window ended" in late[2] and ontime[:2] == (0, 1),
               (late, ontime))
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


AE_FX_GOALS = (" (one)", " (two)", " (three)", " (four)", " (five)", " (six)")
FIXTURE_BIN = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "axon 0.1.0 (fixture-{tag})"; exit 0; fi
echo "$1" >> {log}
exec {real} "$@"
"""


def fixture_bins(root, tag, gv):
    """A binary dir whose `axon` differs from the real one only in a --version
    marker and logs every call (AE-4: a base row is graded with the base binary)."""
    d = os.path.join(root, f"bin-{tag}")
    os.makedirs(d)
    log = os.path.join(root, f"{tag}.log")
    for name, text in (("axon", FIXTURE_BIN.format(tag=tag, log=log, real=gv.AXON)),
                       ("axon-intent", f'#!/bin/sh\nexec {gv.AXON_INTENT} "$@"\n')):
        p = os.path.join(d, name)
        with open(p, "w") as fh:
            fh.write(text)
        os.chmod(p, 0o755)
    return d, log


def ae_set(root, name, n):
    set_dir = os.path.join(root, name)
    for i in range(n):
        ae_task(set_dir, f"t{i + 1}", goal_tag=AE_FX_GOALS[i], tier=("T1", "T2", "T3")[i % 3])
    return set_dir


def ae_runner():
    """AE-4/AE-5/AE-6: ae.py over a 6-task fixture set with oracle and empty
    generators on two marker-only fixture binaries, the statistics calls, the
    schema, rows_sha256, the canary check, and --confirm + classes through the
    fake CERE."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("ae4", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="ae-selftest-")
    fake = FakeCere()
    try:
        set_dir = ae_set(root, "ae-fx", 6)
        rc, out = py(d, "build.py", "--set-dir", set_dir)
        man_sha = gv.sha256_file(os.path.join(set_dir, "manifest.json"))
        base, base_log = fixture_bins(root, "base", gv)
        cand, cand_log = fixture_bins(root, "cand", gv)
        prereg = os.path.join(root, "PREREG-ae.md")
        with open(prereg, "w") as fh:
            fh.write(f"# PREREG\n\n**Status: FROZEN (selftest)**\n\n- set version: `ae-fx-1.0`\n"
                     f"- manifest sha256: `{man_sha}`\n")
        pub = os.path.join(root, "pub")
        os.makedirs(pub)
        subprocess.run(["git", "init", "-q", pub], check=True)
        runs, hist = os.path.join(root, "runs"), os.path.join(root, "history.jsonl")
        env = dict(os.environ, GENVIAB_SELFTEST="1", AE_PUBLIC_ROOT=pub)

        def ae(*args, e=env):
            return py(d, "ae.py", *args, env=e)

        def run(gen, label, *extra, e=env):
            return ae("run", "--set-dir", set_dir, "--label", label, "--base-bin", base,
                      "--cand-bin", cand, "--seeds", "0", "--generator", gen, "--runs-dir", runs,
                      "--history", hist, "--prereg", prereg, "--parallel", "6", *extra, e=e)

        hrows = lambda: [json.loads(l) for l in open(hist)] if os.path.exists(hist) else []
        with open(prereg + ".bad", "w") as fh:
            fh.write(open(prereg).read().replace(man_sha, "0" * 64))
        rc, out = ae("run", "--set-dir", set_dir, "--label", "x", "--base-bin", base, "--cand-bin",
                     cand, "--generator", "oracle", "--runs-dir", runs, "--prereg", prereg + ".bad")
        expect("ae4: a manifest sha other than PREREG's is refused", rc == 1 and "not PREREG" in out,
               out[-300:])
        rc_o, out_o = run("oracle", "fx-oracle")
        rc_e, out_e = run("empty", "fx-empty")
        h = hrows()
        o = next((r for r in h if r["label"] == "fx-oracle"), None)
        em = next((r for r in h if r["label"] == "fx-empty"), None)
        sys.path.insert(0, d)
        import ae as AE
        expect("ae4: oracle and empty runs each append one trend row that validates",
               rc_o == 0 and rc_e == 0 and len(h) == 2 and not any(AE.validate_row(r) for r in h),
               (out_o[-600:], out_e[-600:], [AE.validate_row(r) for r in h]))
        if o and em:
            expect("ae4: Δ is exactly 0 and paired_mode is regrade (two copies of one binary)",
                   o["paired"]["delta_ft_pass"] == 0 and o["paired_mode"] == "regrade"
                   and em["paired"]["delta_ft_pass"] == 0, (o["paired"], o["paired_mode"]))
            expect("ae4: oracle FT-pass is 1.0 and empty 0",
                   o["metrics"]["cand"]["ft_pass"] == 1.0 and o["metrics"]["base"]["ft_pass"] == 1.0
                   and em["metrics"]["cand"]["ft_pass"] == 0.0,
                   (o["metrics"]["cand"]["ft_pass"], em["metrics"]["cand"]["ft_pass"]))
            hist_row = {"set": {"version": "v"}, "model": {"series": "s"}, "python": {"ft_pass": 0.25}}
            drift = AE.python_block([{"id": "x", "b_verified": True, "verified": True}], [],
                                    [hist_row], "v", "s")["drift_vs_last"]
            expect("ae6: the row carries python (arm c once per run) and drift_vs_last",
                   o["python"] and o["python"]["ft_pass"] == 1.0 and o["python"]["gap_ft"] == 0.0
                   and em["python"]["ft_pass"] == 0.0 and drift == 0.75, (o["python"], drift))
            # F3: §2 M5 is arm c - arm a: oracle Python (1.0) against empty Axon (0.0) is +1.
            rr = lambda run_id, b: [json.loads(l) for l in
                                    open(os.path.join(runs, run_id, b, "rows.jsonl")) if l.strip()]
            gap = AE.python_block(rr(o["run_id"], "python"), rr(em["run_id"], "cand"), [], "v", "s")
            expect("ae6: the Python gap is arm c - arm a (spec §2 M5)",
                   gap["gap_ft"] == 1.0 and gap["gap_solve3"] == 1.0, gap)
            calls = lambda p: open(p).read().split().count("check") if os.path.exists(p) else 0
            expect("ae4: each binary's rows are graded with that binary (version markers pinned)",
                   o["base"]["git_head"] == "fixture-base" and o["cand"]["git_head"] == "fixture-cand"
                   and calls(base_log) > 0 and calls(base_log) == calls(cand_log),
                   (o["base"]["git_head"], calls(base_log), calls(cand_log)))
            rc, rep = ae("report", o["run_id"], "--runs-dir", runs, "--history", hist)
            expect("ae4: the report names the set and drafter, then the flag and the Python gap",
                   rc == 0 and rep.startswith("ae-fx-1.0, drafted by human")
                   and "-> NO CHANGE" in rep and "(advisory: never blocks)" in rep
                   and "Python (arm c, M5)" in rep and "top failure classes" in rep, rep[:900])
            with open(os.path.join(runs, o["run_id"], "base", "rows.jsonl"), "a") as fh:
                fh.write("{}\n")
            rc, rep = ae("report", o["run_id"], "--runs-dir", runs, "--history", hist)
            expect("ae4: a row whose rows_sha256 mismatches is refused",
                   rc == 1 and "rows_sha256" in rep, rep[-300:])
        bad = dict(o or {}, schema="axon-ae/0", extra=1)
        expect("ae4: the schema check refuses a malformed row",
               len(AE.validate_row(bad)) >= 2 and AE.validate_row({}) != [], AE.validate_row(bad))
        seen = []
        real_ci = AE.stats.SignFlip.ci
        AE.stats.SignFlip.ci = lambda self, alpha=0.05, **k: seen.append(alpha) or real_ci(self, alpha, **k)
        try:
            sf = AE.signflip({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": "f1", "b": "f2", "c": "f3"})
        finally:
            AE.stats.SignFlip.ci = real_ci
        expect("ae4: the CI call passes alpha=0.025 and p is two-sided (3 families, exact: 2 x 1/8)",
               seen == [0.025] and sf["method"] == "exact" and abs(sf["p_two_sided"] - 0.25) < 1e-9,
               (seen, sf))
        # F8: a negative, unequal-magnitude Δ tells 2*min(p+, p-) (= 2 x 2/8) from 2*p+ (= 1).
        mixed = AE.signflip({"a": -1.0, "b": -0.5, "c": 0.25}, {"a": "f1", "b": "f2", "c": "f3"})
        expect("ae4: p is 2*min(p_greater, p_less) on mixed-sign Δs (exact: 0.5, not 1.0)",
               abs(mixed["p_two_sided"] - 0.5) < 1e-9, mixed)
        import argparse
        dn = argparse.Namespace(generator="http", model="m", effort=None, provider="cere",
                                temperature=0.7, seed=0, max_tokens=8, cache_dir=None, deadline=123.5)
        expect("ae4: ae.py's window end reaches the http driver (GENVIAB_DEADLINE)",
               AE.G.driver_env(dn, {"id": "t"}, "a", os.devnull).get("GENVIAB_DEADLINE") == "123.5")
        # F4: a class key keeps the construct, never a key or value from an example.
        keys = (AE.construct_of('map_get: key "q-secret-7" not found'),
                AE.construct_of("index 5 out of bounds (len 2) at 'q secret'"),
                AE.construct_of("panic: q-secret text"), AE.construct_of("q-secret free text"),
                AE.normalise('type mismatch: found "q-secret"', ""))
        expect("ae5: panic and diagnostic class keys drop quoted spans and free text (no task data)",
               keys == ('map_get: key "_" not found', "index N out of bounds (len N) at '_'",
                        "panic(_)", "other", 'type mismatch: found "_"')
               and not any("secret" in k for k in keys), keys)
        r0 = {"run_id": "r1", "design": "paired", "flag": "REGRESSION-UNCONFIRMED"}
        conf = lambda hi: {"run_id": "r2", "design": "confirm", "confirms": "r1",
                           "paired": {"ci95": [-0.3, hi]}}
        expect("ae4: the report resolves a fixture pair to REGRESSION / NOT CONFIRMED",
               AE.resolve_flag(r0, []) == "REGRESSION-UNCONFIRMED"
               and AE.resolve_flag(r0, [conf(-0.05)]) == "REGRESSION"
               and AE.resolve_flag(r0, [conf(0.0)]) == "NOT CONFIRMED"
               and AE.flag_of({"ci95": [-0.3, -0.1]}, "paired") == "REGRESSION-UNCONFIRMED"
               and AE.flag_of({"ci95": [0.1, 0.3]}, "paired") == "IMPROVED")
        import datetime as dt
        try:
            AE.window_end(dt.datetime(2026, 11, 10, 3, 0), None, True)
            blackout = False
        except AE.Refused:
            blackout = True
        expect("ae4: a CERE run never starts 01:30-08:00 and stops dispatching at 01:30",
               blackout and AE.window_end(dt.datetime(2026, 11, 10, 22, 0), None, True)
               == dt.datetime(2026, 11, 11, 1, 30))
        expect("ae4: --ignore-blackout starts inside the blackout and keeps only --until",
               AE.window_end(dt.datetime(2026, 11, 10, 3, 0), None, True, True) is None
               and AE.window_end(dt.datetime(2026, 11, 10, 22, 0), "23:00", True, True)
               == dt.datetime(2026, 11, 10, 23, 0))
        with open(os.path.join(pub, "fixture.txt"), "w") as fh:
            fh.write(f"canary {AE_CANARY}\n")
        subprocess.run(["git", "-C", pub, "add", "fixture.txt"], check=True)
        rc, out = ae("check-canaries", "--set-dir", set_dir)
        expect("ae4: a canary in a fixture file under git ls-files fails the check",
               rc == 1 and "fixture.txt" in out, out[-300:])
        subprocess.run(["git", "-C", pub, "rm", "-q", "--cached", "fixture.txt"], check=True)

        # --confirm and classes through the fake CERE (a check error in every round).
        hset = ae_set(root, "ae-http", 2)
        py(d, "build.py", "--set-dir", hset)
        envf = os.path.join(root, "cere.env")
        with open(envf, "w") as fh:
            fh.write("CERE_TOKEN_AE=selftest-token\n")
        he = dict(env, GENVIAB_HTTP_BASE_URL=fake.base, GENVIAB_HTTP_ENV_FILE=envf,
                  GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")
        fake.mode = "e0001"
        hrun = lambda *x: ae("run", "--set-dir", hset, "--label", "fx-http", "--runs-dir", runs,
                             "--prereg", os.path.join(root, "unfrozen.md"), "--pilot", "--parallel", "4",
                             "--cache-dir", os.path.join(root, "cache"), *x, e=he)
        rc1, out1 = hrun("--base-bin", base, "--cand-bin", cand, "--seeds", "0")
        first = sorted(os.listdir(runs))
        rid1 = next((x for x in first if x.endswith("fx-http")), None)
        rc2, out2 = hrun("--confirm", rid1 or "none")
        rid2 = next((x for x in sorted(os.listdir(runs)) if x not in first), None)
        r2 = json.load(open(os.path.join(runs, rid2, "row.json"))) if rid2 else {}
        expect("ae4: a --confirm run uses none of the first run's seeds and makes 0 cache hits",
               rc1 == 0 and rc2 == 0 and r2.get("design") == "confirm" and r2.get("confirms") == rid1
               and r2["model"]["seeds"] == [1] and r2["cache"]["hits"] == 0
               and r2["cost"]["calls"] > 0 and not AE.validate_row(r2),
               (out1[-400:], out2[-400:], r2.get("model"), r2.get("cache")))
        rc, out = ae("classes", rid1 or "none", rid2 or "none", "--runs-dir", runs, "--history", hist)
        task_text = gv.goal(open(os.path.join(hset, "t1", "intent.md")).read())
        stanza = out.split("## draft opportunities stanzas", 1)[-1]
        expect("ae5: classes prints the class table, stall rates and a draft stanza without task text",
               rc == 0 and "| E0001 cannot find name `arr_new`" in out
               and "card/docs" in out and "| E0001 | " in out and "### (draft)" in stanza
               and task_text not in stanza and "t1" not in stanza, out[-1500:])
        card = AE.card_text(cand)
        wrong = [n for n in ("arr_new", "arr_pop", "arr_remove", "arr_copy", "int", "unwrap",
                             "is_err", "unwrap_or", "Vec") if AE.name_in_card(n, card)]
        right = [n for n in ("arr_push", "to_str", "arr_take", "parse_int", "dict_from_pairs")
                 if not AE.name_in_card(n, card)]
        expect("ae5: a habit row's wrong form is not a name in the card; its Axon form and the builtins are",
               card is not None and not wrong and not right, (wrong, right))
        # F1: a reply quoting another task's canary is flagged (spec AE-3 rule 3).
        cset = os.path.join(root, "ae-can")
        ae_task(cset, "t1", goal_tag=" (one)")
        ae_task(cset, "t2", goal_tag=" (two)", canary=AE_CANARY2)
        py(d, "build.py", "--set-dir", cset)
        fake.mode = "canary"
        rc, out = ae("run", "--set-dir", cset, "--label", "fx-canary", "--runs-dir", runs,
                     "--prereg", os.path.join(root, "unfrozen.md"), "--pilot", "--parallel", "4",
                     "--cache-dir", os.path.join(root, "cache-can"), "--base-bin", base,
                     "--cand-bin", cand, "--seeds", "0", e=he)
        fake.mode = "e0001"
        rid = next((x for x in sorted(os.listdir(runs)) if x.endswith("fx-canary")), None)
        hp = os.path.join(runs, rid or "none", "canary-hits.json")
        hits = json.load(open(hp)) if os.path.exists(hp) else None
        crow = json.load(open(os.path.join(runs, rid, "row.json"))) if rid and os.path.exists(
            os.path.join(runs, rid, "row.json")) else {}
        expect("ae4: a reply holding another task's canary is flagged; its own task's is not",
               rc == 0 and hits and {h["task"] for h in hits} == {"t1"}
               and {h["canary_of"] for h in hits} == {"t2"} and len(hits) == 3
               and "CANARY in replies: 3" in (crow.get("notes") or ""), (out[-600:], hits, crow.get("notes")))
        ae_weekly_screen(d, root, hset, he, gv)
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


LEVER_GRAMMAR = 'root ::= "fn main() -> i64 {\\n    0\\n}\\n"\n'
LEVER_BIN = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "axon 0.1.0 (fixture-lever)"; exit 0; fi
if [ "$1" = "grammar" ]; then printf '%s' '{grammar}'; exit 0; fi
exec {real} "$@"
"""
LEVER_INTENT_BIN = """#!/bin/sh
echo "$*" >> {log}
if [ -n "${{GENVIAB_EBNF+x}}" ]; then echo "env GENVIAB_EBNF=$GENVIAB_EBNF" >> {log}; fi
exec {real} "$@"
"""


def lever_bins(root, gv):
    """generation-levers LV-0/LV-2: ONE binary dir for both arms (a lever run
    needs byte-equal binaries). Its `axon` prints a fixed grammar for `axon
    grammar` (lane A has no LV-1) and runs the real one otherwise; its
    `axon-intent` logs every argv, and GENVIAB_EBNF when its env has it."""
    d = os.path.join(root, "bin-lever")
    os.makedirs(d)
    log = os.path.join(root, "lever-argv.log")
    for name, text in (("axon", LEVER_BIN.format(grammar=LEVER_GRAMMAR, real=gv.AXON)),
                       ("axon-intent", LEVER_INTENT_BIN.format(log=log, real=gv.AXON_INTENT))):
        p = os.path.join(d, name)
        with open(p, "w") as fh:
            fh.write(text)
        os.chmod(p, 0o755)
    return d, log


def lever_runs():
    """generation-levers LV-0 (`ae.py run --cand-lever ebnf|card-slice`) and
    LV-2 (the http driver sends the grammar): the refusals, which arm gets the
    lever, resample with no share dir, the lever in meta and the trend row, the
    grammar in the body, row and cache key, `repetition` in a lever run, and a
    400 on `ebnf` as infra."""
    sys.path.insert(0, HERE)
    import gv
    if not have_binaries("lv0", gv):
        return
    d = scratch()
    root = tempfile.mkdtemp(prefix="ae-selftest-")
    fake = FakeCere()
    try:
        sys.path.insert(0, d)
        import ae as AE
        set_dir = ae_set(root, "lv-fx", 2)
        py(d, "build.py", "--set-dir", set_dir)
        man_sha = gv.sha256_file(os.path.join(set_dir, "manifest.json"))
        lever, argv_log = lever_bins(root, gv)
        other, _ = fixture_bins(root, "other", gv)
        prereg = os.path.join(root, "PREREG-ae.md")
        with open(prereg, "w") as fh:
            fh.write(f"# PREREG\n\n**Status: FROZEN (selftest)**\n\n- set version: `lv-fx-1.0`\n"
                     f"- manifest sha256: `{man_sha}`\n")
        pub = os.path.join(root, "pub")
        os.makedirs(pub)
        subprocess.run(["git", "init", "-q", pub], check=True)
        runs, hist = os.path.join(root, "runs"), os.path.join(root, "history.jsonl")
        envf = os.path.join(root, "cere.env")
        with open(envf, "w") as fh:
            fh.write("CERE_TOKEN_AE=selftest-token\n")
        env = dict(os.environ, GENVIAB_SELFTEST="1", AE_PUBLIC_ROOT=pub,
                   GENVIAB_HTTP_BASE_URL=fake.base, GENVIAB_HTTP_ENV_FILE=envf,
                   GENVIAB_REPLAY_MIN="0", GENVIAB_REPLAY_FRACTION="0")

        def run(gen, label, *extra, base=lever, cand=lever, e=env):
            before = set(os.listdir(runs)) if os.path.isdir(runs) else set()
            rc, out = py(d, "ae.py", "run", "--set-dir", set_dir, "--label", label,
                         "--base-bin", base, "--cand-bin", cand, "--seeds", "0",
                         "--generator", gen, "--runs-dir", runs, "--history", hist,
                         "--prereg", prereg, "--parallel", "4",
                         "--cache-dir", os.path.join(root, "cache-" + label), *extra, env=e)
            new = sorted(set(os.listdir(runs)) - before) if os.path.isdir(runs) else []
            rd = os.path.join(runs, new[0]) if new else None
            load = lambda n: json.load(open(os.path.join(rd, n))) if rd and os.path.exists(
                os.path.join(rd, n)) else {}
            return rc, out, rd, load("meta.json"), load("row.json")

        def bin_rows(rd, b, what):
            if what == "calls":
                out = []
                for dp, _, fs in os.walk(os.path.join(rd or "none", b, "s0", "calls")):
                    out += [json.loads(l) for f in fs for l in open(os.path.join(dp, f)) if l.strip()]
                return out
            p = os.path.join(rd or "none", b, "rows.jsonl")
            return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []

        # LV-0 refusals: before any call.
        n0 = len(fake.requests)
        rc, out, rd, _, _ = run("http", "lv-diff", "--cand-lever", "ebnf", cand=other)
        expect("lv0: a lever run with different base and cand binaries is refused",
               rc == 1 and "byte-equal" in out and len(fake.requests) == n0 and rd is None,
               out[-300:])
        rc, out, rd, _, _ = run("http", "lv-ecc", "--cand-lever", "card-slice", "--expect-card-change")
        expect("lv0: --expect-card-change with a lever is refused",
               rc == 1 and "--expect-card-change" in out and len(fake.requests) == n0 and rd is None,
               out[-300:])

        # LV-0 + LV-2: an ebnf lever run through the fake CERE.
        n0 = len(fake.requests)
        rc, out, rd, meta, row = run("http", "lv-ebnf", "--cand-lever", "ebnf", "--pilot")
        bodies = fake.requests[n0:]
        calls = {b: bin_rows(rd, b, "calls") for b in AE.BINS}
        gsha = gv.sha256_bytes(LEVER_GRAMMAR.encode())
        expect("lv0: an ebnf lever run completes on byte-equal binaries",
               rc == 0 and meta and calls["cand"] and calls["base"], out[-600:])
        expect("lv2: only the cand driver sends `ebnf` (the fake `axon grammar` text) and records its sha",
               bool(calls["cand"]) and all(c.get("grammar_sha256") == gsha for c in calls["cand"])
               and bool(calls["base"]) and all(c.get("grammar_sha256") is None for c in calls["base"])
               and sum("ebnf" in b for b in bodies) == len(calls["cand"])
               and all(b["ebnf"] == LEVER_GRAMMAR for b in bodies if "ebnf" in b),
               ([c.get("grammar_sha256") for c in calls["cand"] + calls["base"]],
                sum("ebnf" in b for b in bodies), len(bodies)))
        expect("lv0: an ebnf lever run is resample with no share dir",
               meta.get("paired_mode") == "resample" and rd
               and not os.path.exists(os.path.join(rd, "share"))
               and not any(c.get("shared") for c in calls["cand"] + calls["base"]),
               (meta.get("paired_mode"), rd and os.listdir(rd)))
        expect("lv0: meta and the trend row record the lever",
               meta.get("lever") == "ebnf" and row.get("lever") == "ebnf" and not AE.validate_row(row),
               (meta.get("lever"), row.get("lever"), AE.validate_row(row)))
        # The two arms' replies to one prompt never share a cache entry.
        keys = {b: {c["prompt_sha256"]: c["cache_key"] for c in calls[b]} for b in AE.BINS}
        common = set(keys["base"]) & set(keys["cand"])
        expect("lv2: the grammar's sha joins the cache key (same prompt, different key per arm)",
               bool(common) and all(keys["base"][p] != keys["cand"][p] for p in common),
               (len(common),))
        envl = [l for l in open(argv_log) if l.startswith("env GENVIAB_EBNF=")]
        expect("lv2: the cand axon-intent (so its driver) gets GENVIAB_EBNF=1 (control for lv-none-http)",
               bool(envl) and all(l.strip() == "env GENVIAB_EBNF=1" for l in envl), envl[:2])

        # LV-0: a card-slice lever run (oracle: no model call) appends a trend row.
        open(argv_log, "w").close()
        rc, out, rd, meta, row = run("oracle", "lv-slice", "--cand-lever", "card-slice")
        argv = [l.split() for l in open(argv_log) if l.startswith("compile ")]
        sliced = lambda a: "--card-sections" in a and a[a.index("--card-sections") + 1] == "auto"
        prompt_runs = [a for a in argv if "--max-rounds" in a and a[a.index("--max-rounds") + 1] == "0"]
        # (grading's own `compile` calls lift a program: no generation, no card)
        task_runs = [a for a in argv if a not in prompt_runs and "--generate" in a]
        arm_of = lambda a: next((b for b in AE.BINS if f"/{b}/s0/" in a[a.index("--transcript") + 1]),
                                None)
        n_tasks = 2
        expect("lv0: card-slice adds --card-sections auto to the cand argv only (task runs and round0_prompt_sha)",
               rc == 0 and len(prompt_runs) == 2 * n_tasks
               and sum(map(sliced, prompt_runs)) == n_tasks
               and len(task_runs) == 2 * n_tasks
               and all(sliced(a) == (arm_of(a) == "cand") for a in task_runs),
               (rc, out[-400:], [(arm_of(a) if "--transcript" in a else None, sliced(a)) for a in argv]))
        bp = meta.get("bins") or {}
        expect("lv0: a card-slice run's cand prompt_set_sha256 differs from base's",
               bp and bp["cand"]["pins"]["prompt_set_sha256"] != bp["base"]["pins"]["prompt_set_sha256"]
               and meta.get("paired_mode") == "resample", bp and [bp[b]["pins"]["prompt_set_sha256"]
                                                                  for b in AE.BINS])
        h = [json.loads(l) for l in open(hist)] if os.path.exists(hist) else []
        hr = next((x for x in h if x["label"] == "lv-slice"), {})
        expect("lv0: the card-slice run's history row carries the lever and validates",
               hr.get("lever") == "card-slice" and not AE.validate_row(hr) and meta.get("lever") == "card-slice",
               (hr.get("lever"), AE.validate_row(hr) if hr else "no row", out[-300:]))
        open(argv_log, "w").close()
        rc, out, rd, meta, row = run("oracle", "lv-none")
        expect("lv0: a lever-less run records lever null and keeps regrade on equal prompts",
               rc == 0 and meta.get("lever", "absent") is None and row.get("lever", "absent") is None
               and meta.get("paired_mode") == "regrade" and not AE.validate_row(row),
               (meta.get("lever", "absent"), meta.get("paired_mode")))
        argv = [l.split() for l in open(argv_log) if l.startswith("compile ")]
        expect("lv0: a lever-less run's compile argv never has --card-sections",
               argv and not any("--card-sections" in a for a in argv), len(argv))
        # A lever-less http run, with GENVIAB_EBNF=1 in the operator's shell: no
        # argv, driver env, request or calls row carries a lever (LV-0 acceptance).
        # The driver env is the env of the task runs (`--generate`, rounds not 0);
        # the round-0 capture and grading's lift run no driver.
        open(argv_log, "w").close()
        n0 = len(fake.requests)
        rc, out, rd, meta, row = run("http", "lv-none-http", "--pilot", e=dict(env, GENVIAB_EBNF="1"))
        log_lines = open(argv_log).read().splitlines() + [""]
        logged = [(l.split(), log_lines[i + 1].startswith("env GENVIAB_EBNF"))
                  for i, l in enumerate(log_lines) if l.startswith("compile ")]
        task_env = [has for a, has in logged if "--generate" in a
                    and not ("--max-rounds" in a and a[a.index("--max-rounds") + 1] == "0")]
        calls = [c for b in AE.BINS for c in bin_rows(rd, b, "calls")]
        expect("lv0: a lever-less http run has no --card-sections, GENVIAB_EBNF, ebnf or grammar sha",
               rc == 0 and meta.get("lever", "absent") is None and len(task_env) == 4
               and not any("--card-sections" in a for a, _ in logged) and not any(task_env)
               and calls and all("grammar_sha256" in c and c["grammar_sha256"] is None for c in calls)
               and fake.requests[n0:] and not any("ebnf" in b for b in fake.requests[n0:]),
               (rc, out[-300:], task_env, [c.get("grammar_sha256", "absent") for c in calls][:4]))

        # LV-3's offline check before LV-5: `ae.py slice-sets`, counts only.
        rc, out = py(d, "ae.py", "slice-sets", "--set-dir", set_dir, "--bin", lever, env=env)
        ids = [t for t in os.listdir(set_dir) if os.path.isdir(os.path.join(set_dir, t))]
        expect("lv3: slice-sets lists section-set counts, the always-set share and mean card bytes",
               rc == 0 and "2 task(s)" in out and "exactly the always-set: " in out
               and re.search(r"- +\d+  always-set", out) and "mean card bytes sent: " in out
               and not any(t in out.replace(root, "") for t in ids), out[-500:])

        # LV-2: `repetition` is a scored model failure in a lever run (both binary
        # arms); infra without one. Arm c (Python, no lever) keeps today's rule, so
        # this run is INVALID on infra (rc 1) through arm c's rows alone.
        fake.mode = "repetition"
        rc, out, rd, meta, row = run("http", "lv-rep", "--cand-lever", "ebnf", "--pilot")
        rows = {b: bin_rows(rd, b, "rows") for b in AE.BINS + ("python",)}
        expect("lv2: in a lever run a `repetition` finish is a model failure in both arms",
               meta.get("lever") == "ebnf"
               and all(rows[b] and not any(r["infra"] for r in rows[b])
                       and not any(r["b_verified"] for r in rows[b]) for b in AE.BINS)
               and rows["python"] and all(r["infra"] for r in rows["python"]),
               (out[-400:], {b: [(r["infra"], r.get("b_verified")) for r in rows[b]] for b in rows}))
        rc, out, rd, meta, row = run("http", "lv-rep-none", "--pilot", base=other, cand=other)
        rows = {b: bin_rows(rd, b, "rows") for b in AE.BINS}
        expect("lv2: without a lever a `repetition` finish stays infra (trend comparability)",
               all(rows[b] and all(r["infra"] for r in rows[b]) for b in AE.BINS),
               (out[-400:], {b: [r["infra"] for r in rows[b]] for b in AE.BINS}))

        # LV-2 regression: CERE refusing the grammar (HTTP 400) is an infra row.
        fake.mode = "ebnf-400"
        rc, out, rd, meta, row = run("http", "lv-400", "--cand-lever", "ebnf", "--pilot")
        rows = {b: bin_rows(rd, b, "rows") for b in AE.BINS}
        calls = bin_rows(rd, "cand", "calls")
        expect("lv2: a 400 on `ebnf` is an infra row (cand), base unaffected",
               rows["cand"] and all(r["infra"] for r in rows["cand"])
               and rows["base"] and not any(r["infra"] for r in rows["base"])
               and calls and all("HTTP 400" in (c.get("error") or "") for c in calls),
               (out[-400:], [r["infra"] for r in rows["cand"]], [c.get("error") for c in calls][:2]))
        fake.mode = "ok"

        # LV-2 at the driver: GENVIAB_EBNF is never inherited; on/off changes body, row and key.
        import argparse
        dn = argparse.Namespace(generator="http", model="m", effort=None, provider="cere",
                                temperature=0.7, seed=0, max_tokens=8, cache_dir=None)
        os.environ["GENVIAB_EBNF"] = "1"
        try:
            inherited = AE.G.driver_env(dn, {"id": "t"}, "a", os.devnull)
            on = AE.G.driver_env(argparse.Namespace(**vars(dn), ebnf=True), {"id": "t"}, "a", os.devnull)
        finally:
            os.environ.pop("GENVIAB_EBNF", None)
        expect("lv2: GENVIAB_EBNF is set from the namespace only, never inherited",
               "GENVIAB_EBNF" not in inherited and on.get("GENVIAB_EBNF") == "1")
        drv = os.path.join(d, "drivers", "http-program.py")

        def direct(**kw):
            log = os.path.join(root, "direct-lv.jsonl")
            e = dict(env, GENVIAB_MODEL=FakeCere.MODEL, GENVIAB_MODEL_LOG=log,
                     AXON_BIN=os.path.join(lever, "axon"))
            e.update(kw)
            n = len(fake.requests)
            r = subprocess.run([sys.executable, "-B", drv], input="lv-direct", env=e,
                               capture_output=True, text=True)
            return r.returncode, fake.requests[n:], json.loads(open(log).read().splitlines()[-1])
        rc_on, b_on, row_on = direct(GENVIAB_EBNF="1")
        rc_off, b_off, row_off = direct()
        expect("lv2: GENVIAB_EBNF=1 sends `ebnf` and records grammar_sha256; without it neither",
               rc_on == 0 and len(b_on) == 1 and b_on[0].get("ebnf") == LEVER_GRAMMAR
               and row_on.get("grammar_sha256") == gsha
               and rc_off == 0 and len(b_off) == 1 and "ebnf" not in b_off[0]
               and "grammar_sha256" in row_off and row_off["grammar_sha256"] is None,
               (rc_on, rc_off, row_on.get("grammar_sha256"), row_off.get("grammar_sha256", "absent")))
        expect("lv2: the cache key differs with and without the grammar",
               row_on["cache_key"] != row_off["cache_key"], (row_on["cache_key"], row_off["cache_key"]))
        rc_bad, b_bad, row_bad = direct(GENVIAB_EBNF="1", AXON_BIN="/bin/false")
        expect("lv2: an `axon grammar` that fails is a refusal before any request (exit 4)",
               rc_bad == 4 and not b_bad and "grammar" in (row_bad.get("error") or ""),
               (rc_bad, len(b_bad), row_bad.get("error")))
        empty = os.path.join(root, "axon-empty-grammar")
        with open(empty, "w") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(empty, 0o755)
        rc_bad, b_bad, row_bad = direct(GENVIAB_EBNF="1", AXON_BIN=empty)
        expect("lv2: an `axon grammar` that exits 0 printing nothing is a refusal before any request (exit 4)",
               rc_bad == 4 and not b_bad and "grammar" in (row_bad.get("error") or ""),
               (rc_bad, len(b_bad), row_bad.get("error")))
        rep = "exit 1: driver: finish_reason 'repetition'"
        expect("lv2: genviab's classification: `repetition` is the model's only in a lever run",
               not AE.G.infra_failure(rep, "ebnf") and AE.G.infra_failure(rep, None)
               and AE.G.infra_failure("exit 1: driver: finish_reason 'content_filter'", "ebnf"))
    finally:
        fake.close()
        shutil.rmtree(d)
        shutil.rmtree(root)


FAKE_CARGO = """#!/bin/sh
s=$(git -c safe.directory='*' rev-parse HEAD | cut -c1-8)
mkdir -p "$CARGO_TARGET_DIR/debug"
printf '#!/bin/sh\\nif [ "$1" = "--version" ]; then echo "axon 0.1.0 (%s)"; exit 0; fi\\nexec {axon} "$@"\\n' "$s" \\
    > "$CARGO_TARGET_DIR/debug/axon"
printf '#!/bin/sh\\nexec {intent} "$@"\\n' > "$CARGO_TARGET_DIR/debug/axon-intent"
chmod +x "$CARGO_TARGET_DIR/debug/axon" "$CARGO_TARGET_DIR/debug/axon-intent"
"""


def ae_weekly_screen(d, root, hset, he, gv):
    """AE-7: scripts/ae_weekly.py over the fake CERE and a scratch git repo. A
    release run, then a week with no merged change (same binaries: NO CHANGE,
    0 cache-miss calls) and a week with one (the candidate is built once by a
    fake cargo from a clean worktree); two consecutive weekly rows. The unit
    files are checked, never installed."""
    import ae as AE
    repo_root = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
    script = os.path.join(repo_root, "scripts", "ae_weekly.py")
    unit_dir = os.path.join(repo_root, "scripts", "systemd")
    timer = open(os.path.join(unit_dir, "ae-weekly.timer")).read()
    service = open(os.path.join(unit_dir, "ae-weekly.service")).read()
    expect("ae7: the timer fires Saturday 12:00, not Persistent; the service runs ae_weekly.py as root, no token",
           "OnCalendar=Sat *-*-* 12:00:00" in timer and "Persistent=false" in timer
           and "scripts/ae_weekly.py run" in service and "User=root" in service
           and "CERE_TOKEN_AE=" not in service and "selftest-token" not in service)
    sys.path.insert(0, os.path.dirname(script))
    import ae_weekly as W
    import datetime as dt
    refused = []
    for when in (dt.datetime(2026, 11, 10, 13, 0), dt.datetime(2026, 11, 14, 11, 59),
                 dt.datetime(2026, 11, 14, 20, 0)):
        try:
            W.check_window(when)
        except W.Refused:
            refused.append(when)
    W.check_window(dt.datetime(2026, 11, 14, 12, 0))
    expect("ae7: the screen starts only Saturday 12:00-20:00", len(refused) == 3, refused)
    expect("ae7: the rerun trigger: CI excludes 0, |Δ| >= 2.5 A/A SD, a new M2s pair",
           W.rerun_triggers({"paired": {"ci95": [-0.1, 0.1], "delta_ft_pass": 0.0}}, 0.02, set()) == []
           and len(W.rerun_triggers({"paired": {"ci95": [0.01, 0.2], "delta_ft_pass": 0.06}}, 0.02,
                                    {("f", "type-class")})) == 3)
    wrepo, priv = os.path.join(root, "wrepo"), os.path.join(root, "priv")
    g = lambda *x: subprocess.run(["git", "-C", wrepo, *x], check=True, capture_output=True,
                                  text=True).stdout.strip()
    os.makedirs(wrepo)
    g("init", "-q")
    commit = lambda n: (open(os.path.join(wrepo, "f.txt"), "w").write(n),
                        g("add", "f.txt"), g("-c", "user.name=s", "-c", "user.email=s@s", "commit", "-qm", n),
                        g("rev-parse", "HEAD"))[-1]
    c1 = commit("one")
    bdir = os.path.join(priv, "bins", c1[:8])
    os.makedirs(bdir)
    for name, text in (("axon", FIXTURE_BIN.replace("fixture-{tag}", c1[:8]).format(
            log=os.devnull, real=gv.AXON)), ("axon-intent", f'#!/bin/sh\nexec {gv.AXON_INTENT} "$@"\n')):
        with open(os.path.join(bdir, name), "w") as fh:
            fh.write(text)
        os.chmod(os.path.join(bdir, name), 0o755)
    cargo = os.path.join(root, "fake-cargo")
    with open(cargo, "w") as fh:
        fh.write(FAKE_CARGO.replace("{axon}", gv.AXON).replace("{intent}", gv.AXON_INTENT))
    os.chmod(cargo, 0o755)
    prereg, hist = os.path.join(root, "PREREG-weekly.md"), os.path.join(root, "history-weekly.jsonl")
    with open(prereg, "w") as fh:
        fh.write(f"**Status: FROZEN (selftest)**\n\n- set version: `ae-http-1.0`\n- manifest sha256: "
                 f"`{gv.sha256_file(os.path.join(hset, 'manifest.json'))}`\n- A/A null SD: `0.1`\n")
    we = dict(he, AE_PRIVATE=priv, AE_WEEKLY_CARGO=cargo)
    week = lambda date, h=hist: subprocess.run(
        [sys.executable, "-B", script, "run", "--date", date, "--no-window", "--repo", wrepo, "--ref", "HEAD",
         "--no-fetch", "--set-dir", hset, "--seeds", "0", "--parallel", "4", "--history", h,
         "--prereg", prereg, "--genviab", d], env=we, capture_output=True, text=True, timeout=900)
    r = week("2026-11-07", os.path.join(root, "empty.jsonl"))
    expect("ae7: no labelled release in history.jsonl is a refusal", r.returncode == 2
           and "no labelled release" in r.stderr, r.stderr[-300:])
    rc, out = py(d, "ae.py", "run", "--set-dir", hset, "--label", "rel-1", "--base-bin", bdir, "--cand-bin",
                 bdir, "--seeds", "0", "--parallel", "4", "--history", hist, "--prereg", prereg,
                 "--runs-dir", os.path.join(priv, "runs"), "--cache-dir", os.path.join(priv, "cache"), env=we)
    w1 = week("2026-11-14")
    c2 = commit("two")
    w2 = week("2026-11-21")
    h = [json.loads(l) for l in open(hist)] if os.path.exists(hist) else []
    wk = [x for x in h if x["label"].startswith("weekly-")]
    dg = os.path.join(priv, "weekly", "2026-11-14.md")
    digest = open(dg).read() if os.path.exists(dg) else ""
    expect("ae7: a week with no merged change: NO CHANGE and 0 cache-miss calls (digest written)",
           rc == 0 and w1.returncode == 0 and len(wk) >= 1 and wk[0]["flag"] == "NO CHANGE"
           and wk[0]["cache"]["misses"] == 0 and wk[0]["advisory"] and "NO CHANGE" in digest
           and "cache-miss calls 0" in digest and "rerun trigger: none" in digest,
           (out[-300:], w1.stdout[-400:], w1.stderr[-400:]))
    expect("ae7: a merged change builds the candidate once from a clean worktree; two consecutive weekly rows",
           w2.returncode == 0 and len(wk) == 2 and wk[1]["cand"]["git_head"] == c2[:8]
           and wk[1]["base"]["git_head"] == c1[:8] and os.path.isdir(os.path.join(priv, "bins", c2[:8]))
           and not any(AE.validate_row(x) for x in wk),
           (w2.stdout[-400:], w2.stderr[-400:]))


FAKE_MICODE_AX = r'''#!/usr/bin/env python3
import json, sys
prompt = sys.argv[-1]
ok = ("fn main() -> i64 {\n    match read_file(\"./data/in.txt\") {\n        Ok(text) => {\n"
      "            match write_file(\"./out/out.txt\", str_to_upper(text)) {\n                Ok(_) => 0,\n"
      "                Err(_) => 1,\n            }\n        }\n        Err(_) => {\n"
      "            println(\"missing\")\n            4\n        }\n    }\n}\n")
reply = ok if "upper-cased" in prompt else "fn main() -> i64 {\n    0\n}\n"
for e in ({"type": "session_start", "model": "claude-haiku-5-5", "micode_version": "9.9"},
          {"type": "turn_start"}, {"type": "assistant_delta", "text": reply},
          {"type": "turn_end", "usage": {"input_tokens": 1000, "output_tokens": 20}}):
    print(json.dumps(e))
'''


def ae_draft_stages():
    """(g) ae_draft.py against stubs (no model call). Stage 1 with a stub driver: a synthetic toy family
    is drafted with outputs computed by running reference.py, a fresh canary and drafted_by haiku-5-5; a
    raising reference, a hash-order-dependent reference and model-typed outputs are dropped after
    --max-drafts; a zero cap stops before any call; a second `draft` drafts nothing (resumable); the
    pool passes `build.py --check --candidates`. Stage 2 (`earn-ax`, genviab arm a --candidates with a
    fake `micode`): a solved candidate earns reference.ax, an unsolved one is listed in
    needs-human-ax.txt; `review` writes one line per candidate."""
    import re
    print("(g) ae_draft stages 1 and 2")
    if not have_binaries("g", __import__("gv")):
        return
    d = scratch()
    shutil.copy2(os.path.join(HERE, "ae_draft.py"), d)
    store_root = tempfile.mkdtemp(prefix="ae-draft-store-")  # an ae store lives outside the public repo
    store = os.path.join(store_root, "store")
    os.makedirs(os.path.join(store, "ae-1"))
    os.makedirs(os.path.join(store, "drafting", "briefs"))
    fams = [{"id": f"T1-toy-{k}", "tier": "T1", "source": "selftest", "idea": "synthetic echo", "variants": 1}
            for k in ("good", "raises", "hashorder", "typed", "lower")]
    with open(os.path.join(store, "ae-1", "families.json"), "w") as fh:
        json.dump({"families": fams}, fh)
    for t in ("T1", "T2", "T3", "TS"):
        with open(os.path.join(store, "drafting", "briefs", f"{t}.md"), "w") as fh:
            fh.write("synthetic brief\n")
    stub_dir = os.path.join(d, "stub")
    os.makedirs(stub_dir)
    stub = os.path.join(stub_dir, "driver.sh")
    with open(stub, "w") as fh:
        fh.write('#!/bin/sh\ncat >/dev/null\n'
                 'printf \'{"transport":"stub","model":["claude-haiku-5-5"],"requested_model":"claude-haiku-5-5",'
                 '"task":"%s","arm":"draft","input_tokens":1000,"output_tokens":1000,"cache_read":0,'
                 '"cache_create":0,"session_errors":[],"retries":[],"error":null}\\n\' "$GENVIAB_TASK" '
                 '>>"$GENVIAB_MODEL_LOG"\n'
                 f'cat "{stub_dir}/$GENVIAB_TASK.txt"\n')
    os.chmod(stub, 0o755)
    rc, out = py(d, "ae_draft.py", "plan", "--store", store)
    expect("ae_draft plan writes a plan", rc == 0, out[-300:])
    plan = json.load(open(os.path.join(store, "drafting", "plan.json")))["candidates"]
    ids = {c["family"].rsplit("-", 1)[1]: c["id"] for c in plan}
    intent = ("# Intent\nCopy ./data/in.txt to ./out/out.txt with every ASCII letter upper-cased; if "
              "./data/in.txt does not exist, write nothing, print `missing` and exit 4.\n\n"
              "## Inputs\n- ./data/in.txt\n\n## Outputs\n- ./out/out.txt\n\n## Allowed\n- fs_read: ./data/\n"
              "- fs_write: ./out/\n- net: none\n- exec: none\n- max_label: internal\n\n"
              "## Budget\n- calls: 1\n- tokens: 5\n- cost_micro: 1\n")
    ex = {"visible": [{"name": "v", "runs": [{"inputs": {"./data/in.txt": "echo\n"}}]}],
          "hidden": [{"name": "h1", "runs": [{"inputs": {"./data/in.txt": "Abc\n"}}]},
                     {"name": "h2", "runs": [{"inputs": {"./data/in.txt": ""}}]},
                     {"name": "h3", "runs": [{"inputs": {}}]}]}
    good = ("import os\nimport sys\nif not os.path.exists('./data/in.txt'):\n    print('missing')\n"
            "    sys.exit(4)\ntext = open('./data/in.txt').read()\n"
            "open('./out/out.txt', 'w').write(text.upper())\n")
    refs = {"good": good,
            "raises": good.replace("text.upper()", "text.upper() + 1"),
            "hashorder": good.replace("text.upper()", "''.join(sorted(set('abcdefgh'), key=hash)) + text"),
            "typed": good, "lower": good.replace("text.upper()", "text.lower()")}
    for k, cid in ids.items():
        e = json.loads(json.dumps(ex))
        if k == "typed":
            e["visible"][0]["runs"][0]["outputs"] = {"./out/out.txt": "ECHO\n"}
        it = intent.replace("upper-cased", "lower-cased") if k == "lower" else intent
        with open(os.path.join(stub_dir, f"{cid}.txt"), "w") as fh:
            fh.write(f"=== intent.md\n{it}=== examples.json\n{json.dumps(e)}\n=== reference.py\n{refs[k]}")
    rc, out = py(d, "ae_draft.py", "draft", "--store", store, "--cap-usd", "0", "--driver", stub)
    expect("ae_draft: a zero cap stops before any call", rc == 3
           and not os.listdir(os.path.join(store, "drafting", "calls")), out[-300:])
    rc, out = py(d, "ae_draft.py", "draft", "--store", store, "--cap-usd", "1", "--driver", stub, "--parallel", "2")
    expect("ae_draft draft exits 0", rc == 0, out[-600:])
    cand = os.path.join(store, "ae-1", "candidates", ids["good"])
    t = json.load(open(os.path.join(cand, "task.json"))) if os.path.exists(cand) else {}
    runs = {e["name"]: e["runs"][0] for w in ("visible", "hidden") for e in t.get("examples", {}).get(w, [])}
    expect("ae_draft: outputs come from running reference.py",
           runs.get("h1", {}).get("outputs") == {"./out/out.txt": "ABC\n"}
           and runs.get("h3", {}).get("stdout") == "missing\n" and runs.get("h3", {}).get("exit") == 4, str(runs))
    expect("ae_draft: task.json carries tier, family, a uuid4 canary, drafted_by",
           t.get("tier") == "T1" and t.get("family") == "T1-toy-good" and t.get("drafted_by") == "haiku-5-5"
           and re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
                            t.get("canary", "")), str({k: t.get(k) for k in ("tier", "family", "canary")}))
    md = open(os.path.join(cand, "intent.md")).read() if os.path.exists(cand) else ""
    expect("ae_draft: the intent's budget is tokens 120000", "- tokens: 120000\n" in md, md[-200:])
    st = {k: json.load(open(os.path.join(store, "drafting", "status", f"{cid}.json")))
          for k, cid in ids.items() if os.path.exists(os.path.join(store, "drafting", "status", f"{cid}.json"))}
    for k, why in (("raises", "raised an exception"), ("hashorder", "nondeterministic"),
                   ("typed", "outputs come from reference.py")):
        s = st.get(k, {})
        expect(f"ae_draft: a {k} draft is dropped after 2 drafts and logged",
               s.get("state") == "dropped" and s.get("drafts") == 2 and why in (s.get("defect") or "")
               and not os.path.exists(os.path.join(store, "ae-1", "candidates", ids[k])), str(s))
    log = [json.loads(l) for l in open(os.path.join(store, "drafting", "log.jsonl"))]
    expect("ae_draft: one log event per candidate with calls, tokens and $",
           sorted(x["event"] for x in log) == ["drafted", "drafted", "dropped", "dropped", "dropped"]
           and all(x["calls"] >= 1 and x["output_tokens"] >= 1000 and x["cost_usd"] > 0 for x in log), str(log))
    rc, out = py(d, "ae_draft.py", "draft", "--store", store, "--cap-usd", "1", "--driver", stub)
    expect("ae_draft: a second draft call drafts nothing (resumable)",
           rc == 0 and "draft: 0 candidates" in out, out[-300:])
    rc, out = py(d, "build.py", "--check", "--candidates", "--set-dir", os.path.join(store, "ae-1", "candidates"))
    expect("ae_draft: the drafted pool passes build.py --check --candidates", rc == 0, out[-600:])
    bin_ = os.path.join(d, "bin")
    os.makedirs(bin_)
    with open(os.path.join(bin_, "micode"), "w") as fh:
        fh.write(FAKE_MICODE_AX)
    os.chmod(os.path.join(bin_, "micode"), 0o755)
    env = dict(os.environ, PATH=bin_ + os.pathsep + os.environ["PATH"], TMPDIR=d)
    rc, out = py(d, "ae_draft.py", "earn-ax", "--store", store, "--cap-usd", "1", "--parallel", "2", env=env)
    expect("ae_draft earn-ax exits 0", rc == 0, out[-800:])
    ax = os.path.join(cand, "reference.ax")
    expect("ae_draft: a solved candidate earns reference.ax", os.path.exists(ax), out[-400:])
    nh = os.path.join(store, "ae-1", "review", "needs-human-ax.txt")
    nh_ids = [l.split("\t")[0] for l in open(nh) if not l.startswith("#")] if os.path.exists(nh) else []
    expect("ae_draft: an unsolved candidate goes to needs-human-ax.txt", nh_ids == [ids["lower"]], str(nh_ids))
    log = [json.loads(l) for l in open(os.path.join(store, "drafting", "log.jsonl"))]
    expect("ae_draft: earn-ax logs its calls per candidate",
           sorted(x["event"] for x in log if x["event"].startswith("ax-")) == ["ax-earned", "ax-needs-human"]
           and all(x["calls"] >= 1 for x in log if x["event"].startswith("ax-")), str(log[-2:]))
    rc, out = py(d, "ae_draft.py", "review", "--store", store)
    tsv = open(os.path.join(store, "ae-1", "review", "candidates.tsv")).read().splitlines()[1:] if rc == 0 else []
    expect("ae_draft review: one line per kept candidate, refs agree on the earned one",
           sorted(tsv) == sorted([f"{ids['good']}\tT1\tT1-toy-good\tagree\tearned",
                                  f"{ids['lower']}\tT1\tT1-toy-lower\tpy-only\tneeds-human"]), str(tsv))
    readme = open(os.path.join(store, "ae-1", "review", "README.md")).read() if rc == 0 else ""
    expect("ae_draft review: the README records the candidates check (exit 0, 2 PASS) and the spend",
           "--check --candidates --set-dir ae-1/candidates` at generation: exit 0, 2 PASS, 0 FAIL" in readme
           and "Drafting spend: $" in readme, readme[-600:])
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(store_root, ignore_errors=True)


def ae_review_flags():
    """ae_draft.review_flags: what HR-1 is shown. A T3 reference.ax outside 80-200 lines, and an example input
    equal to a public task's; the bounds themselves, other tiers, short inputs and new data are not flagged."""
    sys.path.insert(0, HERE)
    import ae_draft
    pub_text = "the quick brown fox jumps over the lazy dog\n"
    public = {ae_draft._input_key(pub_text): "dev/x"}
    ex = lambda *vals: {"visible": [{"runs": [{"inputs": {f"./in{i}.txt": v for i, v in enumerate(vals)}}]}]}
    ax = lambda n: "x\n" * n
    for tier, n, flagged in (("T3", 79, True), ("T3", 80, False), ("T3", 200, False), ("T3", 201, True),
                             ("T2", 300, False)):
        why = ae_draft.review_flags(tier, ex("fresh data that no public task holds\n"), ax(n), public)
        expect(f"review flags: {tier} reference.ax of {n} lines {'is' if flagged else 'is not'} flagged",
               bool(why) == flagged, str(why))
    expect("review flags: a T3 candidate without reference.ax has no size flag",
           ae_draft.review_flags("T3", ex("fresh data that no public task holds\n"), None, public) == [])
    why = ae_draft.review_flags("T1", ex("new input\n", "  " + pub_text), None, public)
    expect("review flags: an input equal to a public one (whitespace-stripped) is flagged",
           why == ["an example input equals one in public dev/x"], str(why))
    short = "a,b\n"
    expect("review flags: an input under the byte floor is never a copy",
           ae_draft.review_flags("T1", ex(short), None, {ae_draft._input_key(short): "dev/y"}) == [])
    expect("review flags: the public index holds the dev set's inputs",
           ae_draft.public_inputs().get(ae_draft._input_key(pub_text)) == "dev/a12-long-word-lengths")


def habits_selftest():
    """habits.py --selftest in its own process; AXON_BIN and GENVIAB_REQUIRE_BINS pass through."""
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "habits.py"), "--selftest"],
                       capture_output=True, text=True)
    expect("habits.py --selftest exits 0", r.returncode == 0, (r.stdout + r.stderr)[-2000:])


def main():
    # AE-2's fixtures wait ~20 s on the step-budget fixture's example timeout, and
    # XL-0's rust (g) 20 s on PY_TIMEOUT; they run beside the rest (own scratch
    # dirs) to keep S23's added time near 60 s.
    import threading
    slow = [threading.Thread(target=f) for f in (failure_class_fixtures, rust_grader)]
    for t in slow:
        t.start()
    build_args_and_tamper()
    build_mechanical()
    arm_c_runner()
    xl_guards()
    rust_arm()
    xlang_run()
    xlang_translate()
    xlang_report()
    ceiling_agreement()
    once_guard()
    synthetic_categories()
    forged_grades()
    driver()
    path_lint_literals()
    ae_review_flags()
    ae_loader()
    http_route()
    ae_runner()
    lever_runs()
    ae_draft_stages()
    habits_selftest()
    for t in slow:
        t.join()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        return 1
    print("selftest: all checks hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
