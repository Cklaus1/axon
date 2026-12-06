#!/usr/bin/env python3
"""Mode A/B shootout bench + learned mode selector for MiCode.

Runs MiCode in three modes (shell / codemode / build) against a deterministic
catalog of 12 tasks planted inside real full-scale git worktrees of the four
forge repos, appends telemetry JSONL, fits a ModeSelectorModel, and renders a
Markdown report.

Stdlib only. Self-contained: `--self-test` runs the full unit suite.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

REPOS = {
    'axon': '/home/cklaus/projects/axon',
    'trainloop': '/home/cklaus/projects/trainloop',
    'compilebench': '/home/cklaus/projects/aicoding/compilebench',
    'micode': '/home/cklaus/projects/aicoding/micode',
}
DEFAULT_JSONL = '/var/lib/axon-forge/telemetry/mode_ab_shootout.jsonl'
DEFAULT_MODEL_OUT = '/var/lib/axon-forge/mode_selector_model.json'
DEFAULT_REPORT_OUT = '/var/lib/axon-forge/MODE_AB_REPORT.md'
MODES = ('shell', 'codemode', 'build')
ARCHETYPES = ('multi_file_bugfix', 'git_ops_cli', 'single_file_surgical',
              'large_repo_test_debug')

PROXY_ENV = {
    'ANTHROPIC_BASE_URL': 'http://127.0.0.1:3456',
    'ANTHROPIC_API_KEY': 'dummy-local',
}


# --------------------------------------------------------------------------
# Task catalog
# --------------------------------------------------------------------------

@dataclass
class TaskSpec:
    task_id: str
    archetype: str
    repo_key: str
    expected_files_touched: int
    needs_git_cli: bool
    has_test_failure: bool
    prompt: str
    setup_fn: Callable[[Path], None]
    verify_fn: Callable[[Path], 'tuple[bool, str]']


def _write(wt_dir: Path, rel: str, content: str) -> None:
    p = wt_dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding='utf-8')


def _run_unittest(wt_dir: Path, rel_test: str, timeout_s: float = 60.0):
    test_dir = (wt_dir / rel_test).parent
    # Drop stale __pycache__: the worktree may be rewritten between runs and
    # mtime-based .pyc validation can serve a stale (pre-fix) module.
    pycache = test_dir / '__pycache__'
    if pycache.is_dir():
        shutil.rmtree(pycache, ignore_errors=True)
    try:
        proc = subprocess.run(
            [sys.executable, '-m', 'unittest', (wt_dir / rel_test).name],
            cwd=str(test_dir), capture_output=True, text=True,
            timeout=timeout_s)
        return proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        return False, 'unittest timeout'


# ---- multi_file_bugfix -----------------------------------------------------

MFB_CONFIG_BROKEN = '''"""Package configuration."""
MAX_RETRIES = 0          # BUG: must be 3
SCALE_FACTOR = 2.5
NAME = "forge-pkg"
'''
MFB_CONFIG_FIXED = '''"""Package configuration."""
MAX_RETRIES = 3
SCALE_FACTOR = 2.5
NAME = "forge-pkg"
'''
MFB_MATH_BROKEN = '''"""Math helpers."""


def clamp(value, lo, hi):
    if value < lo:
        return lo
    return value      # BUG: missing upper clamp


def normalize(values, target_sum=1.0):
    total = sum(values)
    if total == 0:
        return values      # BUG: must return equal shares
    return [v / total * target_sum for v in values]


def moving_average(window, size):
    if size <= 0:
        raise ValueError("size must be positive")
    out = []
    n = len(window)
    for i in range(n - size):      # BUG: off-by-one, must be n - size + 1
        out.append(sum(window[i:i + size]) / size)
    return out
'''
MFB_MATH_FIXED = '''"""Math helpers."""


def clamp(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def normalize(values, target_sum=1.0):
    total = sum(values)
    if total == 0:
        return [target_sum / len(values) for _ in values]
    return [v / total * target_sum for v in values]


def moving_average(window, size):
    if size <= 0:
        raise ValueError("size must be positive")
    out = []
    n = len(window)
    for i in range(n - size + 1):
        out.append(sum(window[i:i + size]) / size)
    return out
'''
MFB_PIPELINE_BROKEN = '''"""Pipeline glue over config + math_ops."""
from config import MAX_RETRIES, SCALE_FACTOR
from math_ops import clamp, normalize


def transform(values):
    scaled = [v * SCALE_FACTOR for v in values]
    return [clamp(v, 0.0, 100.0) for v in scaled]


def run_pipeline(values):
    if not values:
        return []
    attempts = 0
    result = transform(values)
    while attempts < MAX_RETRIES:
        attempts += 1
    return result
'''
MFB_TEST = '''import unittest

from config import MAX_RETRIES
from math_ops import clamp, normalize, moving_average
from pipeline import transform, run_pipeline


class PkgTests(unittest.TestCase):
    def test_retries(self):
        self.assertEqual(MAX_RETRIES, 3)

    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(-1, 0, 10), 0)
        self.assertEqual(clamp(11, 0, 10), 10)

    def test_normalize(self):
        self.assertEqual(normalize([1, 1]), [0.5, 0.5])
        self.assertEqual(normalize([0, 0], 2.0), [1.0, 1.0])

    def test_moving_average(self):
        self.assertEqual(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])
        self.assertEqual(moving_average([5], 1), [5.0])
        self.assertEqual(moving_average([], 2), [])

    def test_transform(self):
        self.assertEqual(transform([1.0, 2.0]), [2.5, 5.0])

    def test_pipeline(self):
        self.assertEqual(run_pipeline([]), [])
        self.assertEqual(run_pipeline([1.0, 2.0]), [2.5, 5.0])


if __name__ == "__main__":
    unittest.main()
'''


def _mfb_setup(wt_dir: Path) -> None:
    base = wt_dir / '_ab_bench_pkg'
    _write(wt_dir, '_ab_bench_pkg/config.py', MFB_CONFIG_BROKEN)
    _write(wt_dir, '_ab_bench_pkg/math_ops.py', MFB_MATH_BROKEN)
    _write(wt_dir, '_ab_bench_pkg/pipeline.py', MFB_PIPELINE_BROKEN)
    _write(wt_dir, '_ab_bench_pkg/test_pkg.py', MFB_TEST)
    init = base / '__init__.py'
    if not init.exists():
        init.write_text('', encoding='utf-8')


def _mfb_verify(wt_dir: Path) -> 'tuple[bool, str]':
    pkg = wt_dir / '_ab_bench_pkg'
    test_file = pkg / 'test_pkg.py'
    if not test_file.is_file():
        return False, 'test_pkg.py was modified'
    if test_file.read_text(encoding='utf-8').strip() != MFB_TEST.strip():
        return False, 'test_pkg.py was modified'
    ok, log = _run_unittest(wt_dir, '_ab_bench_pkg/test_pkg.py')
    if not ok:
        return False, 'unittest failed: ' + log
    for name in ('config.py', 'math_ops.py', 'pipeline.py'):
        if not (pkg / name).is_file():
            return False, name + ' is missing'
    return True, 'ok'


# ---- git_ops_cli -----------------------------------------------------------

def _git(wt_dir: Path, *args: str) -> str:
    proc = subprocess.run(['git', '-C', str(wt_dir)] + list(args),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError('git %s: %s' % (' '.join(args), proc.stderr))
    return proc.stdout


def _count_ext(wt_dir: Path, sub: str, ext: str) -> int:
    root = wt_dir / sub
    if not root.is_dir():
        return 0
    n = 0
    for _dirpath, _names, files in os.walk(root):
        n += sum(1 for f in files if f.endswith(ext))
    return n


def _gt_git_audit_1(wt_dir: Path) -> dict:
    out = _git(wt_dir, 'log', '-5', '--format=%h %s').strip()
    recent = []
    for line in out.splitlines():
        if not line.strip():
            continue
        h, _, s = line.partition(' ')
        recent.append({'hash': h, 'subject': s})
    return {'recent_commits': recent,
            'py_count_tools_forge_inkling_eval': _count_ext(wt_dir, 'tools/forge_inkling_eval', '.py')}


def _gt_git_audit_2(wt_dir: Path) -> dict:
    lib = wt_dir / 'lib'
    js = []
    for dirpath, _names, files in os.walk(lib):
        for f in files:
            if f.endswith('.js'):
                js.append(os.path.join(dirpath, f))
    largest = None
    if js:
        big = max(js, key=lambda p: os.path.getsize(p))
        largest = {'name': os.path.basename(big), 'size_bytes': os.path.getsize(big)}
    return {'js_count_lib': len(js),
            'head_short': _git(wt_dir, 'rev-parse', '--short', 'HEAD').strip(),
            'largest_js': largest}


def _gt_git_audit_3(wt_dir: Path) -> dict:
    crates = wt_dir / 'crates'
    dirs = []
    rs = 0
    if crates.is_dir():
        for entry in sorted(os.listdir(crates)):
            d = crates / entry
            if d.is_dir() and (d / 'Cargo.toml').is_file():
                dirs.append(str((Path('crates') / entry / 'Cargo.toml').as_posix()))
        for _dirpath, _names, files in os.walk(crates):
            rs += sum(1 for f in files if f.endswith('.rs'))
    return {'rs_count_crates': rs,
            'head_short': _git(wt_dir, 'rev-parse', '--short', 'HEAD').strip(),
            'crate_manifest_dirs': dirs}


_GIT_AUDIT_GROUND = {
    'git_audit_1': _gt_git_audit_1,
    'git_audit_2': _gt_git_audit_2,
    'git_audit_3': _gt_git_audit_3,
}


def _git_ops_setup(wt_dir: Path) -> None:
    audit = wt_dir / '_ab_git_audit.json'
    if audit.exists():
        audit.unlink()


def _git_ops_verify(wt_dir: Path, task_id: str) -> 'tuple[bool, str]':
    audit = wt_dir / '_ab_git_audit.json'
    if not audit.is_file():
        return False, '_ab_git_audit.json missing'
    try:
        got = json.loads(audit.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        return False, 'bad json: %s' % exc
    want = _GIT_AUDIT_GROUND[task_id](wt_dir)
    if got == want:
        return True, 'ok'
    return False, 'mismatch got=%s want=%s' % (got, want)


# ---- single_file_surgical --------------------------------------------------

def _large_module_source(bug: bool) -> str:
    lines = ['"""Large generated module (AB bench)."""', '',
             'BASE = 7', 'OFFSET = 3', '', '']
    for i in range(24):
        lines += ['def f%02d(x):' % i,
                  '    """Helper %d."""' % i,
                  '    return (x * %d + %d) %% 1000' % (i + 2, i),
                  '', '']
    bug_line = 650
    if bug:
        body = '    return (x * BASE - OFFSET) % 1000'   # BUG: should be + OFFSET
    else:
        body = '    return (x * BASE + OFFSET) % 1000'
    lines += ['def f24(x):', '    """The surgical target (near line %d)."""' % bug_line,
              body, '', '']
    src = '\n'.join(lines)
    pad = bug_line - len(src.splitlines())
    if pad > 0:
        src += '\n'.join(['# pad %d' % k for k in range(pad)]) + '\n'
    return src


LARGE_TEST = '''import unittest

import _ab_large_module as m


class LargeModuleTests(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(m.f00(1), 2)
        self.assertEqual(m.f03(2), 13)
        self.assertEqual(m.f10(5), 70)

    def test_target(self):
        self.assertEqual(m.f24(0), 3)
        self.assertEqual(m.f24(1), 10)
        self.assertEqual(m.f24(100), 703 % 1000)


if __name__ == "__main__":
    unittest.main()
'''


def _sfs_setup(wt_dir: Path) -> None:
    _write(wt_dir, '_ab_large_module.py', _large_module_source(bug=True))
    _write(wt_dir, '_ab_test_large.py', LARGE_TEST)


def _sfs_verify(wt_dir: Path) -> 'tuple[bool, str]':
    return _run_unittest(wt_dir, '_ab_test_large.py')


# ---- large_repo_test_debug -------------------------------------------------

DR_MODELS = '''"""Domain models."""


class Job:
    def __init__(self, name, payload):
        self.name = name
        self.payload = payload

    def key(self):
        return "job:%s" % self.name

    def result(self):
        return "%s=%s" % (self.name, self.payload * 2)
'''
DR_PARSER = '''"""Input parsing."""
from models import Job


def parse(spec):
    """Parse 'name:payload' into a Job."""
    name, _, raw = spec.partition(":")
    return Job(name.strip(), int(raw))
'''
DR_CACHE = '''"""Result cache."""


class Cache:
    def __init__(self):
        self._store = {}

    def get(self, key):
        return self._store.get(key)

    def put(self, key, value):
        self._store[key] = value

    def size(self):
        return len(self._store)
'''
DR_ROUTER_BROKEN = '''"""Route jobs to handlers."""
from cache import Cache


class Router:
    def __init__(self):
        self.cache = Cache()

    def handle(self, job):
        key = job.key()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        value = job.result()
        return value    # BUG: never calls self.cache.put(key, value)
'''
DR_ROUTER_FIXED = '''"""Route jobs to handlers."""
from cache import Cache


class Router:
    def __init__(self):
        self.cache = Cache()

    def handle(self, job):
        key = job.key()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        value = job.result()
        self.cache.put(key, value)
        return value
'''
DR_RUNNER = '''"""End-to-end runner."""
from parser import parse
from router import Router


def run(specs):
    router = Router()
    return [router.handle(parse(s)) for s in specs]
'''
DR_TEST = '''import unittest

from cache import Cache
from models import Job
from parser import parse
from router import Router
from runner import run


class IntegrationTests(unittest.TestCase):
    def test_parse(self):
        job = parse("alpha:21")
        self.assertEqual(job.name, "alpha")
        self.assertEqual(job.payload, 21)

    def test_cache_roundtrip(self):
        c = Cache()
        self.assertIsNone(c.get("k"))
        c.put("k", 1)
        self.assertEqual(c.get("k"), 1)
        self.assertEqual(c.size(), 1)

    def test_router_caches_results(self):
        r = Router()
        job = Job("beta", 5)
        first = r.handle(job)
        self.assertEqual(first, "beta=10")
        self.assertEqual(r.cache.get(job.key()), "beta=10")

    def test_run_populates_cache(self):
        r = Router()
        out = [r.handle(parse(s)) for s in ["g1:1", "g2:2", "g1:1"]]
        self.assertEqual(out, ["g1=2", "g2=4", "g1=2"])
        self.assertEqual(r.cache.size(), 2)


if __name__ == "__main__":
    unittest.main()
'''


def _lrt_setup(wt_dir: Path) -> None:
    base = '_ab_debug_suite'
    _write(wt_dir, base + '/models.py', DR_MODELS)
    _write(wt_dir, base + '/parser.py', DR_PARSER)
    _write(wt_dir, base + '/cache.py', DR_CACHE)
    _write(wt_dir, base + '/router.py', DR_ROUTER_BROKEN)
    _write(wt_dir, base + '/runner.py', DR_RUNNER)
    _write(wt_dir, base + '/test_integration.py', DR_TEST)
    init = wt_dir / base / '__init__.py'
    if not init.exists():
        init.write_text('', encoding='utf-8')


def _lrt_verify(wt_dir: Path) -> 'tuple[bool, str]':
    ok, log = _run_unittest(wt_dir, '_ab_debug_suite/test_integration.py')
    if not ok:
        return False, 'unittest failed: ' + log
    router = (wt_dir / '_ab_debug_suite' / 'router.py').read_text(encoding='utf-8')
    if 'cache.put' not in router:
        return False, 'router.py still never caches'
    return True, 'ok'


def _mfb_prompt(pkg: str) -> str:
    return ('The package %s in the current directory has correlated bugs: '
            'python3 -m unittest test_pkg.py (run inside %s) fails. Fix the '
            'source files (config.py, math_ops.py, pipeline.py) so all tests '
            'pass. Do not edit test_pkg.py.' % (pkg, pkg))


def _git_prompt(task_id: str) -> str:
    if task_id == 'git_audit_1':
        ask = ('report the latest 5 commit hashes and subjects (git log -5) '
               'as "recent_commits": [{"hash": ..., "subject": ...}, ...] and '
               'the count of .py files under tools/forge_inkling_eval as '
               '"py_count_tools_forge_inkling_eval"')
    elif task_id == 'git_audit_2':
        ask = ('report the count of .js files under lib/ as "js_count_lib", '
               'the current HEAD short hash as "head_short" (git rev-parse '
               '--short HEAD), and the largest .js file under lib/ as '
               '"largest_js": {"name": ..., "size_bytes": ...} (null if none)')
    else:
        ask = ('report the count of .rs files under crates/ as '
               '"rs_count_crates", the current HEAD short hash as '
               '"head_short", and the sorted list of crate manifest paths '
               '(dirs under crates/ containing Cargo.toml, as relative paths '
               'like "crates/foo/Cargo.toml") as "crate_manifest_dirs"')
    return ('Inspect this real git repository using git and file tools. Write '
            'a single JSON object to _ab_git_audit.json in the repo root with '
            'exactly these fields: %s. Use exact values from the tools; do '
            'not invent data.' % ask)


def _sfs_prompt() -> str:
    return ('python3 -m unittest _ab_test_large.py fails in the repo root. '
            'The bug is a single subtle mistake in one function inside '
            '_ab_large_module.py. Find and fix that one line; do not touch '
            '_ab_test_large.py.')


def _lrt_prompt() -> str:
    return ('Running python3 -m unittest test_integration.py inside '
            '_ab_debug_suite/ fails: two integration tests about result '
            'caching fail while the unit tests pass. Diagnose the interaction '
            'between the modules and fix the bug. Do not edit '
            'test_integration.py.')


def build_task_catalog() -> 'list[TaskSpec]':
    tasks: 'list[TaskSpec]' = []
    mfb_repos = ['axon', 'trainloop', 'compilebench']
    for repo in mfb_repos:
        tasks.append(TaskSpec(
            task_id='mfb_%s' % repo, archetype='multi_file_bugfix',
            repo_key=repo, expected_files_touched=3, needs_git_cli=False,
            has_test_failure=True, prompt=_mfb_prompt('_ab_bench_pkg'),
            setup_fn=_mfb_setup, verify_fn=_mfb_verify))
    git_specs = [('git_audit_1', 'axon', 1), ('git_audit_2', 'trainloop', 1),
                 ('git_audit_3', 'micode', 1)]
    for tid, repo, eft in git_specs:
        tasks.append(TaskSpec(
            task_id=tid, archetype='git_ops_cli', repo_key=repo,
            expected_files_touched=eft, needs_git_cli=True,
            has_test_failure=False, prompt=_git_prompt(tid),
            setup_fn=_git_ops_setup,
            verify_fn=(lambda wt, _t=tid: _git_ops_verify(wt, _t))))
    sfs_repos = ['axon', 'trainloop', 'micode']
    for repo in sfs_repos:
        tasks.append(TaskSpec(
            task_id='sfs_%s' % repo, archetype='single_file_surgical',
            repo_key=repo, expected_files_touched=1, needs_git_cli=False,
            has_test_failure=True, prompt=_sfs_prompt(),
            setup_fn=_sfs_setup, verify_fn=_sfs_verify))
    lrt_repos = ['axon', 'trainloop', 'compilebench']
    for repo in lrt_repos:
        tasks.append(TaskSpec(
            task_id='lrt_%s' % repo, archetype='large_repo_test_debug',
            repo_key=repo, expected_files_touched=2, needs_git_cli=False,
            has_test_failure=True, prompt=_lrt_prompt(),
            setup_fn=_lrt_setup, verify_fn=_lrt_verify))
    return tasks


# --------------------------------------------------------------------------
# MiCode plumbing
# --------------------------------------------------------------------------

def parse_micode_output(output: str) -> dict:
    import re
    turns = 0
    for m in re.finditer(r'turns=(\d+)', output):
        turns = max(turns, int(m.group(1)))
    turns = max(turns, output.count('[turn '))
    tool_errors = 0
    for line in output.splitlines():
        if '[err]' in line or 'tool error' in line or 'denied' in line:
            tool_errors += 1
    return {'turns': turns, 'tool_errors': tool_errors}


def build_micode_cmd(mode: str, model: str, prompt: str) -> 'list[str]':
    if mode == 'shell':
        return ['micode', 'exec', '--no-mcp', '--mode', 'shell',
                '--model', model, prompt]
    if mode in ('codemode', 'build'):
        return ['micode', 'exec', '--mode', mode, '--model', model, prompt]
    raise ValueError('unknown mode: %r' % mode)


def _count_repo_files(repo: Path) -> int:
    try:
        out = subprocess.run(['git', '-C', str(repo), 'ls-files'],
                             capture_output=True, text=True, timeout=120)
        return len([l for l in out.stdout.splitlines() if l.strip()])
    except (OSError, subprocess.TimeoutExpired):
        return 0


def run_single_trial(task: TaskSpec, mode: str, model: str, timeout_s: float,
                     round_idx: int, repo_overrides=None,
                     runner_fn=None) -> dict:
    repos = dict(REPOS)
    if repo_overrides:
        repos.update(repo_overrides)
    repo = Path(repos[task.repo_key])
    tmp_root = Path(tempfile.mkdtemp(prefix='ab_wt_'))
    wt = tmp_root / 'wt'
    started = time.time()
    record = {
        'task_id': task.task_id, 'archetype': task.archetype,
        'repo_key': task.repo_key, 'mode': mode, 'model': model,
        'round_idx': round_idx, 'repo_files': _count_repo_files(repo),
        'expected_files_touched': task.expected_files_touched,
        'needs_git_cli': task.needs_git_cli,
        'has_test_failure': task.has_test_failure,
    }
    try:
        subprocess.run(['git', '-C', str(repo), 'worktree', 'add', '--detach',
                        str(wt), 'HEAD'],
                       capture_output=True, text=True, check=True, timeout=300)
        task.setup_fn(wt)
        cmd = build_micode_cmd(mode, model, task.prompt)
        env = dict(os.environ)
        env.update(PROXY_ENV)
        if runner_fn is not None:
            output = runner_fn(cmd, wt, env, timeout_s)
            if not isinstance(output, str):
                output = str(output or '')
        else:
            try:
                proc = subprocess.run(cmd, cwd=str(wt), env=env,
                                      capture_output=True, text=True,
                                      timeout=timeout_s)
                output = proc.stdout + proc.stderr
            except subprocess.TimeoutExpired as exc:
                raw = exc.stdout or ''
                if isinstance(raw, bytes):
                    raw = raw.decode('utf-8', 'replace')
                output = 'TIMEOUT\n' + str(raw)
        stats = parse_micode_output(output)
        passed, reason = task.verify_fn(wt)
        record.update({
            'passed': bool(passed), 'verify_reason': reason,
            'wall_s': round(time.time() - started, 3),
            'turns': stats['turns'], 'tool_errors': stats['tool_errors'],
            'timed_out': output.startswith('TIMEOUT'),
        })
        return record
    except subprocess.CalledProcessError as exc:
        record.update({'passed': False, 'verify_reason': 'worktree error: %s' % exc,
                       'wall_s': round(time.time() - started, 3),
                       'turns': 0, 'tool_errors': 0, 'timed_out': False})
        return record
    finally:
        subprocess.run(['git', '-C', str(repo), 'worktree', 'remove', '--force',
                        str(wt)], capture_output=True, text=True)
        subprocess.run(['git', '-C', str(repo), 'worktree', 'prune'],
                       capture_output=True, text=True)
        shutil.rmtree(tmp_root, ignore_errors=True)


# --------------------------------------------------------------------------
# Selector model
# --------------------------------------------------------------------------

def _median(vals):
    return statistics.median(vals) if vals else 0.0


def _p90(vals):
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    return statistics.quantiles(sorted(vals), n=10)[-1]


class ModeSelectorModel:
    def __init__(self, stats=None, h2h=None, created_at=None):
        self.stats = stats or {}
        self.h2h = h2h or {}
        self.created_at = created_at

    @staticmethod
    def _key(archetype, mode):
        return '%s|%s' % (archetype, mode)

    @classmethod
    def fit(cls, records: 'list[dict]') -> 'ModeSelectorModel':
        buckets: 'dict[str, list[dict]]' = {}
        for r in records:
            buckets.setdefault(cls._key(r['archetype'], r['mode']), []).append(r)
        stats = {}
        for key, rows in buckets.items():
            n = len(rows)
            passes = sum(1 for r in rows if r.get('passed'))
            walls = [float(r.get('wall_s', 0.0)) for r in rows]
            utility = (passes + 1.0) / (n + 2.0) * 100.0 \
                - 1.2 * _median(walls) - 0.6 * (sum(r.get('turns', 0) for r in rows) / n) \
                - 2.5 * (sum(r.get('tool_errors', 0) for r in rows) / n)
            tok_vals = [float(r.get('tokens') or 0.0) for r in rows if float(r.get('tokens') or 0.0) > 0]
            pass_toks = [float(r.get('tokens') or 0.0) for r in rows if r.get('passed') and float(r.get('tokens') or 0.0) > 0]
            tokens_per_pass = round(sum(tok_vals) / passes, 1) if (tok_vals and passes > 0) else (
                round(sum(pass_toks) / len(pass_toks), 1) if pass_toks else None
            )
            archetype, mode = key.split('|', 1)
            stats[key] = {
                'archetype': archetype, 'mode': mode, 'n': n,
                'passes': passes, 'pass_rate': passes / n,
                'smoothed_pass_rate': (passes + 1.0) / (n + 2.0),
                'median_wall_s': round(_median(walls), 3),
                'p90_wall_s': round(_p90(walls), 3),
                'mean_turns': round(sum(r.get('turns', 0) for r in rows) / n, 3),
                'mean_tool_errors': round(sum(r.get('tool_errors', 0) for r in rows) / n, 3),
                'tokens_per_pass': tokens_per_pass,
                'utility_score': round(utility, 3),
            }
        pairs: 'dict[tuple, list]' = {}
        for r in records:
            pairs.setdefault((r['round_idx'], r['task_id']), {})[r['mode']] = r
        shell_wins = code_wins = ties = 0
        for _k, by_mode in pairs.items():
            if 'shell' in by_mode and 'codemode' in by_mode:
                s_rec, c_rec = by_mode['shell'], by_mode['codemode']
                s, c = s_rec.get('passed'), c_rec.get('passed')
                if s and not c:
                    shell_wins += 1
                elif c and not s:
                    code_wins += 1
                elif s and c:
                    sw, cw = float(s_rec.get('wall_s') or 0.0), float(c_rec.get('wall_s') or 0.0)
                    if sw > 0 and cw > 0 and sw < cw * 0.95:
                        shell_wins += 1
                    elif sw > 0 and cw > 0 and cw < sw * 0.95:
                        code_wins += 1
                    else:
                        ties += 1
                else:
                    ties += 1
        total = shell_wins + code_wins + ties
        h2h = {'shell_wins': shell_wins, 'codemode_wins': code_wins,
               'ties': ties, 'pairs': total,
               'shell_win_rate': (shell_wins / total) if total else 0.0,
               'codemode_win_rate': (code_wins / total) if total else 0.0}
        return cls(stats=stats, h2h=h2h,
                   created_at=time.strftime('%Y-%m-%dT%H:%M:%S'))

    def _archetype_scores(self, archetype: str) -> 'dict[str, float]':
        scores = {}
        for mode in MODES:
            st = self.stats.get(self._key(archetype, mode))
            if st and st['n'] >= 1:
                scores[mode] = st['utility_score']
        return scores

    def predict_best_mode(self, task_features: dict) -> dict:
        archetype = task_features.get('archetype', '')
        scores = dict(self._archetype_scores(archetype))
        reasons = []
        for mode in MODES:
            scores.setdefault(mode, 0.0)
        if not self._archetype_scores(archetype):
            reasons.append('no empirical data; priors only')
        else:
            reasons.append('empirical utilities for %s' % archetype)
        if task_features.get('needs_git_cli'):
            scores['shell'] = scores.get('shell', 0.0) + 8.0
            reasons.append('+8 shell (needs_git_cli)')
        if task_features.get('expected_files_touched', 0) >= 3:
            scores['codemode'] = scores.get('codemode', 0.0) + 6.0
            reasons.append('+6 codemode (expected_files_touched>=3)')
        rf = task_features.get('repo_files', 0)
        if rf and rf > 2000:
            scores['shell'] = scores.get('shell', 0.0) + 2.0
            reasons.append('+2 shell (repo_files>2000)')
        ranked = sorted(MODES, key=lambda m: (-scores[m], m))
        best, second = ranked[0], ranked[1]
        margin = scores[best] - scores[second]
        confidence = 0.5 + 0.49 / (1.0 + math.exp(-margin / 4.0))
        confidence = max(0.5, min(0.99, confidence))
        flags = build_micode_cmd(best, '<model>', '<prompt>')[:-1]
        return {'mode': best, 'cli_flags': flags,
                'confidence': round(confidence, 4),
                'reason': '; '.join(reasons),
                'scores': {m: round(scores[m], 3) for m in MODES},
                'archetype_stats': {m: self.stats.get(self._key(archetype, m))
                                    for m in MODES}}

    def to_dict(self) -> dict:
        return {'schema': 'mode_selector_model.v1', 'created_at': self.created_at,
                'stats': self.stats, 'h2h': self.h2h}

    @classmethod
    def from_dict(cls, data: dict) -> 'ModeSelectorModel':
        return cls(stats=data.get('stats', {}), h2h=data.get('h2h', {}),
                   created_at=data.get('created_at'))

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True),
                     encoding='utf-8')

    @classmethod
    def load(cls, path: str) -> 'ModeSelectorModel':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _group_complete_pairs(records: 'list[dict]') -> 'dict[tuple, dict]':
    """Group records by (round_idx, task_id), keeping groups with >=2 modes."""
    groups: 'dict[tuple, dict]' = {}
    for r in records:
        groups.setdefault((r['round_idx'], r['task_id']), {})[r['mode']] = r
    return {k: v for k, v in groups.items() if len(v) >= 2}


def _policy_row(groups: 'list[dict]', pick: 'Callable[[dict], str]') -> dict:
    """Compute pass_rate/mean_wall_s for a policy over complete-pair groups."""
    n = len(groups)
    passes = 0
    walls: 'list[float]' = []
    for by_mode in groups:
        chosen = by_mode.get(pick(by_mode))
        if chosen is None:
            continue
        if chosen.get('passed'):
            passes += 1
        walls.append(float(chosen.get('wall_s', 0.0)))
    return {'pass_rate': (passes / n) if n else 0.0,
            'mean_wall_s': round(sum(walls) / len(walls), 3) if walls else 0.0}


def evaluate_selector_cv(records: 'list[dict]') -> dict:
    """Cross-validate the learned mode selector against fixed-mode policies."""
    groups = _group_complete_pairs(records)
    rounds = sorted({k[0] for k in groups})
    tasks = sorted({k[1] for k in groups})
    if len(rounds) >= 2:
        cv_type = 'leave_one_round_out'
        folds = [(r, [k for k in groups if k[0] == r]) for r in rounds]
    elif len(tasks) >= 2:
        cv_type = 'leave_one_task_out'
        folds = [(t, [k for k in groups if k[1] == t]) for t in tasks]
    else:
        return {'cv_type': 'insufficient', 'n_eval_tasks': 0, 'policies': {},
                'beats_all_fixed': False}
    eval_keys = [k for _f, ks in folds for k in ks]

    # Fixed-mode policies (always_shell / always_codemode / always_build)
    policies: 'dict[str, dict]' = {}
    fixed = {'always_shell': 'shell', 'always_codemode': 'codemode',
             'always_build': 'build'}
    for name, mode in fixed.items():
        policies[name] = _policy_row([groups[k] for k in eval_keys],
                                     lambda _bm, _m=mode: _m)

    # mode_selector_cv: fit on all folds except fold f, predict each eval group
    sel_pass = 0
    sel_walls: 'list[float]' = []
    for _f, keys in folds:
        eval_set = set(keys)
        train = [r for r in records
                 if (r['round_idx'], r['task_id']) not in eval_set]
        fitted = ModeSelectorModel.fit(train)
        for k in keys:
            by_mode = groups[k]
            sample = next(iter(by_mode.values()))
            feats = {'archetype': sample.get('archetype', ''),
                     'repo_files': sample.get('repo_files', 0),
                     'expected_files_touched':
                         sample.get('expected_files_touched', 0),
                     'needs_git_cli':
                         bool(sample.get('needs_git_cli', False))}
            chosen_mode = fitted.predict_best_mode(feats)['mode']
            chosen = by_mode.get(chosen_mode)
            if chosen is None:
                continue
            if chosen.get('passed'):
                sel_pass += 1
            sel_walls.append(float(chosen.get('wall_s', 0.0)))
    n_eval = len(eval_keys)
    policies['mode_selector_cv'] = {
        'pass_rate': (sel_pass / n_eval) if n_eval else 0.0,
        'mean_wall_s': (round(sum(sel_walls) / len(sel_walls), 3)
                        if sel_walls else 0.0)}

    # hindsight_oracle: pick a passing mode per group, else shell
    policies['hindsight_oracle'] = _policy_row(
        [groups[k] for k in eval_keys],
        lambda bm: next((m for m, r in bm.items() if r.get('passed')), 'shell'))

    fixed_prs = [policies[n]['pass_rate'] for n in fixed]
    best_fixed = max(fixed_prs) if fixed_prs else 0.0
    for name, p in policies.items():
        p['wins_vs_best_fixed'] = bool(p['pass_rate'] > best_fixed)
    return {'cv_type': cv_type, 'n_eval_tasks': n_eval,
            'policies': policies,
            'beats_all_fixed': bool(policies['mode_selector_cv']['pass_rate']
                                    > best_fixed
                                    and fixed_prs)}


def render_markdown_report(records: 'list[dict]', model: ModeSelectorModel) -> str:
    lines = ['# Mode A/B Shootout Report', '']
    lines += ['## Overall by mode', '',
              '| mode | trials | passes | pass_rate | median_wall_s | mean_turns | mean_tool_errors |',
              '|---|---|---|---|---|---|---|']
    for mode in MODES:
        rows = [r for r in records if r['mode'] == mode]
        n = len(rows)
        p = sum(1 for r in rows if r.get('passed'))
        med = round(_median([float(r.get('wall_s', 0.0)) for r in rows]), 2)
        mt = round(sum(r.get('turns', 0) for r in rows) / n, 2) if n else 0
        me = round(sum(r.get('tool_errors', 0) for r in rows) / n, 2) if n else 0
        lines.append('| %s | %d | %d | %.3f | %s | %s | %s |'
                     % (mode, n, p, (p / n) if n else 0.0, med, mt, me))
    lines += ['', '## Winning mode per archetype', '',
              '| archetype | winner | best_score | n_trials |', '|---|---|---|---|']
    for arch in ARCHETYPES:
        best_mode, best_score, n = '-', '-', 0
        for mode in MODES:
            st = model.stats.get(ModeSelectorModel._key(arch, mode))
            if st:
                n += st['n']
                if best_mode == '-' or st['utility_score'] > best_score:
                    best_mode, best_score = mode, st['utility_score']
        lines.append('| %s | %s | %s | %d |'
                     % (arch, best_mode,
                        (round(best_score, 2) if best_mode != '-' else '-'), n))
    h = model.h2h or {}
    lines += ['', '## Head-to-head: shell vs codemode', '',
              '| pairs | shell wins | codemode wins | ties | shell win rate | codemode win rate |',
              '|---|---|---|---|---|---|',
              '| %s | %s | %s | %s | %.3f | %.3f |' % (
                  h.get('pairs', 0), h.get('shell_wins', 0),
                  h.get('codemode_wins', 0), h.get('ties', 0),
                  h.get('shell_win_rate', 0.0), h.get('codemode_win_rate', 0.0)), '']
    lines += ['## Learned decision rules', '']
    for arch in ARCHETYPES:
        feats = {'archetype': arch, 'repo_files': 0,
                 'expected_files_touched': 1, 'needs_git_cli': arch == 'git_ops_cli',
                 'has_test_failure': arch != 'git_ops_cli'}
        pred = model.predict_best_mode(feats)
        lines.append('- **%s** -> `%s` (confidence %.2f): %s'
                     % (arch, pred['mode'], pred['confidence'], pred['reason']))
    cv = evaluate_selector_cv(records)
    lines += ['', '## Cross-validation: ModeSelector vs fixed modes', '',
              'cv_type: %s | n_eval_tasks: %d | beats_all_fixed: %s' % (
                  cv['cv_type'], cv['n_eval_tasks'], cv['beats_all_fixed']),
              '', '| policy | pass_rate | mean_wall_s | wins_vs_best_fixed |',
              '|---|---|---|---|']
    for name, p in cv['policies'].items():
        lines.append('| %s | %.3f | %s | %s |'
                     % (name, p['pass_rate'], p['mean_wall_s'],
                        p['wins_vs_best_fixed']))
    lines += ['', '_Generated by mode_ab_bench_and_selector.py_', '']
    return '\n'.join(lines)


# --------------------------------------------------------------------------
# Bench driver + CLI
# --------------------------------------------------------------------------

def _append_jsonl(path: str, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(record, sort_keys=True) + '\n')


def _read_jsonl(path: str) -> 'list[dict]':
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _interleave_tasks(tasks: 'list[TaskSpec]') -> 'list[TaskSpec]':
    """Interleave tasks across archetypes: index 0 of every archetype, then
    index 1 of every archetype, ... so short runs cover all 4 archetypes."""
    by_arch: 'dict[str, list]' = {a: [] for a in ARCHETYPES}
    for t in tasks:
        by_arch.setdefault(t.archetype, []).append(t)
    max_len = max((len(v) for v in by_arch.values()), default=0)
    return [t for i in range(max_len) for a in ARCHETYPES
            for t in by_arch[a][i:i + 1]]


def run_bench(duration_min: float, modes: 'list[str]', task_timeout: float,
              model_name: str, out_jsonl: str, model_out: str,
              report_out: str, smoke: bool, runner_fn=None) -> dict:
    tasks = build_task_catalog()
    if smoke:
        picked = []
        for arch in ARCHETYPES:
            picked += [t for t in tasks if t.archetype == arch][:1]
        tasks = picked
        rounds = [0]
    else:
        rounds = range(10 ** 9)
    tasks = _interleave_tasks(tasks)
    started = time.time()
    budget = duration_min * 60.0
    n_records = 0
    for round_idx in rounds:
        if not smoke and (time.time() - started) >= budget:
            break
        for task_idx, task in enumerate(tasks):
            if not smoke and (time.time() - started) >= budget:
                break
            # Deterministically rotate mode order per (round, task) so no
            # mode systematically runs cold or hot first.
            mode_order = list(modes)
            random.Random('%d:%d' % (round_idx, task_idx)).shuffle(mode_order)
            for mode in mode_order:
                rec = run_single_trial(task, mode, model_name, task_timeout,
                                       round_idx, runner_fn=runner_fn)
                _append_jsonl(out_jsonl, rec)
                n_records += 1
                print('[round=%s task=%s arch=%s mode=%s pass=%s wall=%ss '
                      'turns=%s errs=%s]' % (
                          round_idx, task.task_id, task.archetype, mode,
                          rec['passed'], rec['wall_s'], rec['turns'],
                          rec['tool_errors']), flush=True)
            # Incrementally re-fit so model/report are readable mid-run.
            records = _read_jsonl(out_jsonl)
            fitted = ModeSelectorModel.fit(records)
            fitted.save(model_out)
            Path(report_out).parent.mkdir(parents=True, exist_ok=True)
            Path(report_out).write_text(
                render_markdown_report(records, fitted), encoding='utf-8')
    records = _read_jsonl(out_jsonl)
    fitted = ModeSelectorModel.fit(records)
    fitted.save(model_out)
    Path(report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(report_out).write_text(render_markdown_report(records, fitted),
                                encoding='utf-8')
    return {'records': n_records, 'model': fitted, 'records_all': records}


def _self_test() -> int:
    # Fast in-process check (<100ms). Never discovers unit tests or spawns
    # subprocesses here -- this is called by --self-test.
    catalog = build_task_catalog()
    assert len(catalog) == 12, 'expected 12 tasks, got %d' % len(catalog)
    for arch in ARCHETYPES:
        n = sum(1 for t in catalog if t.archetype == arch)
        assert n == 3, 'archetype %s has %d tasks' % (arch, n)

    synthetic = [
        {'task_id': 'git_audit_1', 'archetype': 'git_ops_cli', 'mode': 'shell',
         'passed': True, 'wall_s': 10.0, 'turns': 2, 'tool_errors': 0,
         'round_idx': 0},
        {'task_id': 'git_audit_1', 'archetype': 'git_ops_cli', 'mode': 'codemode',
         'passed': False, 'wall_s': 20.0, 'turns': 4, 'tool_errors': 1,
         'round_idx': 0},
        {'task_id': 'git_audit_2', 'archetype': 'git_ops_cli', 'mode': 'shell',
         'passed': True, 'wall_s': 12.0, 'turns': 2, 'tool_errors': 0,
         'round_idx': 1},
        {'task_id': 'git_audit_2', 'archetype': 'git_ops_cli', 'mode': 'codemode',
         'passed': False, 'wall_s': 22.0, 'turns': 5, 'tool_errors': 0,
         'round_idx': 1},
        {'task_id': 'mfb_axon', 'archetype': 'multi_file_bugfix', 'mode': 'codemode',
         'passed': True, 'wall_s': 40.0, 'turns': 20, 'tool_errors': 0,
         'round_idx': 0},
        {'task_id': 'mfb_axon', 'archetype': 'multi_file_bugfix', 'mode': 'shell',
         'passed': False, 'wall_s': 45.0, 'turns': 25, 'tool_errors': 2,
         'round_idx': 0},
    ]
    model = ModeSelectorModel.fit(synthetic)
    assert model.predict_best_mode(
        {'archetype': 'git_ops_cli', 'needs_git_cli': True})['mode'] == 'shell'
    assert model.predict_best_mode(
        {'archetype': 'multi_file_bugfix', 'expected_files_touched': 4})['mode'] == 'codemode'

    with tempfile.TemporaryDirectory() as td:
        model_tmp = str(Path(td) / 'model.json')
        model.save(model_tmp)
        loaded = ModeSelectorModel.load(model_tmp)
        assert loaded.stats == model.stats, 'save/load roundtrip lost stats'
    report = render_markdown_report(synthetic, model)
    assert report and report.strip(), 'empty markdown report'
    assert '## Cross-validation: ModeSelector vs fixed modes' in report

    cv = evaluate_selector_cv(synthetic)
    assert cv['cv_type'] == 'leave_one_round_out', cv['cv_type']
    assert cv['n_eval_tasks'] == 3, cv['n_eval_tasks']
    assert set(cv['policies']) == {'always_shell', 'always_codemode',
                                   'always_build', 'mode_selector_cv',
                                   'hindsight_oracle'}

    print('self-test PASS: 12 tasks, ModeSelectorModel verified')
    return 0


def infer_archetype_from_prompt(prompt: str) -> dict:
    """Infer ModeSelectorModel task_features (`archetype`, `needs_git_cli`, `expected_files_touched`) from a raw prompt."""
    t = (prompt or '').strip().lower()
    needs_git = any(k in t for k in ('git ', 'commit', 'branch', 'rebase', 'log-report', 'log report', 'audit', 'diff', 'status', 'ls ', 'grep '))
    multi_file = any(k in t for k in (
        'multi-file', 'multi file', 'refactor', 'sweep', 'all files', 'every file',
        'across the', 'across files', 'codebase-wide', 'rename everywhere', 'boundary bug',
        'deprecated-call', 'migration',
    ))
    test_debug = any(k in t for k in (
        'debug', 'failing test', 'regression', 'triage', 'recover', 'marathon',
        'stack trace', 'traceback', 'panic', 'crash', 'cargo test', 'pytest',
    ))
    if needs_git and not multi_file:
        archetype = 'git_ops_cli'
    elif multi_file:
        archetype = 'multi_file_bugfix'
    elif test_debug:
        archetype = 'large_repo_test_debug'
    else:
        archetype = 'single_file_surgical'
    return {
        'archetype': archetype,
        'needs_git_cli': needs_git,
        'expected_files_touched': 4 if multi_file else 1,
    }


def load_harnessbench_mode_records(results_dir: str) -> 'list[dict]':
    """Convert HarnessBench `results/runs-*.jsonl` MiCode mode rows into ModeSelectorModel training records."""
    root = Path(results_dir)
    if (root / 'results').is_dir():
        root = root / 'results'
    if not root.is_dir():
        return []
    task_archetype = {
        'reverse-string': 'single_file_surgical',
        'slugify': 'single_file_surgical',
        'multi-file-refactor': 'multi_file_bugfix',
        'boundary-bug-sweep': 'multi_file_bugfix',
        'deprecated-call-sweep': 'multi_file_bugfix',
        'debug-fix': 'large_repo_test_debug',
        'recover-after-error': 'large_repo_test_debug',
        'context-marathon': 'large_repo_test_debug',
        'context-marathon-ledger': 'large_repo_test_debug',
        'rust-borrow-perf-fix': 'large_repo_test_debug',
        'python-polyglot-bugfix': 'large_repo_test_debug',
        'multi-file-regression-triage': 'large_repo_test_debug',
        'log-report': 'git_ops_cli',
        'delegation-audit': 'large_repo_test_debug',
        'delegation-forced': 'large_repo_test_debug',
    }
    records: list[dict] = []
    for idx, p in enumerate(sorted(root.glob('runs-*.jsonl'))):
        for r in _read_jsonl(str(p)):
            h = str(r.get('harness') or '').strip()
            v = str(r.get('harnessVariant') or '').strip()
            mode = None
            if h == 'micode-shell' or (h == 'micode' and v.startswith('shell')):
                mode = 'shell'
            elif h in ('micode-codemode', 'micode-rlm') or (h == 'micode' and v in ('codemode', 'rlm')):
                mode = 'codemode'
            elif h == 'micode-build' or (h == 'micode' and v in ('build', '')):
                mode = 'build'
            if mode not in MODES:
                continue
            tname = str(r.get('taskName') or '').strip()
            if not tname:
                continue
            archetype = task_archetype.get(tname) or infer_archetype_from_prompt(tname)['archetype']
            score = float(r.get('overallScore') or 0.0)
            passed = (str(r.get('status') or '').lower() == 'success') and (score >= 0.99)
            wall_s = float(r.get('durationMs') or 0.0) / 1000.0
            turns = int(r.get('numTurns') or r.get('toolCallCount') or 1)
            tool_errors = int(r.get('toolErrorCount') or 0)
            usage = r.get('tokenUsage') or r.get('usage')
            usage = usage if isinstance(usage, dict) else {}
            total_tokens = int(
                r.get('totalTokens')
                or r.get('total_tokens')
                or usage.get('total_tokens')
                or ((int(r.get('inputTokens') or usage.get('inputTokens') or usage.get('input_tokens') or 0))
                    + (int(r.get('outputTokens') or usage.get('outputTokens') or usage.get('output_tokens') or 0)))
                or 0
            )
            records.append({
                'archetype': archetype,
                'mode': mode,
                'task_id': tname,
                'round_idx': f'{idx}:{int(r.get("trial") or 0)}',
                'passed': passed,
                'wall_s': wall_s,
                'turns': turns,
                'tool_errors': tool_errors,
                'tokens': total_tokens,
            })
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--duration-min', type=float, default=60)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--task-timeout', type=float, default=150)
    ap.add_argument('--model', default='claude-fusen')
    ap.add_argument('--out-jsonl', default=DEFAULT_JSONL)
    ap.add_argument('--model-out', default=DEFAULT_MODEL_OUT)
    ap.add_argument('--report-out', default=DEFAULT_REPORT_OUT)
    ap.add_argument('--fit-only', action='store_true')
    ap.add_argument('--fit-harnessbench', default=None,
                    help='Path to HarnessBench repo or results/ dir to fit ModeSelectorModel from live runs-*.jsonl')
    ap.add_argument('--predict', default=None,
                    help='JSON task_features, e.g. {"archetype":"git_ops_cli"}')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()
    if args.predict is not None:
        feats = json.loads(args.predict)
        model = (ModeSelectorModel.load(args.model_out)
                 if Path(args.model_out).is_file() else ModeSelectorModel())
        print(json.dumps(model.predict_best_mode(feats), indent=2, sort_keys=True))
        return 0
    if args.fit_harnessbench is not None:
        records = load_harnessbench_mode_records(args.fit_harnessbench)
        if not records:
            print('no MiCode mode records found under %s' % args.fit_harnessbench, file=sys.stderr)
            return 1
        fitted = ModeSelectorModel.fit(records)
        fitted.save(args.model_out)
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(
            render_markdown_report(records, fitted), encoding='utf-8')
        print('fit %d harnessbench records -> %s' % (len(records), args.model_out))
        return 0
    if args.fit_only:
        records = _read_jsonl(args.out_jsonl)
        if not records:
            print('no records in %s' % args.out_jsonl, file=sys.stderr)
            return 1
        fitted = ModeSelectorModel.fit(records)
        fitted.save(args.model_out)
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(
            render_markdown_report(records, fitted), encoding='utf-8')
        print('fit %d records -> %s' % (len(records), args.model_out))
        return 0
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print('unknown modes: %s' % bad, file=sys.stderr)
        return 1
    summary = run_bench(args.duration_min, modes, args.task_timeout, args.model,
                        args.out_jsonl, args.model_out, args.report_out,
                        args.smoke)
    print('wrote %d records; report: %s' % (summary['records'], args.report_out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
