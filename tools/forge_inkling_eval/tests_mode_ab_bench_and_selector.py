#!/usr/bin/env python3
"""Unit tests for mode_ab_bench_and_selector.py (stdlib unittest only)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mode_ab_bench_and_selector as M


def make_git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({'GIT_AUTHOR_NAME': 'ab', 'GIT_AUTHOR_EMAIL': 'ab@x',
                'GIT_COMMITTER_NAME': 'ab', 'GIT_COMMITTER_EMAIL': 'ab@x'})

    def git(*args):
        subprocess.run(['git'] + list(args), cwd=str(path), check=True,
                       capture_output=True, text=True, env=env)
    git('init', '-b', 'main')
    (path / 'README.md').write_text('# fixture\n', encoding='utf-8')
    git('add', '-A')
    git('commit', '-m', 'initial commit')
    return path


class CatalogTests(unittest.TestCase):
    def test_catalog_has_12_tasks(self):
        self.assertEqual(len(M.build_task_catalog()), 12)

    def test_catalog_archetype_coverage(self):
        tasks = M.build_task_catalog()
        for arch in M.ARCHETYPES:
            self.assertEqual(sum(1 for t in tasks if t.archetype == arch), 3,
                             arch)

    def test_catalog_task_ids_unique(self):
        ids = [t.task_id for t in M.build_task_catalog()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_catalog_repo_keys_valid(self):
        for t in M.build_task_catalog():
            self.assertIn(t.repo_key, M.REPOS)

    def test_git_tasks_need_cli(self):
        for t in M.build_task_catalog():
            if t.archetype == 'git_ops_cli':
                self.assertTrue(t.needs_git_cli)
            else:
                self.assertFalse(t.needs_git_cli)


class FixtureMixin(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='ab_test_'))
        self.repo = make_git_repo(self.tmp / 'repo')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def worktree(self, name='wt'):
        wt = self.tmp / name
        subprocess.run(['git', '-C', str(self.repo), 'worktree', 'add',
                        '--detach', str(wt), 'HEAD'], check=True,
                       capture_output=True, text=True)
        return wt


class SetupVerifyTests(FixtureMixin):
    def _task(self, tid):
        return next(t for t in M.build_task_catalog() if t.task_id == tid)

    def test_mfb_setup_fails_then_fixed_passes(self):
        wt = self.worktree()
        t = self._task('mfb_axon')
        t.setup_fn(wt)
        ok, _ = t.verify_fn(wt)
        self.assertFalse(ok, 'broken package must fail verify')
        pkg = wt / '_ab_bench_pkg'
        (pkg / 'config.py').write_text(M.MFB_CONFIG_FIXED, encoding='utf-8')
        (pkg / 'math_ops.py').write_text(M.MFB_MATH_FIXED, encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)

    def test_mfb_alternative_implementation_passes_and_test_edit_fails(self):
        wt = self.worktree()
        t = self._task('mfb_axon')
        t.setup_fn(wt)
        pkg = wt / '_ab_bench_pkg'
        (pkg / 'config.py').write_text(M.MFB_CONFIG_FIXED, encoding='utf-8')
        alt_math = M.MFB_MATH_FIXED.replace(
            '''def clamp(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value''',
            '''def clamp(value, lo, hi):
    return max(lo, min(hi, value))''')
        self.assertIn('max(lo, min(hi, value))', alt_math)
        (pkg / 'math_ops.py').write_text(alt_math, encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, 'alternative valid clamp must pass: ' + reason)
        # Editing the test file (even to something that passes) must fail.
        (pkg / 'test_pkg.py').write_text(
            M.MFB_TEST.replace('self.assertEqual(clamp(11, 0, 10), 10)',
                               'self.assertEqual(clamp(11, 0, 10), 10)  # ok'),
            encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertFalse(ok)
        self.assertEqual(reason, 'test_pkg.py was modified')

    def test_sfs_setup_fails_then_fixed_passes(self):
        wt = self.worktree()
        t = self._task('sfs_axon')
        t.setup_fn(wt)
        ok, _ = t.verify_fn(wt)
        self.assertFalse(ok)
        src = (wt / '_ab_large_module.py').read_text(encoding='utf-8')
        self.assertIn('def f24', src)
        self.assertGreater(len(src.splitlines()), 600)
        (wt / '_ab_large_module.py').write_text(
            M._large_module_source(bug=False), encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)

    def test_lrt_setup_fails_then_fixed_passes(self):
        wt = self.worktree()
        t = self._task('lrt_axon')
        t.setup_fn(wt)
        ok, _ = t.verify_fn(wt)
        self.assertFalse(ok)
        (wt / '_ab_debug_suite' / 'router.py').write_text(
            M.DR_ROUTER_FIXED, encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)

    def test_git_audit_1_ground_truth(self):
        wt = self.worktree()
        t = self._task('git_audit_1')
        t.setup_fn(wt)
        ok, _ = t.verify_fn(wt)
        self.assertFalse(ok, 'missing audit must fail')
        gt = M._gt_git_audit_1(wt)
        self.assertEqual(len(gt['recent_commits']), 1)
        self.assertEqual(gt['recent_commits'][0]['subject'], 'initial commit')
        (wt / '_ab_git_audit.json').write_text(json.dumps(gt), encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)

    def test_git_audit_2_ground_truth(self):
        wt = self.worktree()
        t = self._task('git_audit_2')
        t.setup_fn(wt)
        (wt / 'lib').mkdir(exist_ok=True)
        (wt / 'lib' / 'a.js').write_text('x' * 10, encoding='utf-8')
        (wt / 'lib' / 'b.js').write_text('y' * 30, encoding='utf-8')
        (wt / 'lib' / 'c.txt').write_text('z', encoding='utf-8')
        gt = M._gt_git_audit_2(wt)
        self.assertEqual(gt['js_count_lib'], 2)
        self.assertEqual(gt['largest_js'], {'name': 'b.js', 'size_bytes': 30})
        self.assertTrue(gt['head_short'])
        (wt / '_ab_git_audit.json').write_text(json.dumps(gt), encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)

    def test_git_audit_3_ground_truth(self):
        wt = self.worktree()
        t = self._task('git_audit_3')
        t.setup_fn(wt)
        (wt / 'crates' / 'foo').mkdir(parents=True)
        (wt / 'crates' / 'foo' / 'Cargo.toml').write_text('[package]\n', encoding='utf-8')
        (wt / 'crates' / 'foo' / 'main.rs').write_text('fn main(){}\n', encoding='utf-8')
        gt = M._gt_git_audit_3(wt)
        self.assertEqual(gt['rs_count_crates'], 1)
        self.assertEqual(gt['crate_manifest_dirs'], ['crates/foo/Cargo.toml'])
        (wt / '_ab_git_audit.json').write_text(json.dumps({'wrong': 1}), encoding='utf-8')
        ok, _ = t.verify_fn(wt)
        self.assertFalse(ok)
        (wt / '_ab_git_audit.json').write_text(json.dumps(gt), encoding='utf-8')
        ok, reason = t.verify_fn(wt)
        self.assertTrue(ok, reason)


class HelperTests(unittest.TestCase):
    def test_parse_micode_output_turns_max(self):
        out = 'turns=3\nturns=7\n[turn 1]\n[turn 2]\n'
        self.assertEqual(M.parse_micode_output(out)['turns'], 7)

    def test_parse_micode_output_turn_count_fallback(self):
        out = '[turn 1] hi\n[turn 2] yo\n[turn 3] done\n'
        self.assertEqual(M.parse_micode_output(out)['turns'], 3)

    def test_parse_micode_output_errors(self):
        out = 'ok\n[err] boom\ntool error here\npermission denied\nfine\n'
        self.assertEqual(M.parse_micode_output(out)['tool_errors'], 3)

    def test_parse_micode_output_empty(self):
        self.assertEqual(M.parse_micode_output(''), {'turns': 0, 'tool_errors': 0})

    def test_build_micode_cmd_shell_no_mcp(self):
        cmd = M.build_micode_cmd('shell', 'm1', 'p')
        self.assertEqual(cmd[:3], ['micode', 'exec', '--no-mcp'])
        self.assertIn('--mode', cmd)
        self.assertEqual(cmd[cmd.index('--mode') + 1], 'shell')
        self.assertEqual(cmd[-1], 'p')
        self.assertEqual(cmd[cmd.index('--model') + 1], 'm1')

    def test_build_micode_cmd_codemode_and_build(self):
        for mode in ('codemode', 'build'):
            cmd = M.build_micode_cmd(mode, 'm1', 'p')
            self.assertNotIn('--no-mcp', cmd)
            self.assertEqual(cmd[cmd.index('--mode') + 1], mode)

    def test_build_micode_cmd_unknown(self):
        with self.assertRaises(ValueError):
            M.build_micode_cmd('turbo', 'm1', 'p')


class TrialTests(FixtureMixin):
    def test_run_single_trial_success_and_cleanup(self):
        task = next(t for t in M.build_task_catalog() if t.task_id == 'sfs_axon')
        captured = {}

        def runner(cmd, wt, env, timeout_s):
            captured['cmd'] = cmd
            captured['env'] = env
            captured['wt'] = wt
            (wt / '_ab_large_module.py').write_text(
                M._large_module_source(bug=False), encoding='utf-8')
            return 'turns=4\n[err] one\n'

        rec = M.run_single_trial(task, 'shell', 'm1', 60, 0,
                                 repo_overrides={'axon': str(self.repo)},
                                 runner_fn=runner)
        self.assertTrue(rec['passed'], rec['verify_reason'])
        self.assertEqual(rec['turns'], 4)
        self.assertEqual(rec['tool_errors'], 1)
        self.assertEqual(rec['round_idx'], 0)
        self.assertGreaterEqual(rec['repo_files'], 1)
        self.assertEqual(captured['env']['ANTHROPIC_BASE_URL'], 'http://127.0.0.1:3456')
        self.assertEqual(captured['env']['ANTHROPIC_API_KEY'], 'dummy-local')
        self.assertEqual(captured['cmd'][:2], ['micode', 'exec'])
        # worktree cleaned up
        out = subprocess.run(['git', '-C', str(self.repo), 'worktree', 'list'],
                             capture_output=True, text=True).stdout
        self.assertNotIn('ab_wt_', out)
        self.assertFalse(captured['wt'].exists())

    def test_run_single_trial_failure_path(self):
        task = next(t for t in M.build_task_catalog() if t.task_id == 'mfb_trainloop')
        rec = M.run_single_trial(task, 'codemode', 'm1', 60, 3,
                                 repo_overrides={'trainloop': str(self.repo)},
                                 runner_fn=lambda cmd, wt, env, t: 'turns=2')
        self.assertFalse(rec['passed'])
        self.assertEqual(rec['mode'], 'codemode')
        out = subprocess.run(['git', '-C', str(self.repo), 'worktree', 'list'],
                             capture_output=True, text=True).stdout
        self.assertNotIn('ab_wt_', out)


def _rec(task_id, arch, mode, passed, wall, turns=5, errs=0, rnd=0):
    return {'task_id': task_id, 'archetype': arch, 'mode': mode,
            'passed': passed, 'wall_s': wall, 'turns': turns,
            'tool_errors': errs, 'round_idx': rnd}


class ModelTests(unittest.TestCase):
    def _records(self):
        recs = []
        for rnd in range(4):
            # git_ops_cli: shell wins
            recs.append(_rec('git_audit_1', 'git_ops_cli', 'shell', True, 20, 6, 0, rnd))
            recs.append(_rec('git_audit_1', 'git_ops_cli', 'codemode', False, 60, 12, 3, rnd))
            recs.append(_rec('git_audit_1', 'git_ops_cli', 'build', False, 55, 11, 2, rnd))
            # multi_file_bugfix: codemode wins
            recs.append(_rec('mfb_axon', 'multi_file_bugfix', 'shell', False, 50, 10, 2, rnd))
            recs.append(_rec('mfb_axon', 'multi_file_bugfix', 'codemode', True, 25, 7, 0, rnd))
            recs.append(_rec('mfb_axon', 'multi_file_bugfix', 'build', False, 45, 9, 1, rnd))
        return recs

    def test_fit_stats_fields(self):
        m = M.ModeSelectorModel.fit(self._records())
        st = m.stats['git_ops_cli|shell']
        for k in ('n', 'passes', 'pass_rate', 'smoothed_pass_rate',
                  'median_wall_s', 'p90_wall_s', 'mean_turns',
                  'mean_tool_errors', 'utility_score'):
            self.assertIn(k, st)
        self.assertEqual(st['n'], 4)
        self.assertEqual(st['passes'], 4)
        self.assertAlmostEqual(st['smoothed_pass_rate'], 5 / 6)

    def test_predict_git_ops_prefers_shell(self):
        m = M.ModeSelectorModel.fit(self._records())
        pred = m.predict_best_mode({'archetype': 'git_ops_cli', 'repo_files': 3000,
                                    'expected_files_touched': 1,
                                    'needs_git_cli': True, 'has_test_failure': False})
        self.assertEqual(pred['mode'], 'shell')
        self.assertIn('cli_flags', pred)
        self.assertIn('--no-mcp', pred['cli_flags'])

    def test_predict_multi_file_prefers_codemode(self):
        m = M.ModeSelectorModel.fit(self._records())
        pred = m.predict_best_mode({'archetype': 'multi_file_bugfix',
                                    'repo_files': 3000,
                                    'expected_files_touched': 3,
                                    'needs_git_cli': False, 'has_test_failure': True})
        self.assertEqual(pred['mode'], 'codemode')

    def test_predict_confidence_bounds_and_shape(self):
        m = M.ModeSelectorModel.fit(self._records())
        pred = m.predict_best_mode({'archetype': 'single_file_surgical'})
        self.assertGreaterEqual(pred['confidence'], 0.5)
        self.assertLessEqual(pred['confidence'], 0.99)
        self.assertEqual(set(pred['scores']), set(M.MODES))
        self.assertIn('archetype_stats', pred)

    def test_predict_priors_without_data(self):
        m = M.ModeSelectorModel()
        pred = m.predict_best_mode({'archetype': 'git_ops_cli',
                                    'needs_git_cli': True,
                                    'expected_files_touched': 1})
        self.assertEqual(pred['mode'], 'shell')
        self.assertIn('priors', pred['reason'])

    def test_head_to_head(self):
        m = M.ModeSelectorModel.fit(self._records())
        self.assertEqual(m.h2h['pairs'], 8)
        self.assertEqual(m.h2h['shell_wins'], 4)
        self.assertEqual(m.h2h['codemode_wins'], 4)
        self.assertEqual(m.h2h['ties'], 0)
        self.assertAlmostEqual(m.h2h['shell_win_rate'], 0.5)

    def test_save_load_roundtrip(self):
        m = M.ModeSelectorModel.fit(self._records())
        path = str(self.tmp_path() / 'model.json')
        m.save(path)
        loaded = M.ModeSelectorModel.load(path)
        self.assertEqual(loaded.stats, m.stats)
        self.assertEqual(loaded.h2h, m.h2h)
        self.assertEqual(loaded.to_dict()['schema'], 'mode_selector_model.v1')

    def tmp_path(self):
        d = Path(tempfile.mkdtemp(prefix='ab_model_'))
        self.addCleanup(shutil.rmtree, d, True)
        return d


class ReportTests(unittest.TestCase):
    def test_render_markdown_report(self):
        recs = []
        for rnd in range(2):
            recs.append(_rec('git_audit_1', 'git_ops_cli', 'shell', True, 20, 6, 0, rnd))
            recs.append(_rec('git_audit_1', 'git_ops_cli', 'codemode', False, 60, 12, 3, rnd))
        m = M.ModeSelectorModel.fit(recs)
        md = M.render_markdown_report(recs, m)
        self.assertIn('# Mode A/B Shootout Report', md)
        self.assertIn('## Overall by mode', md)
        self.assertIn('## Winning mode per archetype', md)
        self.assertIn('## Head-to-head: shell vs codemode', md)
        self.assertIn('## Learned decision rules', md)
        self.assertIn('git_ops_cli', md)


class InterleaveAndCvTests(unittest.TestCase):
    def test_interleave_tasks_archetype_round_robin(self):
        tasks = M.build_task_catalog()
        ordered = M._interleave_tasks(tasks)
        self.assertEqual(len(ordered), 12)
        # first 4 positions cover all 4 archetypes exactly once
        self.assertEqual([t.archetype for t in ordered[:4]], list(M.ARCHETYPES))
        # every consecutive block of 4 is one task per archetype
        for i in range(0, 12, 4):
            self.assertEqual(sorted(t.archetype for t in ordered[i:i + 4]),
                             sorted(M.ARCHETYPES))
        # within an archetype, original catalog order is preserved
        for arch in M.ARCHETYPES:
            want = [t.task_id for t in tasks if t.archetype == arch]
            got = [t.task_id for t in ordered if t.archetype == arch]
            self.assertEqual(got, want, arch)

    def test_evaluate_selector_cv_beats_all_fixed(self):
        # shell wins git_ops_cli, codemode wins multi_file_bugfix: no fixed
        # mode can win both, so the CV selector must beat all fixed policies.
        recs = []
        for rnd in range(3):
            for tid in ('git_audit_1', 'git_audit_2'):
                recs.append(_rec(tid, 'git_ops_cli', 'shell', True, 10, 3, 0, rnd))
                recs.append(_rec(tid, 'git_ops_cli', 'codemode', False, 60, 12, 3, rnd))
                recs.append(_rec(tid, 'git_ops_cli', 'build', False, 55, 11, 2, rnd))
            for tid in ('mfb_axon', 'mfb_trainloop'):
                recs.append(_rec(tid, 'multi_file_bugfix', 'shell', False, 50, 10, 2, rnd))
                recs.append(_rec(tid, 'multi_file_bugfix', 'codemode', True, 20, 6, 0, rnd))
                recs.append(_rec(tid, 'multi_file_bugfix', 'build', False, 45, 9, 1, rnd))
        cv = M.evaluate_selector_cv(recs)
        self.assertEqual(cv['cv_type'], 'leave_one_round_out')
        self.assertEqual(cv['n_eval_tasks'], 12)
        self.assertTrue(cv['beats_all_fixed'], cv['policies'])
        pol = cv['policies']
        self.assertEqual(set(pol), {'always_shell', 'always_codemode',
                                    'always_build', 'mode_selector_cv',
                                    'hindsight_oracle'})
        self.assertAlmostEqual(pol['always_shell']['pass_rate'], 0.5)
        self.assertAlmostEqual(pol['always_codemode']['pass_rate'], 0.5)
        self.assertAlmostEqual(pol['always_build']['pass_rate'], 0.0)
        self.assertAlmostEqual(pol['mode_selector_cv']['pass_rate'], 1.0)
        self.assertAlmostEqual(pol['hindsight_oracle']['pass_rate'], 1.0)
        self.assertTrue(pol['mode_selector_cv']['wins_vs_best_fixed'])
        self.assertFalse(pol['always_shell']['wins_vs_best_fixed'])
        for p in pol.values():
            self.assertIsInstance(p['pass_rate'], float)
            self.assertIsInstance(p['mean_wall_s'], float)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='ab_cli_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.jsonl = str(self.tmp / 't.jsonl')
        self.model_out = str(self.tmp / 'm.json')
        self.report = str(self.tmp / 'r.md')
        with open(self.jsonl, 'w', encoding='utf-8') as fh:
            for rnd in range(2):
                fh.write(json.dumps(_rec('git_audit_1', 'git_ops_cli', 'shell',
                                         True, 20, 6, 0, rnd)) + '\n')
                fh.write(json.dumps(_rec('git_audit_1', 'git_ops_cli', 'codemode',
                                         False, 60, 12, 3, rnd)) + '\n')

    def test_fit_only(self):
        rc = M.main(['--fit-only', '--out-jsonl', self.jsonl,
                     '--model-out', self.model_out, '--report-out', self.report])
        self.assertEqual(rc, 0)
        self.assertTrue(Path(self.model_out).is_file())
        data = json.loads(Path(self.model_out).read_text(encoding='utf-8'))
        self.assertEqual(data['schema'], 'mode_selector_model.v1')
        self.assertIn('git_ops_cli|shell', data['stats'])
        self.assertIn('Head-to-head', Path(self.report).read_text(encoding='utf-8'))

    def test_predict(self):
        rc = M.main(['--predict', json.dumps({'archetype': 'git_ops_cli',
                                              'needs_git_cli': True}),
                     '--out-jsonl', self.jsonl, '--model-out', self.model_out,
                     '--report-out', self.report])
        self.assertEqual(rc, 0)

    def test_predict_without_model_file(self):
        rc = M.main(['--predict', json.dumps({'archetype': 'unknown_arch'}),
                     '--model-out', str(self.tmp / 'missing.json')])
        self.assertEqual(rc, 0)

    def test_fit_only_no_records(self):
        rc = M.main(['--fit-only', '--out-jsonl', str(self.tmp / 'none.jsonl'),
                     '--model-out', self.model_out, '--report-out', self.report])
        self.assertEqual(rc, 1)

    def test_bad_mode(self):
        rc = M.main(['--modes', 'shell,turbo', '--smoke'])
        self.assertEqual(rc, 1)

    def test_self_test_returns_zero(self):
        # run the suite in a subprocess to avoid recursive nesting
        proc = subprocess.run(
            [sys.executable, str(Path(M.__file__)), '--self-test'],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])


if __name__ == '__main__':
    unittest.main(verbosity=2)
