#!/usr/bin/env python3
"""Tier-3 Algorithmic + Library-Engineering Multi-File Python RLVR Sandboxes.

Zero-leakage, parameterized multi-file Python bugfix tasks targeting the exact
failure families observed on LiveCodeBench (O(N) timeout vs digit DP, 1-indexed
functional-graph IndexError, two-pointer/binary-search off-by-one) and
BigCodeBench-Hard (zipfile/csv/edge-case library engineering).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

SCHEMA = "axon.tier3_algo_lib_sandboxes/1"


def _count_peak_upto_exact(n: int) -> int:
    """Reference O(log N) exact count of peak-first integers in [10, n]."""
    if n < 10:
        return 0
    s = [int(c) for c in str(n)]
    length = len(s)
    total = 0
    for k in range(2, length):
        for d in range(1, 10):
            total += d ** (k - 1)
    for d in range(1, s[0]):
        total += d ** (length - 1)
    d = s[0]
    for i in range(1, length):
        total += min(d, s[i]) * (d ** (length - 1 - i))
        if s[i] >= d:
            break
    else:
        total += 1
    return total


def build_tier3_algo_lib_sandbox_tasks(seed: int | None = None) -> list[dict[str, Any]]:
    """Return 4 hard, zero-eval-leakage Tier-3 multi-file Python RLVR sandbox tasks."""
    rng = random.Random(int(seed) if seed is not None else 20261221)
    exp_pow = rng.choice([8, 9, 10])
    big_hi = 10 ** exp_pow
    big_expected = _count_peak_upto_exact(big_hi) - _count_peak_upto_exact(9)
    mid_hi = rng.choice([4321, 5432, 6543])
    mid_expected = _count_peak_upto_exact(mid_hi) - _count_peak_upto_exact(99)
    n_extra = rng.choice([5, 6, 7])
    q_shift = rng.choice([1, 2, 3])
    m_mult = rng.choice([2, 3, 4])

    tasks: list[dict[str, Any]] = []

    # ---- Task 1: O(log N) Digit DP (`count_peak_first`) ----
    t1_counter_buggy = textwrap.dedent(
        """\
        def count_peak_first(lo: int, hi: int) -> int:
            \"\"\"Count integers x in [lo, hi] (lo >= 10) whose first decimal digit
            is strictly greater than every subsequent digit (e.g. 21, 530; not 22).
            \"\"\"
            # BUG 1: uses `first < int(c)` (allows equal digits like 22)
            # BUG 2: O(hi - lo) brute-force loop times out for hi = 10**9
            total = 0
            for x in range(lo, hi + 1):
                s = str(x)
                first = int(s[0])
                if all(first >= int(c) for c in s[1:]):
                    total += 1
            return total
        """
    )
    t1_report = textwrap.dedent(
        """\
        from counter import count_peak_first


        def range_summary(lo: int, hi: int) -> dict[str, int]:
            return {"lo": lo, "hi": hi, "count": count_peak_first(lo, hi)}
        """
    )
    t1_test = textwrap.dedent(
        """\
        import unittest
        from counter import count_peak_first
        from report import range_summary


        class TestCounter(unittest.TestCase):
            def test_small_strict_inequality(self):
                # 10, 20, 21 -> 3 (22 is NOT counted)
                self.assertEqual(count_peak_first(10, 25), 3)
                self.assertEqual(count_peak_first(21, 22), 1)

            def test_two_digit_and_hundred(self):
                self.assertEqual(count_peak_first(10, 99), 45)
                self.assertEqual(range_summary(10, 100)["count"], 46)


        if __name__ == "__main__":
            unittest.main()
        """
    )
    t1_hidden = textwrap.dedent(
        f"""\
        from counter import count_peak_first
        assert count_peak_first(10, 99) == 45
        assert count_peak_first(100, {mid_hi}) == {mid_expected}
        assert count_peak_first(10, {big_hi}) == {big_expected}
        """
    )
    tasks.append({
        "task_id": f"git-sandbox-t3-digit-dp-p{exp_pow}",
        "domain": "coding",
        "tier": "tier3",
        "prompt": (
            "Fix `counter.py` so `count_peak_first(lo, hi)` uses strict inequality "
            "(first digit > every subsequent digit) AND runs in O(log hi) digit DP "
            "for ranges up to 10**10. Run `python3 -m unittest test_counter.py`."
        ),
        "files": {
            "counter.py": t1_counter_buggy,
            "report.py": t1_report,
            "test_counter.py": t1_test,
        },
        "visible_test_file": "test_counter.py",
        "hidden_test_code": t1_hidden,
    })

    # ---- Task 2: 1-Indexed Functional Graph Cycle Count ----
    t2_fgraph_buggy = textwrap.dedent(
        """\
        def cycle_node_count(edges: list[int]) -> int:
            \"\"\"Count nodes on directed cycles in a 1-indexed functional graph.
            `edges` has length N with values in 1..N; node i points to edges[i - 1].
            \"\"\"
            n = len(edges)
            # BUG: 0-indexed array of length n indexed directly by 1-indexed node -> IndexError on node n
            visited = [0] * n
            on_cycle = 0
            for start in range(1, n + 1):
                path: list[int] = []
                idx_map: dict[int, int] = {}
                cur = start
                while cur not in idx_map and not visited[cur]:
                    idx_map[cur] = len(path)
                    path.append(cur)
                    cur = edges[cur - 1]
                if cur in idx_map:
                    on_cycle += len(path) - idx_map[cur]
                for node in path:
                    visited[node] = 1
            return on_cycle
        """
    )
    t2_analyzer = textwrap.dedent(
        """\
        from fgraph import cycle_node_count


        def graph_report(edges: list[int]) -> dict[str, int]:
            c = cycle_node_count(edges)
            return {"nodes": len(edges), "cycle_nodes": c, "tail_nodes": len(edges) - c}
        """
    )
    t2_test = textwrap.dedent(
        """\
        import unittest
        from fgraph import cycle_node_count
        from analyzer import graph_report


        class TestAnalyzer(unittest.TestCase):
            def test_self_loop_and_two_cycle(self):
                self.assertEqual(cycle_node_count([1]), 1)
                self.assertEqual(cycle_node_count([2, 1]), 2)

            def test_rho_tail(self):
                # 1->2, 2->3, 3->2 (cycle={2,3}, tail={1})
                rep = graph_report([2, 3, 2])
                self.assertEqual(rep["cycle_nodes"], 2)
                self.assertEqual(rep["tail_nodes"], 1)


        if __name__ == "__main__":
            unittest.main()
        """
    )
    t2_hidden = textwrap.dedent(
        f"""\
        from fgraph import cycle_node_count
        assert cycle_node_count([2, 1, 4, 3, 5]) == 5
        assert cycle_node_count([1] * {n_extra}) == 1
        ring = list(range(2, {n_extra} + 1)) + [1]
        assert cycle_node_count(ring) == {n_extra}
        """
    )
    tasks.append({
        "task_id": f"git-sandbox-t3-fgraph-1idx-n{n_extra}",
        "domain": "coding",
        "tier": "tier3",
        "prompt": (
            "Fix the 1-indexed functional-graph IndexError bug in `fgraph.py` so "
            "`cycle_node_count` handles nodes `1..N` safely without off-by-one crashes. "
            "Run `python3 -m unittest test_analyzer.py`."
        ),
        "files": {
            "fgraph.py": t2_fgraph_buggy,
            "analyzer.py": t2_analyzer,
            "test_analyzer.py": t2_test,
        },
        "visible_test_file": "test_analyzer.py",
        "hidden_test_code": t2_hidden,
    })

    # ---- Task 3: Binary-Search Range Half-Pairs Off-by-One ----
    t3_matcher_buggy = textwrap.dedent(
        """\
        def can_pair_half(arr: list[int], l: int, r: int, k: int) -> bool:
            \"\"\"Return True iff k disjoint pairs (a, b) with 2*a <= b exist in sorted arr[l:r+1].\"\"\"
            # BUG: off-by-one right-half start `r - k + t` instead of `r - k + 1 + t`
            return all(2 * arr[l + t] <= arr[r - k + t] for t in range(k))
        """
    )
    t3_queries = textwrap.dedent(
        """\
        from matcher import can_pair_half


        def max_half_pairs(arr: list[int], l: int, r: int) -> int:
            lo, hi, ans = 0, (r - l + 1) // 2, 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if can_pair_half(arr, l, r, mid):
                    ans = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            return ans
        """
    )
    t3_test = textwrap.dedent(
        """\
        import unittest
        from queries import max_half_pairs


        class TestQueries(unittest.TestCase):
            def test_exact_boundary_pairs(self):
                # [2, 4, 5, 8]: (2, 5) and (4, 8) -> 2 pairs
                self.assertEqual(max_half_pairs([2, 4, 5, 8], 0, 3), 2)

            def test_subrange_and_zero(self):
                self.assertEqual(max_half_pairs([1, 2, 4, 5, 8, 9], 1, 4), 2)
                self.assertEqual(max_half_pairs([3, 5], 0, 1), 0)


        if __name__ == "__main__":
            unittest.main()
        """
    )
    t3_hidden = textwrap.dedent(
        f"""\
        from queries import max_half_pairs
        s = {q_shift}
        arr = [x * s for x in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        assert max_half_pairs(arr, 0, 9) == 5
        assert max_half_pairs([2*s, 4*s, 5*s, 8*s], 0, 3) == 2
        assert max_half_pairs([100], 0, 0) == 0
        """
    )
    tasks.append({
        "task_id": f"git-sandbox-t3-range-pairs-q{q_shift}",
        "domain": "coding",
        "tier": "tier3",
        "prompt": (
            "Fix the off-by-one boundary bug in `matcher.py` (`can_pair_half`) so "
            "`queries.max_half_pairs` matches the k smallest with the k largest items "
            "in sorted `arr[l:r+1]`. Run `python3 -m unittest test_queries.py`."
        ),
        "files": {
            "matcher.py": t3_matcher_buggy,
            "queries.py": t3_queries,
            "test_queries.py": t3_test,
        },
        "visible_test_file": "test_queries.py",
        "hidden_test_code": t3_hidden,
    })

    # ---- Task 4: Stdlib Zip + CSV Archive Summary Pipeline ----
    t4_archive_buggy = textwrap.dedent(
        """\
        import zipfile


        def list_csv_members(zip_path: str) -> list[str]:
            \"\"\"Return regular .csv members, excluding directory entries and __MACOSX/.\"\"\"
            # BUG: does not exclude directory entries ending with '/' or '__MACOSX/' entries
            with zipfile.ZipFile(zip_path, "r") as zf:
                return [n for n in zf.namelist() if n.endswith(".csv")]


        def read_member_text(zip_path: str, name: str) -> str:
            with zipfile.ZipFile(zip_path, "r") as zf:
                return zf.read(name).decode("utf-8")
        """
    )
    t4_pipeline_buggy = textwrap.dedent(
        """\
        import csv
        import io
        from archive_io import list_csv_members, read_member_text


        def summarize_zip_csvs(zip_path: str) -> dict[str, float]:
            \"\"\"Sum numeric `amount` by `category` across valid CSV files in `zip_path`.\"\"\"
            totals: dict[str, float] = {}
            for name in list_csv_members(zip_path):
                reader = csv.DictReader(io.StringIO(read_member_text(zip_path, name)))
                for row in reader:
                    cat = (row.get("category") or "").strip()
                    amt_raw = (row.get("amount") or "").strip()
                    if not cat:
                        continue
                    # BUG: crashes on blank/non-numeric amount values
                    totals[cat] = totals.get(cat, 0.0) + float(amt_raw)
            return {k: round(v, 2) for k, v in sorted(totals.items())}
        """
    )
    t4_test = textwrap.dedent(
        """\
        import tempfile
        import unittest
        import zipfile
        from pathlib import Path
        from pipeline import summarize_zip_csvs


        class TestPipeline(unittest.TestCase):
            def test_skips_macosx_and_bad_rows(self):
                with tempfile.TemporaryDirectory() as td:
                    zp = Path(td) / "data.zip"
                    with zipfile.ZipFile(zp, "w") as zf:
                        zf.writestr("sub/", "")
                        zf.writestr("sub/a.csv", "category,amount\\nfood,3.25\\nfood,N/A\\ntravel,\\n")
                        zf.writestr("__MACOSX/._a.csv", "category,amount\\nfood,999.0\\n")
                    self.assertEqual(summarize_zip_csvs(str(zp)), {"food": 3.25})


        if __name__ == "__main__":
            unittest.main()
        """
    )
    t4_hidden = textwrap.dedent(
        f"""\
        import tempfile, zipfile
        from pathlib import Path
        from pipeline import summarize_zip_csvs
        m = {m_mult}
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "h.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("dir/", "")
                zf.writestr("dir/x.csv", f"category,amount\\nbeta,{{1.5 * m}}\\nalpha,{{2.25 * m}}\\nbad,oops\\n")
                zf.writestr("__MACOSX/dir/._x.csv", "category,amount\\nalpha,500.0\\n")
                zf.writestr("empty.csv", "category,amount\\n")
            got = summarize_zip_csvs(str(zp))
            assert list(got.keys()) == ["alpha", "beta"], got
            assert got == {{"alpha": round(2.25 * m, 2), "beta": round(1.5 * m, 2)}}, got
        """
    )
    tasks.append({
        "task_id": f"git-sandbox-t3-zip-csv-summary-m{m_mult}",
        "domain": "coding",
        "tier": "tier3",
        "prompt": (
            "Fix `archive_io.py` and `pipeline.py` so `summarize_zip_csvs` skips "
            "`__MACOSX/` and directory entries, ignores blank/non-numeric `amount` rows, "
            "and returns a sorted dict rounded to 2 decimals. Run `python3 -m unittest test_pipeline.py`."
        ),
        "files": {
            "archive_io.py": t4_archive_buggy,
            "pipeline.py": t4_pipeline_buggy,
            "test_pipeline.py": t4_test,
        },
        "visible_test_file": "test_pipeline.py",
        "hidden_test_code": t4_hidden,
    })

    return tasks


def _run_task_checks(files: dict[str, str], visible_test_file: str, hidden_test_code: str) -> tuple[bool, bool]:
    with tempfile.TemporaryDirectory(prefix="axon_t3_check_") as td:
        root = Path(td)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        vis = subprocess.run(
            [sys.executable, "-m", "unittest", visible_test_file],
            cwd=str(root), capture_output=True, text=True, timeout=8, check=False,
        )
        hid = subprocess.run(
            [sys.executable, "-c", hidden_test_code],
            cwd=str(root), capture_output=True, text=True, timeout=8, check=False,
        )
        return vis.returncode == 0, hid.returncode == 0


def run_self_test() -> dict[str, Any]:
    tasks = build_tier3_algo_lib_sandbox_tasks(seed=42)
    assert len(tasks) == 4, len(tasks)

    # Gate A: every task MUST FAIL visible tests on initial buggy starter code
    for t in tasks:
        assert t["tier"] == "tier3" and t["domain"] == "coding"
        assert len(t["files"]) == 3 and t["visible_test_file"] in t["files"]
        vis_ok, _ = _run_task_checks(t["files"], t["visible_test_file"], t["hidden_test_code"])
        assert not vis_ok, f"{t['task_id']} trivially passed visible tests"

    # Gate B: reference fixes MUST PASS both visible and hidden tests (proves zero broken assertions)
    ref_patches = [
        {"counter.py": textwrap.dedent(
            """\
            def _upto(n: int) -> int:
                if n < 10:
                    return 0
                s = [int(c) for c in str(n)]
                L = len(s)
                tot = sum(d ** (k - 1) for k in range(2, L) for d in range(1, 10))
                tot += sum(d ** (L - 1) for d in range(1, s[0]))
                d = s[0]
                for i in range(1, L):
                    tot += min(d, s[i]) * (d ** (L - 1 - i))
                    if s[i] >= d:
                        break
                else:
                    tot += 1
                return tot

            def count_peak_first(lo: int, hi: int) -> int:
                return _upto(hi) - _upto(lo - 1)
            """
        )},
        {"fgraph.py": textwrap.dedent(
            """\
            def cycle_node_count(edges: list[int]) -> int:
                n = len(edges)
                visited = [0] * (n + 1)
                on_cycle = 0
                for start in range(1, n + 1):
                    path: list[int] = []
                    idx_map: dict[int, int] = {}
                    cur = start
                    while cur not in idx_map and not visited[cur]:
                        idx_map[cur] = len(path)
                        path.append(cur)
                        cur = edges[cur - 1]
                    if cur in idx_map:
                        on_cycle += len(path) - idx_map[cur]
                    for node in path:
                        visited[node] = 1
                return on_cycle
            """
        )},
        {"matcher.py": textwrap.dedent(
            """\
            def can_pair_half(arr: list[int], l: int, r: int, k: int) -> bool:
                return all(2 * arr[l + t] <= arr[r - k + 1 + t] for t in range(k))
            """
        )},
        {
            "archive_io.py": textwrap.dedent(
                """\
                import zipfile
                def list_csv_members(zip_path: str) -> list[str]:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        return [n for n in zf.namelist() if n.endswith(".csv") and not n.endswith("/") and not n.startswith("__MACOSX/") and "/__MACOSX/" not in n]
                def read_member_text(zip_path: str, name: str) -> str:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        return zf.read(name).decode("utf-8")
                """
            ),
            "pipeline.py": textwrap.dedent(
                """\
                import csv, io
                from archive_io import list_csv_members, read_member_text
                def summarize_zip_csvs(zip_path: str) -> dict[str, float]:
                    totals: dict[str, float] = {}
                    for name in list_csv_members(zip_path):
                        reader = csv.DictReader(io.StringIO(read_member_text(zip_path, name)))
                        for row in reader:
                            cat = (row.get("category") or "").strip()
                            amt_raw = (row.get("amount") or "").strip()
                            if not cat or not amt_raw:
                                continue
                            try:
                                val = float(amt_raw)
                            except ValueError:
                                continue
                            totals[cat] = totals.get(cat, 0.0) + val
                    return {k: round(v, 2) for k, v in sorted(totals.items())}
                """
            ),
        },
    ]
    for t, patch in zip(tasks, ref_patches):
        fixed_files = {**t["files"], **patch}
        vis_ok, hid_ok = _run_task_checks(fixed_files, t["visible_test_file"], t["hidden_test_code"])
        assert vis_ok and hid_ok, f"{t['task_id']} reference fix failed (vis={vis_ok}, hid={hid_ok})"

    return {"ok": True, "schema": f"{SCHEMA}.selftest", "tasks": len(tasks), "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-3 Algorithmic + Library RLVR Sandboxes")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "tasks": len(build_tier3_algo_lib_sandbox_tasks())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
