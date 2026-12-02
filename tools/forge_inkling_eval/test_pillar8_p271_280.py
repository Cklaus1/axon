"""Tests for Pillar 8 #271-#280 host systems tuning (all hermetic, temp dirs only)."""
import contextlib
import datetime as dt
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import systems_tuning_p271_280 as st  # noqa: E402

UTC = dt.timezone.utc


def rd(path):
    with open(path) as fh:
        return fh.read()


def w(path, text="", size=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * size if size else text.encode())
    return path


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = self._td.name
        self.addCleanup(self._td.cleanup)


class T271Numa(TmpCase):
    def test_cpu_list_roundtrip(self):
        self.assertEqual(st.parse_cpu_list("0-3,8"), {0, 1, 2, 3, 8})
        self.assertEqual(st.format_cpu_list({0, 1, 2, 5}), "0-2,5")
        self.assertEqual(st.parse_cpu_list("junk,"), set())

    def test_fake_sysfs_plan_prefers_gpu_node(self):
        r = self.tmp
        for n, cpus in ((0, "0-3"), (1, "4-7")):
            w(f"{r}/devices/system/node/node{n}/cpulist", cpus)
        for c in range(8):
            w(f"{r}/devices/system/cpu/cpu{c}/topology/core_id", str(c))
            w(f"{r}/devices/system/cpu/cpu{c}/topology/thread_siblings_list", str(c))
        gpu = {"bdf": "0000:01:00.0", "numa_node": 1, "local_cpus": [4, 5, 6, 7]}
        p = st.NumaCpuIsolationPlanner(sys_root=r, cores_per_service=2, gpu_devices=[gpu]).plan()
        self.assertEqual(p["gpu_numa_nodes"], [1])
        self.assertEqual(p["physical_core_count"], 8)
        top = p["allocations"]["axon-fusen-router"]["cpus"]
        self.assertTrue(set(top) <= {4, 5, 6, 7})  # highest weight gets GPU-local cores
        sets = [set(a["cpus"]) for a in p["allocations"].values()]
        self.assertEqual(sum(len(s) for s in sets), len(set().union(*sets)))  # disjoint
        self.assertIn("CPUAffinity=", st.NumaCpuIsolationPlanner(sys_root=r).render())

    def test_live_plan_never_raises(self):
        self.assertEqual(st.NumaCpuIsolationPlanner().plan()["item"], 271)


class T272Priority(TmpCase):
    def test_snippets_and_dry_default(self):
        g = st.InteractivePriorityDropInGenerator()
        self.assertIn("Nice=-10", g.snippet("axon-fusen-router"))
        self.assertIn("IOSchedulingClass=idle", g.snippet("cargo-build"))
        rep = g.generate(apply=False, unit_dir=self.tmp)
        self.assertFalse(any(d["written"] for d in rep["dropins"]))
        self.assertEqual(os.listdir(self.tmp), [])

    def test_apply_writes_only_under_unit_dir(self):
        rep = st.InteractivePriorityDropInGenerator(fifo=True).generate(apply=True, unit_dir=self.tmp)
        for d in rep["dropins"]:
            self.assertTrue(os.path.isfile(d["path"]))
            self.assertTrue(d["path"].startswith(self.tmp))
        self.assertIn("CPUSchedulingPolicy=fifo", rd(rep["dropins"][0]["path"]))


class T273Aspm(TmpCase):
    def test_bad_aspm_and_persistence_remediation(self):
        w(f"{self.tmp}/module/pcie_aspm/parameters/policy", "default performance [powersave] powersupersave\n")
        out = "0, RTX PRO 6000, 00:01.0, Disabled, 300, 2400, P8, Idle\n"
        a = st.PcieAspmPersistenceAuditor(sys_root=self.tmp, runner=lambda c: (0, out, ""))
        rep = a.audit()
        self.assertFalse(rep["ok"])
        cmds = " ".join(rep["remediation_commands"])
        self.assertIn("nvidia-smi -pm 1 -i 0", cmds)
        self.assertIn("-lgc 2400,2400", cmds)
        self.assertIn("pcie_aspm", cmds)

    def test_good_state_and_missing_smi(self):
        w(f"{self.tmp}/module/pcie_aspm/parameters/policy", "[default] performance powersave\n")
        a = st.PcieAspmPersistenceAuditor(sys_root=self.tmp, runner=lambda c: (127, "", "nope"))
        rep = a.audit()
        self.assertTrue(rep["ok"])
        self.assertFalse(rep["nvidia"]["available"])


class T274Tcp(TmpCase):
    def test_render_generate_audit(self):
        p = st.TcpWanSysctlProfile()
        txt = p.render()
        self.assertIn("net.ipv4.tcp_congestion_control = bbr", txt)
        dry = p.generate(path=f"{self.tmp}/s.conf")
        self.assertFalse(dry["written"])
        self.assertFalse(os.path.exists(f"{self.tmp}/s.conf"))
        applied = p.generate(path=f"{self.tmp}/d/s.conf", apply=True)
        self.assertTrue(applied["written"])
        self.assertEqual(rd(f"{self.tmp}/d/s.conf"), txt)
        rep = p.audit()
        self.assertEqual(len(rep["rows"]), len(p.values))
        self.assertEqual(rep["ok"], not rep["drift"])

    def test_override_value(self):
        self.assertIn("net.core.busy_poll = 99", st.TcpWanSysctlProfile(values={"net.core.busy_poll": 99}).render())


class T275Prefault(TmpCase):
    def test_real_posix_fadvise(self):
        f = w(f"{self.tmp}/m/a.safetensors", size=3 * 1024 * 1024)
        w(f"{self.tmp}/m/skip.txt", "no")
        pf = st.NvmeShardPrefaulter()
        rec = pf.prefault(f, chunk=1024 * 1024)
        self.assertTrue(rec["ok"], rec)
        self.assertEqual(rec["advised_bytes"], 3 * 1024 * 1024)
        self.assertEqual(rec["method"], "posix_fadvise" if hasattr(os, "posix_fadvise") else "sequential_read_fallback")
        rep = pf.run([f"{self.tmp}/m"])
        self.assertEqual(rep["file_count"], 1)
        self.assertEqual(rep["failures"], [])
        self.assertEqual(rep["total_bytes"], 3 * 1024 * 1024)

    def test_seam_chunking_and_errors(self):
        calls = []
        f = w(f"{self.tmp}/b.gguf", size=2500)
        rec = st.NvmeShardPrefaulter(fadvise=lambda fd, o, n, a: calls.append((o, n, a))).prefault(f, chunk=1000)
        self.assertEqual(calls, [(0, 1000, 3), (1000, 1000, 3), (2000, 500, 3)])
        self.assertTrue(rec["ok"])

        def boom(*a):
            raise OSError(22, "bad")
        self.assertFalse(st.NvmeShardPrefaulter(fadvise=boom).prefault(f)["ok"])
        miss = st.NvmeShardPrefaulter().prefault(f"{self.tmp}/missing.bin")
        self.assertFalse(miss["ok"])

    def test_max_bytes_trims_largest_first(self):
        w(f"{self.tmp}/big.bin", size=5000)
        w(f"{self.tmp}/small.bin", size=10)
        found = st.NvmeShardPrefaulter.discover([self.tmp], max_bytes=100)
        self.assertEqual([os.path.basename(p) for p, _ in found], ["big.bin"])


class T276Zram(TmpCase):
    def test_pressure_findings(self):
        w(f"{self.tmp}/proc/meminfo", "MemTotal: 134217728 kB\nMlocked: 0 kB\nSwapTotal: 0 kB\n")
        rep = st.ZramMlockAdvisor(proc_root=f"{self.tmp}/proc", sys_root=f"{self.tmp}/sys").audit()
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["mem_total_mb"], 131072)
        self.assertEqual(rep["zram_plan"]["recommended_gb"], 32)  # clamped
        self.assertEqual(rep["memlock_plan"]["LimitMEMLOCK"], "infinity")
        self.assertTrue(any("zram" in c for c in rep["remediation_commands"]))

    def test_healthy_with_zram(self):
        w(f"{self.tmp}/proc/meminfo", "MemTotal: 16777216 kB\nMlocked: 1048576 kB\n")
        w(f"{self.tmp}/proc/swaps", "Filename Type Size Used Priority\n/dev/zram0 partition 4194304 1024 100\n")
        w(f"{self.tmp}/sys/block/zram0/disksize", "4294967296")
        rep = st.ZramMlockAdvisor(proc_root=f"{self.tmp}/proc", sys_root=f"{self.tmp}/sys").audit()
        self.assertTrue(rep["ok"], rep["findings"])
        self.assertEqual(rep["zram"][0]["name"], "zram0")


class T277Thp(TmpCase):
    def test_thp_and_allocator_scan(self):
        w(f"{self.tmp}/sys/kernel/mm/transparent_hugepage/enabled", "[always] madvise never\n")
        w(f"{self.tmp}/r/a/Cargo.toml", '[package]\nname="a"\n[dependencies]\ntikv-jemallocator = "0.5"\n')
        w(f"{self.tmp}/r/a/src/main.rs", "fn main(){}")
        w(f"{self.tmp}/r/b/Cargo.toml", '[package]\nname="b"\n')
        w(f"{self.tmp}/r/b/src/main.rs", "fn main(){}")
        w(f"{self.tmp}/r/target/c/Cargo.toml", '[package]\nname="c"\n')
        rep = st.ThpAndAllocatorAuditor(sys_root=f"{self.tmp}/sys", roots=[f"{self.tmp}/r"]).audit()
        self.assertEqual(rep["thp"]["enabled"], "always")
        self.assertFalse(rep["thp"]["ok"])
        self.assertIn("madvise", rep["thp"]["remediation"])
        self.assertEqual(rep["manifest_count"], 2)  # target/ skipped
        self.assertEqual(len(rep["with_allocator"]), 1)
        self.assertEqual(len(rep["recommend_allocator"]), 1)
        self.assertTrue(rep["recommend_allocator"][0].endswith("b/Cargo.toml"))


class T278Sqlite(TmpCase):
    def _db(self):
        p = f"{self.tmp}/t.db"
        con = sqlite3.connect(p)
        con.execute("create table t(x)")
        con.execute("insert into t values (1)")
        con.commit()
        con.close()
        return p

    def test_dry_run_does_not_mutate(self):
        p = self._db()
        tuner = st.SqliteWalMmapTuner()
        rec = tuner.tune(p)
        self.assertTrue(rec["dry_run"])
        self.assertFalse(rec["applied"])
        self.assertTrue(rec["before"]["needs_tuning"])
        self.assertIn("PRAGMA journal_mode=WAL", rec["plan"])
        self.assertEqual(tuner.inspect(p)["journal_mode"], "delete")
        self.assertFalse(os.path.exists(p + "-wal"))

    def test_real_apply_wal_mmap_sync(self):
        p = self._db()
        rec = st.SqliteWalMmapTuner().tune(p, dry_run=False)
        self.assertTrue(rec["applied"], rec)
        self.assertEqual(rec["after"]["journal_mode"], "wal")  # persisted in file
        ac = rec["after_connection"]
        self.assertEqual(ac["journal_mode"], "wal")
        self.assertEqual(ac["synchronous"], 1)
        self.assertEqual(ac["mmap_size"], 268435456)
        con = sqlite3.connect(p)
        try:
            self.assertEqual(con.execute("select x from t").fetchone()[0], 1)
        finally:
            con.close()

    def test_apply_overrides_dry_run_and_run_dir(self):
        p = self._db()
        rep = st.SqliteWalMmapTuner().run([self.tmp], dry_run=True)
        self.assertEqual(rep["needs_tuning"], [p])
        self.assertEqual(rep["applied"], [])
        rep = st.SqliteWalMmapTuner().run([self.tmp], apply=True)
        self.assertEqual(rep["applied"], [p])
        self.assertFalse(rep["dry_run"])

    def test_missing_db_no_create(self):
        rec = st.SqliteWalMmapTuner().tune(f"{self.tmp}/nope.db", dry_run=False)
        self.assertFalse(rec["applied"])
        self.assertFalse(os.path.exists(f"{self.tmp}/nope.db"))


class T279Disk(TmpCase):
    def _fixture(self):
        inc = f"{self.tmp}/proj/target/debug/incremental"
        w(f"{inc}/x.bin", size=4096)
        w(f"{self.tmp}/proj/target/CACHEDIR.TAG", "sig")
        old = time.time() - 30 * 86400
        os.utime(inc, (old, old))
        log = w(f"{self.tmp}/logs/old.log", size=2048)
        os.utime(log, (old, old))
        new = w(f"{self.tmp}/logs/new.log", size=100)
        keep = w(f"{self.tmp}/proj/src/keep.rs", "fn main(){}")
        return inc, log, new, keep

    def _cleaner(self):
        return st.WeeklyDiskHygieneCleaner(roots=[f"{self.tmp}/proj"], log_dirs=[f"{self.tmp}/logs"],
                                           repo=self.tmp, scan_budget_s=5)

    def test_dry_run_never_deletes(self):
        paths = self._fixture()
        rep = self._cleaner().clean()  # default dry_run=True
        self.assertTrue(rep["dry_run"])
        self.assertEqual(rep["deleted"], [])
        self.assertGreaterEqual(rep["reclaimable_bytes"], 4096 + 2048)
        self.assertEqual({c["kind"] for c in rep["candidates"]}, {"log", "incremental"})
        for p in paths:
            self.assertTrue(os.path.exists(p), p)

    def test_real_clean_only_stale_artifacts(self):
        inc, log, new, keep = self._fixture()
        rep = self._cleaner().clean(dry_run=False)
        self.assertEqual(rep["errors"], [])
        self.assertFalse(os.path.exists(inc))
        self.assertFalse(os.path.exists(log))
        self.assertTrue(os.path.exists(new))
        self.assertTrue(os.path.exists(keep))

    def test_plan_reports_disk(self):
        self._fixture()
        d = self._cleaner().plan()
        self.assertGreater(d["disk"]["total_bytes"], 0)
        self.assertIn("worktrees", d)


class T280Tou(unittest.TestCase):
    S = st.OffPeakTouScheduler()

    def test_classification(self):
        self.assertEqual(self.S.classify_hour(2), st.TOU_OFF)
        self.assertEqual(self.S.classify_hour(23), st.TOU_OFF)
        self.assertEqual(self.S.classify_hour(18), st.TOU_ON)
        self.assertEqual(self.S.classify_hour(10), st.TOU_MID)
        self.assertEqual(len(self.S.hourly_table()), 24)

    def test_blackout_boundaries(self):
        d = lambda h, m: dt.datetime(2026, 1, 5, h, m, tzinfo=UTC)
        self.assertFalse(self.S.in_blackout(d(7, 24)))
        self.assertTrue(self.S.in_blackout(d(7, 25)))
        self.assertTrue(self.S.in_blackout(d(9, 54)))
        self.assertFalse(self.S.in_blackout(d(9, 55)))
        self.assertTrue(self.S.overlaps_blackout(d(6, 0), 2))
        self.assertFalse(self.S.overlaps_blackout(d(10, 0), 3))

    def test_schedule_avoids_blackout_and_saves(self):
        now = dt.datetime(2026, 1, 5, 17, 0, tzinfo=UTC)  # on-peak
        rep = self.S.schedule({"gpu0": 6, "gpu1": 6, "rtx5090": 4}, now=now)
        self.assertEqual(rep["blackout_utc"], "07:25Z-09:55Z")
        self.assertEqual(rep["current_tier"], st.TOU_ON)
        for p in rep["plans"]:
            self.assertTrue(p["feasible"])
            self.assertTrue(p["blackout_clear"])
            start = dt.datetime.strptime(p["start"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
            self.assertFalse(self.S.overlaps_blackout(start, p["hours"]), p)
            self.assertLessEqual(p["cost_usd"], p["cost_if_started_now_usd"])
            self.assertTrue(p["deferred"])
        self.assertGreater(rep["total_saved_usd"], 0)

    def test_blackout_scoped_to_target_and_errors(self):
        s = st.OffPeakTouScheduler(blackout_targets=["evo"])
        t = dt.datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
        self.assertTrue(s.in_blackout(t, "evo"))
        self.assertFalse(s.in_blackout(t, "gpu0"))
        with self.assertRaises(KeyError):
            self.S.schedule_one("gpu9", 1, t)
        with self.assertRaises(ValueError):
            self.S.schedule_one("gpu0", 0, t)

    def test_infeasible_when_window_longer_than_gap(self):
        now = dt.datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        p = self.S.schedule_one("gpu0", 100, now, horizon_hours=24)
        self.assertFalse(p["feasible"])


class TAudit(unittest.TestCase):
    def test_cli_audit_read_only_json(self):
        repo = os.path.abspath(os.path.join(HERE, "..", ".."))

        def snap():
            r = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True)
            return r.stdout
        before = snap()
        r = subprocess.run([sys.executable, os.path.join(HERE, "systems_tuning_p271_280.py"), "--audit"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["read_only"])
        for k in ("p271_numa_cpu_isolation", "p272_priority_dropins", "p273_pcie_aspm_persistence",
                  "p274_tcp_wan_sysctl", "p275_nvme_prefault", "p276_zram_mlock", "p277_thp_allocator",
                  "p278_sqlite_wal_mmap", "p279_disk_hygiene", "p280_off_peak_tou"):
            self.assertIn(k, rep)
            self.assertNotIn("error", rep[k], rep[k])
        self.assertTrue(rep["p279_disk_hygiene"]["dry_run"])
        self.assertEqual(rep["p279_disk_hygiene"]["deleted"], [])
        self.assertTrue(rep["p278_sqlite_wal_mmap"]["dry_run"])
        self.assertFalse(any(d["written"] for d in rep["p272_priority_dropins"]["preview"]["dropins"]))
        self.assertEqual(snap(), before)  # no tracked/untracked tree change

    def test_cli_without_flag_prints_help(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(st.main([]), 2)


if __name__ == "__main__":
    unittest.main()
