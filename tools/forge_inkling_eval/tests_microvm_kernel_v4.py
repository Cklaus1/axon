#!/usr/bin/env python3
"""Tests for Wave 4 Pillar 9 (#381-#390): MicroVM sandbox, security & host
kernel tuning. Synthetic fixtures only; no live sysctl/governor is ever written."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import microvm_kernel_v4 as mk  # noqa: E402


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mk.main(argv)
    return rc, out.getvalue(), err.getvalue()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name

    def tearDown(self):
        self._td.cleanup()


class TestHelpers(unittest.TestCase):
    def test_cpu_list_roundtrip(self):
        self.assertEqual(mk.parse_cpu_list("0-3,16"), {0, 1, 2, 3, 16})
        self.assertEqual(mk.format_cpu_list({0, 1, 2, 5}), "0-2,5")
        self.assertEqual(mk.format_cpu_list([]), "")
        self.assertEqual(mk.parse_cpu_list("x,2"), {2})


# --------------------------------------------------------------------------
class Test381SnapshotPool(unittest.TestCase):
    def make(self, **kw):
        clk = [0.0]
        pool = mk.MicroVMSnapshotPool(clock=lambda: clk[0], **kw)
        return pool, clk

    def test_restore_within_12ms_budget(self):
        pool, _ = self.make(max_pool=4)
        pool.add_snapshot("a", pages=256)
        r = pool.restore("a", touched_pages=100)
        self.assertTrue(r["within_budget"])
        self.assertLess(r["restore_ms"], 12.0)
        self.assertEqual(r["budget_ms"], 12.0)

    def test_restore_over_budget_flagged(self):
        pool, _ = self.make(max_pool=1, base_restore_ms=2.0, cow_page_ms=0.02)
        pool.add_snapshot("big", pages=2000)
        r = pool.restore("big")  # 2 + 40ms
        self.assertFalse(r["within_budget"])

    def test_max_pool_cap(self):
        pool, _ = self.make(max_pool=2)
        pool.add_snapshot("a")
        pool.add_snapshot("b")
        with self.assertRaises(mk.SnapshotPoolError):
            pool.add_snapshot("c")
        self.assertEqual(pool.stats()["pool_size"], 2)

    def test_duplicate_and_unknown(self):
        pool, _ = self.make()
        pool.add_snapshot("a")
        with self.assertRaises(mk.SnapshotPoolError):
            pool.add_snapshot("a")
        with self.assertRaises(mk.SnapshotPoolError):
            pool.restore("nope")

    def test_lease_and_release(self):
        pool, _ = self.make()
        pool.add_snapshot("a")
        r = pool.restore("a")
        self.assertEqual(pool.stats()["leases"], 1)
        self.assertEqual(pool.release(r["lease_id"])["snapshot_id"], "a")
        self.assertEqual(pool.stats()["leases"], 0)
        with self.assertRaises(mk.SnapshotPoolError):
            pool.release(r["lease_id"])

    def test_reclaim_only_expired(self):
        pool, clk = self.make(lease_ttl_s=60.0)
        pool.add_snapshot("a")
        pool.add_snapshot("b")
        old = pool.restore("a")
        clk[0] = 50.0
        fresh = pool.restore("b")
        self.assertEqual(pool.reclaim(now=59.0), [])
        reaped = pool.reclaim(now=61.0)
        self.assertEqual([r["lease_id"] for r in reaped], [old["lease_id"]])
        self.assertEqual(reaped[0]["reason"], "ttl_expired")
        self.assertEqual(pool.stats()["leases"], 1)
        self.assertEqual(pool.reclaim(now=200.0)[0]["lease_id"], fresh["lease_id"])

    def test_eviction_skips_leased(self):
        pool, _ = self.make(max_pool=2)
        pool.add_snapshot("a")
        pool.add_snapshot("b")
        pool.restore("a")
        pool.add_snapshot("c", evict=True)  # must evict b, not leased a
        self.assertEqual(list(pool._pool), ["a", "c"])

    def test_evict_fails_when_all_leased(self):
        pool, _ = self.make(max_pool=1)
        pool.add_snapshot("a")
        pool.restore("a")
        with self.assertRaises(mk.SnapshotPoolError):
            pool.add_snapshot("b", evict=True)

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            mk.MicroVMSnapshotPool(max_pool=0)
        pool, _ = self.make()
        pool.add_snapshot("a", pages=10)
        with self.assertRaises(ValueError):
            pool.restore("a", touched_pages=11)


# --------------------------------------------------------------------------
class Test382IoUring(unittest.TestCase):
    def ops(self, n, kind="read"):
        return [{"op": kind, "path": "/f%d" % (i % 10)} for i in range(n)]

    def test_chunking(self):
        p = mk.IoUringBatchPlanner(sq_depth=64).plan(self.ops(150))
        self.assertEqual(p["chunk_count"], 3)
        self.assertEqual([c["sqes"] for c in p["chunks"]], [64, 64, 22])
        self.assertEqual(sum(c["sqes"] for c in p["chunks"]), 150)

    def test_syscall_reduction(self):
        p = mk.IoUringBatchPlanner(sq_depth=64).plan(self.ops(100))
        self.assertEqual(p["classic_syscalls"], 300)
        self.assertEqual(p["uring_syscalls"], 2 + 10)  # 2 enters + 10 registered files
        self.assertEqual(p["syscall_reduction"], 288)
        self.assertGreater(p["reduction_pct"], 90.0)

    def test_stat_ops_cost_one_syscall(self):
        p = mk.IoUringBatchPlanner(fixed_files=False).plan(self.ops(10, "stat"))
        self.assertEqual(p["classic_syscalls"], 10)

    def test_empty_plan(self):
        p = mk.IoUringBatchPlanner().plan([])
        self.assertEqual((p["chunk_count"], p["reduction_pct"]), (0, 0.0))

    def test_rejects_bad_ops(self):
        pl = mk.IoUringBatchPlanner()
        with self.assertRaises(ValueError):
            pl.plan([{"op": "unlink", "path": "/x"}])
        with self.assertRaises(ValueError):
            pl.plan([{"op": "read"}])
        with self.assertRaises(ValueError):
            mk.IoUringBatchPlanner(sq_depth=0)


# --------------------------------------------------------------------------
class Test383CCD0(unittest.TestCase):
    def setUp(self):
        self.plan = mk.VCacheCCD0AffinityPlanner(
            topology=dict(mk.VCacheCCD0AffinityPlanner.MODEL_9950X3D, detected=True)).plan()

    def test_latency_critical_on_ccd0_with_smt(self):
        lc = self.plan["pinning"][0]
        self.assertEqual(lc["ccds"], [0])
        self.assertEqual(lc["cpus"], "0-7,16-23")
        self.assertEqual(lc["taskset"], "taskset -c 0-7,16-23")
        self.assertIn("AllowedCPUs=0-7,16-23", lc["cpuset"])

    def test_background_on_ccd1(self):
        bg = self.plan["pinning"][1]
        self.assertEqual(bg["ccds"], [1])
        self.assertEqual(bg["cpus"], "8-15,24-31")
        self.assertIn("timers", bg["workloads"])

    def test_isolation_and_vcache(self):
        self.assertTrue(self.plan["isolation_ok"])
        self.assertEqual(self.plan["ccds"][0]["vcache_mb"], 96)
        self.assertTrue(self.plan["ccds"][0]["latency_critical"])

    def test_fallback_detection_is_flagged_not_fatal(self):
        det = mk.VCacheCCD0AffinityPlanner().detect()
        self.assertIn("ccds", det)
        self.assertIn("detected", det)
        if not det["detected"]:
            self.assertIn("fallback_reason", det)

    def test_custom_workloads(self):
        p = mk.VCacheCCD0AffinityPlanner(
            topology=mk.VCacheCCD0AffinityPlanner.MODEL_9950X3D).plan(
            latency_critical=["rustc"], background=["cron"])
        self.assertEqual(p["pinning"][0]["workloads"], ["rustc"])
        self.assertEqual(p["pinning"][1]["workloads"], ["cron"])


# --------------------------------------------------------------------------
class Test384Governor(TmpCase):
    def test_dry_run_default_writes_nothing(self):
        calls = []
        gp = mk.DynamicGovernorPolicy(sys_root=self.td, cores=[0, 1],
                                      writer=lambda p, v: calls.append((p, v)))
        plan = gp.plan()
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["applied"])
        self.assertEqual(calls, [])
        self.assertEqual(len(plan["commands"]), 2)
        self.assertEqual(plan["revert_after_burst"][0]["target"], "powersave")

    def test_apply_without_writer_refuses(self):
        gp = mk.DynamicGovernorPolicy(sys_root=self.td, cores=[0])
        with self.assertRaises(RuntimeError):
            gp.plan(apply=True)

    def test_apply_uses_injected_writer_only(self):
        calls = []
        gp = mk.DynamicGovernorPolicy(sys_root=self.td, cores=[2],
                                      writer=lambda p, v: calls.append((p, v)))
        plan = gp.plan(apply=True)
        self.assertTrue(plan["applied"])
        self.assertEqual(calls[0][1], "performance")
        self.assertTrue(calls[0][0].startswith(self.td))

    def test_perf_watt_estimate(self):
        est = mk.DynamicGovernorPolicy(cores=[0]).perf_watt_estimate()
        self.assertGreater(est["burst_perf_per_watt"], 1.0)
        self.assertEqual(est["verdict"], "burst-then-revert")

    def test_reads_fake_sysfs(self):
        write(os.path.join(self.td, "devices/system/cpu/cpu0/cpufreq/scaling_governor"), "powersave\n")
        write(os.path.join(self.td, "devices/system/cpu/cpu0/cpufreq/scaling_available_governors"),
              "performance powersave\n")
        gp = mk.DynamicGovernorPolicy(sys_root=self.td, cores=[0, 1])
        a = gp.audit()
        self.assertTrue(a["read_only"])
        self.assertEqual(a["cores"][0]["governor"], "powersave")
        self.assertEqual(a["cores"][0]["available"], ["performance", "powersave"])
        self.assertEqual(a["cores"][1]["governor"], "unknown")

    def test_bad_burst_rejected(self):
        gp = mk.DynamicGovernorPolicy(cores=[0])
        with self.assertRaises(ValueError):
            gp.plan(burst_s=0)
        with self.assertRaises(ValueError):
            gp.plan(cores=[])


# --------------------------------------------------------------------------
class Test385Tmpfs(unittest.TestCase):
    def test_fits_all_on_tmpfs(self):
        p = mk.TmpfsBuildTierPlanner(total_ram_mb=64 * 1024, incremental_gb=12.0).plan()
        self.assertTrue(p["tmpfs"]["fits_incremental"])
        self.assertEqual(p["spill_to_disk_mb"], 0.0)
        self.assertEqual(p["nvme_wear"]["saved_pct"], 100.0)
        self.assertEqual(p["recommendation"], "all-incremental-on-tmpfs")

    def test_spill_when_ram_small(self):
        p = mk.TmpfsBuildTierPlanner(total_ram_mb=16 * 1024, incremental_gb=12.0).plan()
        self.assertFalse(p["tmpfs"]["fits_incremental"])
        self.assertGreater(p["spill_to_disk_mb"], 0.0)
        self.assertLess(p["nvme_wear"]["saved_pct"], 100.0)
        self.assertEqual(p["recommendation"], "spill-coldest-deps-to-nvme")
        self.assertGreater(p["nvme_wear"]["daily_write_gb_with_tier"], 0.0)

    def test_explicit_cap_and_threshold(self):
        p = mk.TmpfsBuildTierPlanner(tmpfs_cap_mb=8192, incremental_gb=12.0,
                                     spill_headroom_mb=2048).plan()
        self.assertEqual(p["spill_threshold_mb"], 6144.0)
        self.assertEqual(p["tmpfs"]["resident_mb"], 6144.0)
        self.assertAlmostEqual(p["spill_to_disk_mb"], 12288.0 - 6144.0)

    def test_wear_years_estimate(self):
        p = mk.TmpfsBuildTierPlanner(daily_write_gb=40.0, nvme_tbw=1200.0).plan()
        self.assertAlmostEqual(p["nvme_wear"]["tbw_years_estimate"],
                               1200.0 * 1024 / 40.0 / 365, places=1)

    def test_zero_writes_is_infinite_life_none(self):
        p = mk.TmpfsBuildTierPlanner(daily_write_gb=0.0).plan()
        self.assertIsNone(p["nvme_wear"]["tbw_years_estimate"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mk.TmpfsBuildTierPlanner(total_ram_mb=0).plan()


# --------------------------------------------------------------------------
class Test386AllocatorTHP(TmpCase):
    def thp(self, raw):
        write(os.path.join(self.td, "kernel/mm/transparent_hugepage/enabled"), raw)

    def test_madvise_ok(self):
        self.thp("always [madvise] never\n")
        r = mk.AllocatorTHPAuditor(sys_root=self.td, proc_root=self.td).audit()
        self.assertEqual(r["thp_active"], "madvise")
        self.assertTrue(r["thp_ok"])
        self.assertTrue(r["read_only"])

    def test_always_flagged(self):
        self.thp("[always] madvise never\n")
        r = mk.AllocatorTHPAuditor(sys_root=self.td, proc_root=self.td).audit()
        self.assertFalse(r["thp_ok"])
        self.assertEqual(r["verdict"], "action-recommended")

    def test_missing_thp_is_unknown(self):
        r = mk.AllocatorTHPAuditor(sys_root=self.td, proc_root=self.td).audit()
        self.assertEqual(r["thp_active"], "unknown")
        self.assertFalse(r["thp_ok"])

    def test_per_binary_recommendation(self):
        r = mk.AllocatorTHPAuditor(binaries=["/usr/bin/axon-core", "/opt/tool"],
                                   sys_root=self.td, proc_root=self.td).audit()
        names = {b["binary"]: b for b in r["binaries"]}
        self.assertEqual(names["/usr/bin/axon-core"]["allocator"], "mimalloc")
        self.assertEqual(names["/opt/tool"]["allocator"], "jemalloc")
        self.assertIn("LD_PRELOAD=libmimalloc.so", names["/usr/bin/axon-core"]["recommendations"])

    def test_observed_preload_in_maps(self):
        write(os.path.join(self.td, "42/comm"), "myd\n")
        write(os.path.join(self.td, "42/maps"), "7f00 r-xp /usr/lib/libjemalloc.so.2\n")
        b = mk.AllocatorTHPAuditor(sys_root=self.td, proc_root=self.td).audit_binary("/bin/myd")
        self.assertEqual(b["allocator"], "jemalloc")
        self.assertEqual(b["recommendations"], [])

    def test_audit_does_not_write(self):
        self.thp("always [madvise] never\n")
        before = sorted(os.listdir(self.td))
        mk.AllocatorTHPAuditor(binaries=["x"], sys_root=self.td, proc_root=self.td).audit()
        self.assertEqual(sorted(os.listdir(self.td)), before)


# --------------------------------------------------------------------------
class Test387Seccomp(TmpCase):
    def manifest(self, **kw):
        m = {"schema": "axon-manifest/1", "name": "svc", "sandbox_root": "/srv/axon",
             "effects": ["fs.read", "clock"], "paths": [{"path": "/srv/axon/data"}]}
        m.update(kw)
        return m

    def syscalls(self, pol):
        return {r["syscall"] for r in pol["seccomp_bpf"]["prog"]}

    def test_compiles_tight_allowlist(self):
        pol = mk.AxmetaSeccompPolicyCompiler().compile(self.manifest())
        sc = self.syscalls(pol)
        self.assertIn("openat", sc)
        self.assertIn("clock_gettime", sc)
        self.assertNotIn("connect", sc)
        self.assertNotIn("execve", sc)
        self.assertEqual(pol["seccomp_bpf"]["default_action"], "kill_thread")
        self.assertTrue(pol["fail_closed"])
        self.assertEqual(pol["syscall_count"], len(sc))

    def test_net_effect_widens_only_that_effect(self):
        pol = mk.AxmetaSeccompPolicyCompiler().compile(self.manifest(effects=["fs.read", "net.connect"]))
        sc = self.syscalls(pol)
        self.assertIn("connect", sc)
        self.assertNotIn("bind", sc)

    def test_landlock_rules(self):
        pol = mk.AxmetaSeccompPolicyCompiler().compile(
            self.manifest(effects=["fs.read", "fs.write"]))
        rule = pol["landlock"]["ruleset"][0]
        self.assertEqual(rule["path"], "/srv/axon/data")
        self.assertIn("read_file", rule["access"])
        self.assertIn("write_file", rule["access"])
        self.assertNotIn("execute", rule["access"])

    def test_unknown_effect_fails_closed(self):
        with self.assertRaises(mk.AxmetaPolicyError) as cm:
            mk.AxmetaSeccompPolicyCompiler().compile(
                self.manifest(effects=["fs.read", "quantum.teleport"]))
        self.assertIn("quantum.teleport", str(cm.exception))
        self.assertIn("failing closed", str(cm.exception))

    def test_missing_or_empty_effects_fail_closed(self):
        c = mk.AxmetaSeccompPolicyCompiler()
        m = self.manifest()
        del m["effects"]
        with self.assertRaises(mk.AxmetaPolicyError):
            c.compile(m)
        with self.assertRaises(mk.AxmetaPolicyError):
            c.compile(self.manifest(effects=[]))

    def test_bad_schema_fails_closed(self):
        c = mk.AxmetaSeccompPolicyCompiler()
        with self.assertRaises(mk.AxmetaPolicyError):
            c.compile(self.manifest(schema="axon-manifest/2"))
        with self.assertRaises(mk.AxmetaPolicyError):
            c.compile("not a dict")
        with self.assertRaises(mk.AxmetaPolicyError):
            c.compile(self.manifest(name=""))

    def test_path_escape_fails_closed(self):
        c = mk.AxmetaSeccompPolicyCompiler()
        for bad in ("/etc/shadow", "/srv/axon/../etc", "/srv/axonevil"):
            with self.assertRaises(mk.AxmetaPolicyError, msg=bad):
                c.compile(self.manifest(paths=[{"path": bad}]))

    def test_relative_sandbox_root_fails_closed(self):
        with self.assertRaises(mk.AxmetaPolicyError):
            mk.AxmetaSeccompPolicyCompiler().compile(self.manifest(sandbox_root="srv/axon"))

    def test_compile_file(self):
        p = os.path.join(self.td, "svc.axmeta")
        write(p, json.dumps(self.manifest()))
        self.assertEqual(mk.AxmetaSeccompPolicyCompiler().compile_file(p)["name"], "svc")
        write(p, "{not json")
        with self.assertRaises(mk.AxmetaPolicyError):
            mk.AxmetaSeccompPolicyCompiler().compile_file(p)
        with self.assertRaises(mk.AxmetaPolicyError):
            mk.AxmetaSeccompPolicyCompiler().compile_file(os.path.join(self.td, "missing"))


# --------------------------------------------------------------------------
class Test388Watchdog(unittest.TestCase):
    def unit(self, **kw):
        u = {"WatchdogSec": "2", "Restart": "always", "RestartSec": "0.2",
             "ExecStopPost": "/usr/bin/axon-rollback"}
        u.update(kw)
        return u

    def make(self, over=None):
        clk = [0.0]
        units = {d: self.unit() for d in mk.DAEMONS}
        units.update(over or {})
        return mk.SystemdWatchdogHeartbeat(units=units, clock=lambda: clk[0]), clk

    def test_all_four_daemons_checked(self):
        hb, _ = self.make()
        res = hb.check_all()
        self.assertEqual([r["daemon"] for r in res["daemons"]],
                         ["fusen", "loopgate", "weightlab", "venus"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["mttr_budget_s"], 3.0)

    def test_slow_restart_breaks_mttr(self):
        hb, _ = self.make({"venus": self.unit(RestartSec="5")})
        res = hb.check_all()
        self.assertFalse(res["ok"])
        self.assertEqual(res["failing"], ["venus"])
        row = [r for r in res["daemons"] if r["daemon"] == "venus"][0]
        self.assertFalse(row["within_mttr_budget"])

    def test_missing_watchdog_and_restart(self):
        hb, _ = self.make({"fusen": {"Restart": "no"}})
        row = hb.check_daemon("fusen")
        self.assertFalse(row["ok"])
        self.assertTrue(any("WatchdogSec" in i for i in row["issues"]))
        self.assertTrue(any("Restart=no" in i for i in row["issues"]))

    def test_stale_heartbeat(self):
        hb, clk = self.make()
        hb.beat("loopgate")
        clk[0] = 10.0
        row = hb.check_daemon("loopgate")
        self.assertFalse(row["ok"])
        self.assertTrue(any("stale" in i for i in row["issues"]))

    def test_heartbeat_gap_too_large(self):
        hb, clk = self.make()
        hb.beat("weightlab", now=0.0)
        hb.beat("weightlab", now=1.5)  # > WatchdogSec/2
        clk[0] = 1.6
        row = hb.check_daemon("weightlab")
        self.assertEqual(row["max_gap_s"], 1.5)
        self.assertFalse(row["ok"])

    def test_healthy_beats(self):
        hb, clk = self.make()
        hb.beat("fusen", now=0.0)
        hb.beat("fusen", now=0.5)
        clk[0] = 0.6
        row = hb.check_daemon("fusen")
        self.assertTrue(row["ok"])
        self.assertTrue(row["rollback_hook"])
        self.assertEqual(row["beats"], 2)

    def test_unknown_daemon(self):
        hb, _ = self.make()
        with self.assertRaises(KeyError):
            hb.beat("nginx")


# --------------------------------------------------------------------------
class Test389UnixSocketIPC(unittest.TestCase):
    def test_default_chain(self):
        p = mk.LocalUnixSocketIPCPlanner().plan()
        self.assertEqual(p["chain"], ["micode", "loopgate", "fusen", "weightlab"])
        self.assertEqual(p["hops_converted"], 3)
        self.assertEqual([(h["from"], h["to"]) for h in p["hops"]],
                         [("micode", "loopgate"), ("loopgate", "fusen"), ("fusen", "weightlab")])

    def test_paths_and_optional(self):
        p = mk.LocalUnixSocketIPCPlanner(run_dir="/run/x").plan()
        h = p["hops"][0]
        self.assertEqual(h["uds"], "/run/x/loopgate.sock")
        self.assertEqual(h["tcp"], "127.0.0.1:18497")
        self.assertTrue(h["optional"])
        self.assertIn("TCP listeners stay up", p["apply"])

    def test_latency_savings_math(self):
        p = mk.LocalUnixSocketIPCPlanner(tcp_hop_ms=0.2, uds_hop_ms=0.05).plan(rps=500)
        self.assertAlmostEqual(p["hops"][0]["saved_ms_per_call"], 0.15)
        self.assertAlmostEqual(p["total_saved_ms_per_roundtrip"], 0.45)
        self.assertAlmostEqual(p["hops"][0]["saved_ms_per_second_at_rps"], 75.0)
        self.assertAlmostEqual(p["savings_pct"], 75.0)

    def test_subchain_and_unknown(self):
        pl = mk.LocalUnixSocketIPCPlanner()
        self.assertEqual(pl.plan(hops=["fusen", "weightlab"])["hops_converted"], 1)
        with self.assertRaises(KeyError):
            pl.plan(hops=["fusen", "redis"])
        self.assertEqual(pl.plan(hops=["fusen"])["hops_converted"], 0)


# --------------------------------------------------------------------------
class Test390LeakWatchdog(unittest.TestCase):
    def feed(self, wd, daemon, slope_mb_per_h, n=6, base=1000.0, **kw):
        for i in range(n):
            t = i * 600.0  # every 10 min
            wd.sample(daemon, rss_mb=base + slope_mb_per_h * t / 3600.0, now=t, **kw)

    def test_leak_slope_detected(self):
        wd = mk.DaemonLeakAndVRAMWatchdog(daemons=["fusen"])
        self.feed(wd, "fusen", 30.0)
        row = wd.check_daemon("fusen")
        self.assertAlmostEqual(row["rss_slope_mb_per_h"], 30.0, places=1)
        self.assertEqual(row["status"], "leak-suspect")
        self.assertTrue(row["gc_recommended"])
        self.assertEqual(row["gc_window_utc"], "03:00Z-05:00Z")
        self.assertTrue(any("rss_slope" in r for r in row["reasons"]))

    def test_flat_rss_healthy(self):
        wd = mk.DaemonLeakAndVRAMWatchdog(daemons=["loopgate"])
        self.feed(wd, "loopgate", 0.0, cuda_frag_mb=100.0, open_fds=10, fd_limit=1024)
        row = wd.check_daemon("loopgate")
        self.assertEqual(row["status"], "healthy")
        self.assertFalse(row["gc_recommended"])
        self.assertIsNone(row["gc_window_utc"])

    def test_cuda_fragmentation_trips(self):
        wd = mk.DaemonLeakAndVRAMWatchdog(daemons=["weightlab"])
        self.feed(wd, "weightlab", 0.0, cuda_frag_mb=900.0)
        row = wd.check_daemon("weightlab")
        self.assertTrue(row["gc_recommended"])
        self.assertTrue(any("cuda_frag_mb" in r for r in row["reasons"]))

    def test_fd_ratio_trips(self):
        wd = mk.DaemonLeakAndVRAMWatchdog(daemons=["venus"])
        self.feed(wd, "venus", 0.0, open_fds=900, fd_limit=1024)
        row = wd.check_daemon("venus")
        self.assertGreater(row["fd_ratio"], 0.8)
        self.assertTrue(any("fd_ratio" in r for r in row["reasons"]))

    def test_no_data_and_single_sample(self):
        wd = mk.DaemonLeakAndVRAMWatchdog(daemons=["fusen"])
        self.assertEqual(wd.check_daemon("fusen")["status"], "no-data")
        wd.sample("fusen", rss_mb=100, now=0.0)
        self.assertEqual(wd.check_daemon("fusen")["rss_slope_mb_per_h"], 0.0)

    def test_check_all_partitions(self):
        wd = mk.DaemonLeakAndVRAMWatchdog()
        self.feed(wd, "fusen", 50.0)
        self.feed(wd, "loopgate", 0.0)
        res = wd.check_all()
        self.assertEqual(res["gc_recommended"], ["fusen"])
        self.assertEqual(res["healthy"], ["loopgate"])
        self.assertEqual(res["thresholds"]["fd_ratio"], 0.8)

    def test_bad_fd_limit(self):
        wd = mk.DaemonLeakAndVRAMWatchdog()
        with self.assertRaises(ValueError):
            wd.sample("fusen", rss_mb=1, fd_limit=0)


# --------------------------------------------------------------------------
class TestCli(unittest.TestCase):
    def test_self_test_passes(self):
        rc, out, _ = run_cli(["--self-test"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(sorted(data["checks"]), [str(i) for i in range(381, 391)])
        self.assertTrue(all(data["checks"].values()))

    def test_summary(self):
        rc, out, _ = run_cli(["--summary"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual((data["wave"], data["pillar"], data["items"]), (4, 9, "381-390"))
        self.assertTrue(data["self_test_ok"])
        self.assertEqual(data["targets"]["snapshot_restore_budget_ms"], 12.0)
        self.assertEqual(data["targets"]["watchdog_mttr_budget_s"], 3.0)
        self.assertEqual(len(data["components"]), 10)

    def test_audit_is_read_only_json_with_all_sections(self):
        rc, out, _ = run_cli(["--audit"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertTrue(data["read_only"])
        for key in ("p381_snapshot_pool", "p382_iouring", "p383_ccd0", "p384_governor",
                    "p385_tmpfs", "p386_thp_allocator", "p387_seccomp", "p388_watchdog",
                    "p389_uds", "p390_leaks"):
            self.assertIn(key, data)
            self.assertNotIn("error", data[key], key)

    def test_no_args_prints_help(self):
        rc, out, _ = run_cli([])
        self.assertEqual(rc, 0)
        self.assertIn("--self-test", out)

    def test_items_registry(self):
        self.assertEqual(sorted(mk.ITEMS), [str(i) for i in range(381, 391)])


if __name__ == "__main__":
    unittest.main()
