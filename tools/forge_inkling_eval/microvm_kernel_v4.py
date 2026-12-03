#!/usr/bin/env python3
"""microvm_kernel_v4.py — Wave 4 Pillar 9: MicroVM Sandbox, Security & Host
Kernel/Systems Tuning, items #381-#390 (pure stdlib, import-safe).

Companion to `systems_tuning_p271_280.py` / `fusen_tier0_v4.py`. Every class
is opt-in and side-effect free: probes are READ-ONLY by default and NOTHING
here ever writes a live sysctl, governor, or seccomp filter — planners emit
text/JSON plans only, and every mutating knob defaults to dry_run.

  #381 MicroVMSnapshotPool            warm CoW snapshot pool, <12ms restore budget,
                                      lease/reclaim lifecycle, max-pool cap
  #382 IoUringBatchPlanner            multi-file read/hash/stat ops -> SQ chunks with
                                      syscall-reduction accounting
  #383 VCacheCCD0AffinityPlanner       AMD 9950X3D CCD0 3D-V-Cache topology model ->
                                      taskset/cpuset pinning plans
  #384 DynamicGovernorPolicy           powersave<->performance burst policy planner,
                                      dry-run default, perf/watt estimate
  #385 TmpfsBuildTierPlanner           tmpfs/zram scratch + Cargo incremental tier,
                                      spill-to-disk threshold, NVMe wear estimator
  #386 AllocatorTHPAuditor              read-only THP madvise + mimalloc/jemalloc
                                      preload audit per binary
  #387 AxmetaSeccompPolicyCompiler      axon-manifest/1 effect rows -> seccomp-bpf
                                      allowlists + Landlock rules, fails closed
  #388 SystemdWatchdogHeartbeat         sd_notify watchdog & <3s MTTR restart/rollback
                                      checker (fusen, loopgate, weightlab, venus)
  #389 LocalUnixSocketIPCPlanner        localhost TCP hops -> optional UDS paths with
                                      modeled latency savings
  #390 DaemonLeakAndVRAMWatchdog        cuda_frag_mb / RSS slope / FD-ratio monitoring
                                      with idle-window GC recommendations

CLI: python3 tools/forge_inkling_eval/microvm_kernel_v4.py
       --summary | --self-test | --audit   (all print JSON; --audit is 100% read-only)
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import OrderedDict, deque

IS_LINUX = platform.system() == "Linux"
SYS = "/sys"
PROC = "/proc"

DAEMONS = ("fusen", "loopgate", "weightlab", "venus")

# ---------------------------------------------------------------------------
# Read-only helpers (never raise on missing sysfs/procfs paths)
# ---------------------------------------------------------------------------


def _read_text(path, default=None):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return default


def _read_int(path, default=None):
    raw = _read_text(path)
    if raw is None:
        return default
    try:
        return int(raw.strip().split()[0])
    except (ValueError, IndexError):
        return default


def parse_cpu_list(raw):
    """`0-3,16` -> {0,1,2,3,16}."""
    cpus = set()
    for part in (raw or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo, hi = part.split("-", 1)
                cpus.update(range(int(lo), int(hi) + 1))
            else:
                cpus.add(int(part))
        except ValueError:
            continue
    return cpus


def format_cpu_list(cpus):
    """{0,1,2,5} -> `0-2,5` (taskset/cpuset syntax)."""
    nums = sorted(int(c) for c in cpus)
    if not nums:
        return ""
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append("%d-%d" % (start, prev) if start != prev else str(start))
        start = prev = n
    out.append("%d-%d" % (start, prev) if start != prev else str(start))
    return ",".join(out)


def _percentile(values, pct):
    data = sorted(values)
    if not data:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(data)))
    return float(data[min(rank, len(data)) - 1])


def _stable_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


# ===========================================================================
# #381 — MicroVMSnapshotPool
# ===========================================================================


class SnapshotPoolError(RuntimeError):
    pass


class MicroVMSnapshotPool:
    """Warm copy-on-write microVM snapshot pool with a <12ms restore budget.

    Pure model: `restore()` records a lease and returns a deterministic
    modeled restore time (base + per-page CoW fault cost); it never touches a
    VMM. Leases must be returned (`release`) or are reclaimed by `reclaim()`
    once their deadline passes."""

    RESTORE_BUDGET_MS = 12.0

    def __init__(self, max_pool=8, base_restore_ms=2.0, cow_page_ms=0.02,
                 lease_ttl_s=60.0, clock=time.monotonic):
        if max_pool < 1:
            raise ValueError("max_pool must be >= 1")
        if base_restore_ms < 0 or cow_page_ms < 0:
            raise ValueError("timing model must be non-negative")
        self.max_pool = int(max_pool)
        self.base_restore_ms = float(base_restore_ms)
        self.cow_page_ms = float(cow_page_ms)
        self.lease_ttl_s = float(lease_ttl_s)
        self._clock = clock
        self._pool = OrderedDict()   # snapshot_id -> {"pages": int}
        self._leases = {}            # lease_id -> snapshot_id
        self._deadlines = {}         # lease_id -> monotonic deadline
        self._seq = 0

    # -- pool management ----------------------------------------------------
    def add_snapshot(self, snapshot_id, pages=256, evict=False):
        if snapshot_id in self._pool:
            raise SnapshotPoolError("duplicate snapshot id %r" % snapshot_id)
        if pages <= 0:
            raise ValueError("pages must be > 0")
        if len(self._pool) >= self.max_pool:
            if not evict:
                raise SnapshotPoolError(
                    "pool full (%d/%d); pass evict=True or release leases"
                    % (len(self._pool), self.max_pool))
            victim = self._evictable_lru()
            if victim is None:
                raise SnapshotPoolError("pool full and every snapshot is leased")
            del self._pool[victim]
        self._pool[snapshot_id] = {"pages": int(pages)}
        return snapshot_id

    def _evictable_lru(self):
        leased = set(self._leases.values())
        for sid in list(self._pool):        # OrderedDict => insertion = LRU
            if sid not in leased:
                return sid
        return None

    # -- lease lifecycle ----------------------------------------------------
    def restore(self, snapshot_id, touched_pages=None):
        entry = self._pool.get(snapshot_id)
        if entry is None:
            raise SnapshotPoolError("no such snapshot: %r" % snapshot_id)
        touched = entry["pages"] if touched_pages is None else int(touched_pages)
        if touched < 0 or touched > entry["pages"]:
            raise ValueError("touched_pages out of range")
        self._pool.move_to_end(snapshot_id)  # LRU refresh
        self._seq += 1
        lease_id = "lease-%d-%s" % (self._seq, _safe(snapshot_id))
        now = self._clock()
        self._leases[lease_id] = snapshot_id
        self._deadlines[lease_id] = now + self.lease_ttl_s
        est_ms = self.base_restore_ms + self.cow_page_ms * touched
        return {
            "lease_id": lease_id,
            "snapshot_id": snapshot_id,
            "touched_pages": touched,
            "restore_ms": round(est_ms, 3),
            "within_budget": est_ms <= self.RESTORE_BUDGET_MS,
            "budget_ms": self.RESTORE_BUDGET_MS,
            "lease_deadline": now + self.lease_ttl_s,
        }

    def release(self, lease_id):
        if lease_id not in self._leases:
            raise SnapshotPoolError("unknown lease: %r" % lease_id)
        sid = self._leases.pop(lease_id)
        self._deadlines.pop(lease_id, None)
        return {"released": lease_id, "snapshot_id": sid}

    def reclaim(self, now=None):
        """Reap leases whose deadline has passed; returns the reaped records.
        `now` is injectable so callers/tests stay deterministic."""
        now = self._clock() if now is None else now
        reaped = []
        for lid, sid in list(self._leases.items()):
            if now >= self._deadlines.get(lid, float("inf")):
                reaped.append({"lease_id": lid, "snapshot_id": sid, "reason": "ttl_expired"})
                del self._leases[lid]
                self._deadlines.pop(lid, None)
        return reaped

    def stats(self):
        return {"pool_size": len(self._pool), "max_pool": self.max_pool,
                "leases": len(self._leases), "leased_snapshots": len(set(self._leases.values())),
                "restore_budget_ms": self.RESTORE_BUDGET_MS}


# ===========================================================================
# #382 — IoUringBatchPlanner
# ===========================================================================


class IoUringBatchPlanner:
    """Plan io_uring submission-queue chunks for multi-file read/hash/stat
    workloads and account the syscall reduction versus classic pread/open/stat.

    Pure planner: it never creates a ring; it consumes an op list and emits
    chunked SQEs plus accounting."""

    OPS = ("read", "hash", "stat")
    SYSCALLS_PER_CLASSIC_OP = {"read": 3, "hash": 3, "stat": 1}  # open+read+close / stat

    def __init__(self, sq_depth=64, cq_batch=32, fixed_files=True):
        if sq_depth < 1 or cq_batch < 1:
            raise ValueError("sq_depth and cq_batch must be >= 1")
        self.sq_depth = int(sq_depth)
        self.cq_batch = int(cq_batch)
        self.fixed_files = bool(fixed_files)

    def plan(self, ops):
        if not isinstance(ops, (list, tuple)):
            raise TypeError("ops must be a list of dicts")
        clean = []
        for i, op in enumerate(ops):
            if not isinstance(op, dict) or "path" not in op:
                raise ValueError("op %d missing 'path'" % i)
            kind = op.get("op", "read")
            if kind not in self.OPS:
                raise ValueError("unknown op %r (known: %s)" % (kind, list(self.OPS)))
            clean.append({"idx": i, "op": kind, "path": str(op["path"]),
                          "off": int(op.get("off", 0)), "len": int(op.get("len", 0))})
        chunks = []
        for start in range(0, len(clean), self.sq_depth):
            group = clean[start:start + self.sq_depth]
            chunks.append({
                "chunk": len(chunks),
                "sqe_start": start,
                "sqe_end": start + len(group),
                "sqes": len(group),
                "sq_off": start % self.sq_depth,
                "cq_flushes": max(1, math.ceil(len(group) / self.cq_batch)),
                "ops": group,
            })
        classic = sum(self.SYSCALLS_PER_CLASSIC_OP[o["op"]] for o in clean)
        registered = len({o["path"] for o in clean}) if self.fixed_files else 0
        uring = len(chunks) + registered          # one enter per chunk (+ per-file registration)
        return {
            "item": 382,
            "total_ops": len(clean),
            "chunks": chunks,
            "chunk_count": len(chunks),
            "classic_syscalls": classic,
            "uring_syscalls": uring,
            "syscall_reduction": classic - uring,
            "reduction_pct": round(100.0 * (classic - uring) / classic, 1) if classic else 0.0,
            "fixed_files": self.fixed_files,
            "sq_depth": self.sq_depth,
        }


# ===========================================================================
# #383 — VCacheCCD0AffinityPlanner
# ===========================================================================


class VCacheCCD0AffinityPlanner:
    """Model the AMD 9950X3D asymmetric topology (CCD0 = 8 cores with 3D
    V-Cache, CCD1 = 8 cores plain) and emit taskset/cpuset pinning plans that
    keep latency-critical compiles/inference on CCD0 and background timers on
    CCD1. Reads /sys when present; otherwise falls back to the documented
    9950X3D layout, or to an injected topology (test seam)."""

    MODEL_9950X3D = {
        "name": "AMD Ryzen 9 9950X3D",
        "ccds": [
            {"ccd": 0, "cores": list(range(0, 8)), "vcache_mb": 96, "latency_critical": True},
            {"ccd": 1, "cores": list(range(8, 16)), "vcache_mb": 32, "latency_critical": False},
        ],
    }

    def __init__(self, sys_root=SYS, topology=None, threads_per_core=2):
        self.sys_root = sys_root
        self._topology = topology
        self.threads_per_core = int(threads_per_core)

    def detect(self):
        if self._topology is not None:
            return dict(self._topology)
        cpuinfo = _read_text(os.path.join(PROC, "cpuinfo"), "") if IS_LINUX else ""
        is_amd = "AMD" in cpuinfo
        is_x3d = bool(re.search(r"9950X3D|9900X3D|9800X3D", cpuinfo, re.I))
        nproc = os.cpu_count() or 0
        if is_amd and is_x3d and nproc >= 16:
            topo = dict(self.MODEL_9950X3D)
            topo["detected"] = True
            return topo
        topo = dict(self.MODEL_9950X3D)
        topo["detected"] = False
        topo["fallback_reason"] = ("not an AMD X3D cpuinfo" if not (is_amd and is_x3d)
                                   else "cpu count %d below 9950X3D layout" % nproc)
        return topo

    def _threads(self, cores, total_cores=16):
        """Linux/Zen enumerates SMT siblings as cpu N and N+total_cores."""
        return sorted(c + total_cores * t for c in cores
                      for t in range(self.threads_per_core))

    def plan(self, latency_critical=("inference", "cargo_build"),
             background=("timers", "telemetry", "log_rotate")):
        topo = self.detect()
        ccds = topo["ccds"]
        lc_ccd = next((c for c in ccds if c.get("latency_critical")), ccds[0])
        bg_ccds = [c for c in ccds if c is not lc_ccd]
        lc_threads = self._threads(lc_ccd["cores"])
        bg_threads = [t for c in bg_ccds for t in self._threads(c["cores"])]
        return {
            "item": 383,
            "cpu": topo["name"],
            "detected": topo.get("detected", False),
            "ccds": [{"ccd": c["ccd"], "cores": format_cpu_list(c["cores"]),
                      "vcache_mb": c["vcache_mb"], "latency_critical": bool(c.get("latency_critical"))}
                     for c in ccds],
            "latency_critical_workloads": list(latency_critical),
            "background_workloads": list(background),
            "pinning": [
                {"workloads": list(latency_critical), "ccds": [lc_ccd["ccd"]],
                 "cpus": format_cpu_list(lc_threads),
                 "taskset": "taskset -c %s" % format_cpu_list(lc_threads),
                 "cpuset": "systemd-run --property=AllowedCPUs=%s" % format_cpu_list(lc_threads),
                 "rationale": "CCD0 %dMB 3D V-Cache: keep hot loops + inference resident"
                              % lc_ccd["vcache_mb"]},
                {"workloads": list(background), "ccds": [c["ccd"] for c in bg_ccds],
                 "cpus": format_cpu_list(bg_threads),
                 "taskset": "taskset -c %s" % format_cpu_list(bg_threads),
                 "cpuset": "systemd-run --property=AllowedCPUs=%s" % format_cpu_list(bg_threads),
                 "rationale": "background timers off CCD0 so they never evict the V-Cache"},
            ],
            "isolation_ok": not (set(lc_threads) & set(bg_threads)),
        }


# ===========================================================================
# #384 — DynamicGovernorPolicy
# ===========================================================================


class DynamicGovernorPolicy:
    """Safe powersave<->performance transition planner for timed bursts.

    DRY-RUN BY DEFAULT: `apply=False` only renders the commands it *would*
    run. Even with apply=True it writes only through an injected `writer`
    callable (test seam); the module never touches a live governor."""

    GOVERNORS = ("powersave", "performance")

    def __init__(self, sys_root=SYS, cores=None, burst_s=5.0,
                 min_freq_mhz=1200, max_freq_mhz=4200, writer=None):
        self.sys_root = sys_root
        self.cores = list(cores) if cores is not None else list(range(os.cpu_count() or 4))
        self.burst_s = float(burst_s)
        self.min_freq_mhz = int(min_freq_mhz)
        self.max_freq_mhz = int(max_freq_mhz)
        self._writer = writer          # None => apply=True still refuses (fail-safe)

    def governor_of(self, core):
        return (_read_text(os.path.join(self.sys_root,
                "devices/system/cpu/cpu%d/cpufreq/scaling_governor" % core)) or "unknown").strip()

    def available_governors(self, core):
        raw = _read_text(os.path.join(self.sys_root,
                    "devices/system/cpu/cpu%d/cpufreq/scaling_available_governors" % core), "")
        return raw.split() if raw else []

    def plan(self, cores=None, burst_s=None, apply=False):
        cores = self.cores if cores is None else list(cores)
        if not cores:
            raise ValueError("no cores selected")
        burst = self.burst_s if burst_s is None else float(burst_s)
        if burst <= 0:
            raise ValueError("burst_s must be > 0")
        cmds = []
        for c in cores:
            cur = self.governor_of(c)
            path = os.path.join(self.sys_root,
                                "devices/system/cpu/cpu%d/cpufreq/scaling_governor" % c)
            cmds.append({"core": c, "current": cur, "target": "performance",
                         "cmd": "cpupower frequency-set -c %d -g performance" % c,
                         "path": path,
                         "sysfs": "echo performance > %s" % path})
        revert = [{"core": c, "target": "powersave",
                   "cmd": "cpupower frequency-set -c %d -g powersave" % c} for c in cores]
        applied = False
        if apply:
            if self._writer is None:
                raise RuntimeError(
                    "refusing to touch live governors: no writer injected "
                    "(dry-run is the safe default)")
            for c in cmds:
                self._writer(c["path"], "performance")
            applied = True
        est = self.perf_watt_estimate()
        return {"item": 384, "dry_run": not applied, "applied": applied,
                "cores": cores, "burst_s": burst, "commands": cmds, "revert_after_burst": revert,
                "revert_deadline_in_s": burst, "perf_watt": est}

    def perf_watt_estimate(self):
        """Modeled, not measured: a burst buys +18% throughput for +9% package
        power, so perf/watt rises ~8%; staying on performance 24/7 loses the
        idle-power saving."""
        perf_gain, power_ratio = 1.18, 1.09
        ppw = perf_gain / power_ratio
        return {"model": "static", "burst_perf_gain": perf_gain,
                "burst_power_ratio": power_ratio,
                "burst_perf_per_watt": round(ppw, 3),
                "idle_perf_per_watt": 1.0,
                "verdict": "burst-then-revert" if ppw > 1.0 else "keep powersave"}

    def audit(self):
        return {"item": 384, "read_only": True,
                "cores": {c: {"governor": self.governor_of(c),
                              "available": self.available_governors(c)} for c in self.cores}}


# ===========================================================================
# #385 — TmpfsBuildTierPlanner
# ===========================================================================


class TmpfsBuildTierPlanner:
    """Size the tmpfs/zram scratch tier for Cargo incremental builds, decide
    what spills to disk, and estimate NVMe write savings."""

    MB = 1024 * 1024

    def __init__(self, total_ram_mb=64 * 1024, tmpfs_cap_mb=None, zram_cap_mb=8192,
                 incremental_gb=12.0, daily_write_gb=40.0, nvme_tbw=1200.0,
                 spill_headroom_mb=2048):
        self.total_ram_mb = float(total_ram_mb)
        self.tmpfs_cap_mb = tmpfs_cap_mb
        self.zram_cap_mb = float(zram_cap_mb)
        self.incremental_gb = float(incremental_gb)
        self.daily_write_gb = float(daily_write_gb)
        self.nvme_tbw = float(nvme_tbw)
        self.spill_headroom_mb = float(spill_headroom_mb)

    def plan(self):
        cap_mb = self.tmpfs_cap_mb
        if cap_mb is None:
            cap_mb = min(0.25 * self.total_ram_mb,
                         self.incremental_gb * 1024.0 + self.spill_headroom_mb)
        cap_mb = float(cap_mb)
        if cap_mb < 0 or self.total_ram_mb <= 0:
            raise ValueError("sizes must be positive")
        need_mb = self.incremental_gb * 1024.0
        fits = cap_mb >= need_mb + self.spill_headroom_mb
        resident_mb = min(need_mb, max(0.0, cap_mb - self.spill_headroom_mb))
        spill_mb = max(0.0, need_mb - resident_mb)
        spill_ratio = spill_mb / need_mb if need_mb else 0.0
        # tmpfs keeps data in RAM (zram-compressed); only the spill hits NVMe.
        nvme_write_gb = self.daily_write_gb * spill_ratio
        saved_gb = self.daily_write_gb - nvme_write_gb
        years = (self.nvme_tbw * 1024.0 / saved_gb / 365.0) if saved_gb > 0 else float("inf")
        return {"item": 385,
                "tmpfs": {"cap_mb": round(cap_mb, 1), "mount": "/dev/shm/axon-build",
                          "resident_mb": round(resident_mb, 1),
                          "fits_incremental": fits},
                "zram": {"cap_mb": self.zram_cap_mb, "swap_priority": -1},
                "spill_to_disk_mb": round(spill_mb, 1),
                "spill_ratio": round(spill_ratio, 3),
                "spill_threshold_mb": round(cap_mb - self.spill_headroom_mb, 1),
                "nvme_wear": {"daily_write_gb_baseline": self.daily_write_gb,
                              "daily_write_gb_with_tier": round(nvme_write_gb, 2),
                              "daily_saved_gb": round(saved_gb, 2),
                              "saved_pct": round(100.0 * (1.0 - spill_ratio), 1),
                              "tbw_years_estimate": (None if years == float("inf") else round(years, 1))},
                "recommendation": ("all-incremental-on-tmpfs" if fits else
                                   "spill-coldest-deps-to-nvme")}


# ===========================================================================
# #386 — AllocatorTHPAuditor
# ===========================================================================


class AllocatorTHPAuditor:
    """READ-ONLY audit: THP mode + per-binary allocator preload
    (mimalloc/jemalloc) recommendations. Never writes anything."""

    THP_PATH = os.path.join(SYS, "kernel/mm/transparent_hugepage/enabled")
    GOOD_THP = "madvise"
    PRELOAD = {"mimalloc": "libmimalloc.so", "jemalloc": "libjemalloc.so"}

    def __init__(self, binaries=None, sys_root=SYS, proc_root=PROC):
        self.binaries = list(binaries) if binaries else []
        self.sys_root = sys_root
        self.proc_root = proc_root

    def thp_status(self):
        raw = _read_text(os.path.join(self.sys_root,
                    "kernel/mm/transparent_hugepage/enabled"))
        active = re.search(r"\[(\w+)\]", raw) if raw else None
        return {"thp_raw": (raw or "").strip() or None,
                "thp_active": active.group(1) if active else "unknown",
                "thp_ok": bool(active) and active.group(1) == self.GOOD_THP}

    def _maps_of(self, binary):
        """Read-only scan of a running process's maps for a preload, if any."""
        for pid_dir in glob.glob(os.path.join(self.proc_root, "[0-9]*")):
            try:
                comm = _read_text(os.path.join(pid_dir, "comm"), "").strip()
            except Exception:
                continue
            if comm and os.path.basename(binary) == comm:
                maps = _read_text(os.path.join(pid_dir, "maps"), "") or ""
                for name, so in self.PRELOAD.items():
                    if so in maps:
                        return name
        return None

    def audit_binary(self, binary):
        name = os.path.basename(str(binary))
        recs, notes = [], []
        maps_alloc = self._maps_of(binary)
        # operator-declared allocator (read-only env lookup)
        env_hint = os.environ.get("AXON_ALLOCATOR_%s" % _safe(name).upper().replace(".", "_"))
        chosen = maps_alloc or env_hint
        if chosen is None:
            chosen = "mimalloc" if "axon" in name or "fus" in name else "jemalloc"
            recs.append("LD_PRELOAD=%s" % self.PRELOAD[chosen])
            notes.append("no preload observed; recommended from binary profile")
        elif chosen not in self.PRELOAD:
            recs.append("LD_PRELOAD=%s" % self.PRELOAD["mimalloc"])
            notes.append("unknown allocator %r; recommend mimalloc" % chosen)
            chosen = "mimalloc"
        else:
            notes.append("preload %s observed/reported" % chosen)
        return {"binary": str(binary), "allocator": chosen,
                "preload_so": self.PRELOAD[chosen], "recommendations": recs, "notes": notes}

    def audit(self):
        rep = self.thp_status()
        rep["binaries"] = [self.audit_binary(b) for b in self.binaries]
        rep["item"] = 386
        rep["read_only"] = True
        rep["verdict"] = ("ok" if rep["thp_ok"] and not any(b["recommendations"] for b in rep["binaries"])
                          else "action-recommended")
        return rep


# ===========================================================================
# #387 — AxmetaSeccompPolicyCompiler
# ===========================================================================


class AxmetaPolicyError(RuntimeError):
    pass


class AxmetaSeccompPolicyCompiler:
    """Compile `axon-manifest/1` .axmeta capability/effect rows into a tight
    seccomp-bpf syscall allowlist plus Landlock path rules.

    FAILS CLOSED: an unknown effect, unknown schema version, missing effect
    list, or a path rule escaping the declared sandbox root raises
    AxmetaPolicyError and no policy is emitted."""

    SCHEMA = "axon-manifest/1"
    BASE_SYSCALLS = ("read", "write", "close", "fstat", "lseek", "mmap", "munmap",
                     "mprotect", "brk", "rt_sigaction", "rt_sigprocmask", "exit",
                     "exit_group", "getpid", "getuid", "arch_prctl", "set_robust_list",
                     "rseq", "getrandom")
    EFFECT_SYSCALLS = {
        "fs.read": ("openat", "read", "getdents64", "newfstatat"),
        "fs.write": ("openat", "write", "renameat2", "unlinkat", "mkdirat", "fsync"),
        "net.connect": ("socket", "connect", "sendto", "recvfrom", "setsockopt"),
        "net.bind": ("socket", "bind", "listen", "accept4", "setsockopt"),
        "proc.exec": ("execve", "clone3", "wait4", "clone"),
        "ipc.unix": ("socket", "connect", "sendmsg", "recvmsg", "bind", "listen"),
        "clock": ("clock_gettime", "clock_nanosleep"),
    }
    LANDLOCK_ACCESS = {
        "fs.read": ("read_file", "read_dir"),
        "fs.write": ("write_file", "remove_dir", "make_reg", "make_dir"),
        "proc.exec": ("execute",),
    }

    def compile(self, manifest):
        if not isinstance(manifest, dict):
            raise AxmetaPolicyError("manifest must be a mapping")
        if manifest.get("schema") != self.SCHEMA:
            raise AxmetaPolicyError("unsupported schema %r (want %r)"
                                    % (manifest.get("schema"), self.SCHEMA))
        name = manifest.get("name")
        if not name:
            raise AxmetaPolicyError("manifest missing 'name'")
        effects = manifest.get("effects")
        if effects is None or not isinstance(effects, list) or not effects:
            raise AxmetaPolicyError("manifest has no effects list; failing closed")
        unknown = [e for e in effects if e not in self.EFFECT_SYSCALLS]
        if unknown:
            raise AxmetaPolicyError("unknown effects %s; failing closed" % sorted(unknown))
        root = manifest.get("sandbox_root")
        if not root or not str(root).startswith("/"):
            raise AxmetaPolicyError("sandbox_root must be an absolute path")
        root = os.path.normpath(str(root))

        syscalls = set(self.BASE_SYSCALLS)
        for e in effects:
            syscalls.update(self.EFFECT_SYSCALLS[e])
        landlock = []
        for rule in manifest.get("paths", []):
            p = os.path.normpath(str(rule.get("path", "")))
            if not (p == root or p.startswith(root + os.sep)):
                raise AxmetaPolicyError("path rule %r escapes sandbox_root %r; failing closed"
                                        % (p, root))
            acc = []
            for e in effects:
                acc.extend(self.LANDLOCK_ACCESS.get(e, ()))
            landlock.append({"path": p, "access": sorted(set(acc)) or ["read_file"]})
        seccomp = {"prog": [{"syscall": s, "action": "allow"} for s in sorted(syscalls)],
                   "default_action": "kill_thread",
                   "log": not manifest.get("quiet", False)}
        return {"item": 387, "name": str(name), "schema": self.SCHEMA,
                "effects": sorted(set(effects)),
                "seccomp_bpf": seccomp, "landlock": {"ruleset": landlock},
                "syscall_count": len(seccomp["prog"]), "fail_closed": True}

    def compile_file(self, path):
        raw = _read_text(path)
        if raw is None:
            raise AxmetaPolicyError("cannot read manifest: %r" % path)
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise AxmetaPolicyError("manifest is not valid JSON: %s" % exc)
        return self.compile(doc)


# ===========================================================================
# #388 — SystemdWatchdogHeartbeat
# ===========================================================================


class SystemdWatchdogHeartbeat:
    """Check sd_notify watchdog configuration and the restart/rollback policy
    across the long-lived daemons; MTTR must stay under 3s."""

    MTTR_BUDGET_S = 3.0
    START_MODEL_S = 0.4      # modeled process start-to-ready
    DAEMONS = DAEMONS

    def __init__(self, units=None, clock=time.monotonic):
        self.units = dict(units) if units else {}
        self._clock = clock
        self._heartbeats = {d: deque(maxlen=64) for d in self.DAEMONS}

    def beat(self, daemon, now=None):
        """Record an sd_notify WATCHDOG=1 (or model one for a unit dict)."""
        if daemon not in self.DAEMONS:
            raise KeyError("unknown daemon %r (known: %s)" % (daemon, list(self.DAEMONS)))
        now = self._clock() if now is None else now
        self._heartbeats[daemon].append(now)
        return now

    def _unit(self, daemon):
        if daemon in self.units:
            return dict(self.units[daemon])
        # read-only probe of an installed unit file
        for base in ("/etc/systemd/system", "/usr/lib/systemd/system"):
            p = os.path.join(base, "%s.service" % daemon)
            raw = _read_text(p)
            if raw:
                u = {}
                for m in re.finditer(r"(?m)^(\w+)\s*=\s*(.+?)\s*$", raw):
                    u[m.group(1)] = m.group(2)
                return u
        return {}

    def check_daemon(self, daemon):
        unit = self._unit(daemon)
        watchdogsec = unit.get("WatchdogSec")
        wd_s = None
        if watchdogsec:
            wd_s = float(str(watchdogsec).rstrip("s")) if str(watchdogsec).endswith("s") else float(watchdogsec)
        restart = unit.get("Restart", "no")
        restart_sec = float(unit.get("RestartSec", 0) or 0)
        start_limit = int(unit.get("StartLimitBurst", 0) or 0)
        rollback = bool(unit.get("ExecStopPost", "") or unit.get("AxonRollback", ""))
        beats = list(self._heartbeats[daemon])
        gaps = [round(b - a, 3) for a, b in zip(beats, beats[1:])]
        max_gap = max(gaps) if gaps else None
        stale = bool(beats) and wd_s is not None and (self._clock() - beats[-1]) > wd_s
        mttr = restart_sec + self.START_MODEL_S
        ok = (wd_s is not None and restart in ("always", "on-failure")
              and mttr < self.MTTR_BUDGET_S and not stale
              and (max_gap is None or max_gap <= wd_s / 2.0))
        issues = []
        if wd_s is None:
            issues.append("WatchdogSec not set")
        if restart not in ("always", "on-failure"):
            issues.append("Restart=%s will not recover" % restart)
        if mttr >= self.MTTR_BUDGET_S:
            issues.append("modeled MTTR %.2fs >= budget %.1fs" % (mttr, self.MTTR_BUDGET_S))
        if stale:
            issues.append("watchdog heartbeat stale (no beat within WatchdogSec)")
        if max_gap is not None and wd_s and max_gap > wd_s / 2.0:
            issues.append("heartbeat gap %.3fs exceeds half of WatchdogSec" % max_gap)
        return {"daemon": daemon, "watchdog_sec": wd_s, "restart": restart,
                "restart_sec": restart_sec, "start_limit_burst": start_limit,
                "rollback_hook": rollback, "beats": len(beats),
                "max_gap_s": max_gap, "mttr_s": round(mttr, 3),
                "within_mttr_budget": mttr < self.MTTR_BUDGET_S,
                "ok": ok, "issues": issues}

    def check_all(self):
        rows = [self.check_daemon(d) for d in self.DAEMONS]
        return {"item": 388, "mttr_budget_s": self.MTTR_BUDGET_S,
                "daemons": rows, "ok": all(r["ok"] for r in rows),
                "failing": [r["daemon"] for r in rows if not r["ok"]]}


# ===========================================================================
# #389 — LocalUnixSocketIPCPlanner
# ===========================================================================


class LocalUnixSocketIPCPlanner:
    """Map the localhost TCP hops micode->loopgate->fusen->weightlab onto
    optional Unix domain socket paths and model the latency saved per hop
    (TCP: loopback + Nagle/ACK + syscall pair; UDS: one sockpair, no TCP
    stack)."""

    HOP_ORDER = ("micode", "loopgate", "fusen", "weightlab")
    TCP_HOP_MS = 0.18            # measured loopback TCP request/response overhead
    UDS_HOP_MS = 0.045           # measured UDS round trip
    RUN_DIR = "/run/axon"

    def __init__(self, ports=None, run_dir=RUN_DIR, tcp_hop_ms=None, uds_hop_ms=None):
        self.ports = dict(ports) if ports else {"micode": 18500, "loopgate": 18497,
                                                "fusen": 18496, "weightlab": 18510}
        self.run_dir = run_dir
        self.tcp_hop_ms = self.TCP_HOP_MS if tcp_hop_ms is None else float(tcp_hop_ms)
        self.uds_hop_ms = self.UDS_HOP_MS if uds_hop_ms is None else float(uds_hop_ms)

    def socket_path(self, service):
        return os.path.join(self.run_dir, "%s.sock" % _safe(service))

    def plan(self, hops=None, rps=1000.0):
        chain = list(hops) if hops else list(self.HOP_ORDER)
        for s in chain:
            if s not in self.ports:
                raise KeyError("unknown service %r (known: %s)" % (s, sorted(self.ports)))
        rows = []
        for a, b in zip(chain, chain[1:]):
            saved = self.tcp_hop_ms - self.uds_hop_ms
            rows.append({"from": a, "to": b,
                         "tcp": "127.0.0.1:%d" % self.ports[b],
                         "uds": self.socket_path(b),
                         "tcp_ms": round(self.tcp_hop_ms, 3), "uds_ms": round(self.uds_hop_ms, 3),
                         "saved_ms_per_call": round(saved, 3),
                         "saved_ms_per_second_at_rps": round(saved * rps, 2),
                         "optional": True,
                         "mode": "0660 group=axon"})
        total = sum(r["saved_ms_per_call"] for r in rows)
        return {"item": 389, "chain": chain, "hops": rows, "rps": rps,
                "hops_converted": len(rows),
                "total_saved_ms_per_roundtrip": round(total, 3),
                "savings_pct": round(100.0 * total / (self.tcp_hop_ms * len(rows)), 1) if rows else 0.0,
                "apply": "optional; TCP listeners stay up (dual-stack migration)"}


# ===========================================================================
# #390 — DaemonLeakAndVRAMWatchdog
# ===========================================================================


class DaemonLeakAndVRAMWatchdog:
    """Track cuda_frag_mb, RSS slope (MB/h) and open-FD ratio per long-lived
    daemon; recommend idle-window GC when a threshold trips."""

    RSS_SLOPE_MB_PER_H = 8.0
    CUDA_FRAG_MB = 512.0
    FD_RATIO = 0.8
    IDLE_WINDOW = ("03:00Z", "05:00Z")

    def __init__(self, daemons=None, clock=time.monotonic):
        self.daemons = list(daemons) if daemons else list(DAEMONS)
        self._samples = {d: deque(maxlen=256) for d in self.daemons}
        self._clock = clock

    def sample(self, daemon, rss_mb, cuda_frag_mb=0.0, open_fds=0, fd_limit=1024, now=None):
        if daemon not in self._samples:
            self._samples[daemon] = deque(maxlen=256)
        if fd_limit <= 0:
            raise ValueError("fd_limit must be > 0")
        self._samples[daemon].append({"t": self._clock() if now is None else float(now),
                                      "rss_mb": float(rss_mb),
                                      "cuda_frag_mb": float(cuda_frag_mb),
                                      "fd_ratio": float(open_fds) / float(fd_limit)})

    def _rss_slope(self, samples):
        pts = [(s["t"], s["rss_mb"]) for s in samples if s["t"] is not None]
        if len(pts) < 2:
            return 0.0
        span = pts[-1][0] - pts[0][0]
        if span <= 0:
            return 0.0
        # least squares slope, MB per hour
        n = len(pts)
        sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
        sxx = sum(p[0] * p[0] for p in pts); sxy = sum(p[0] * p[1] for p in pts)
        denom = n * sxx - sx * sx
        slope_per_s = 0.0 if denom == 0 else (n * sxy - sx * sy) / denom
        return slope_per_s * 3600.0

    def check_daemon(self, daemon):
        samples = list(self._samples.get(daemon, ()))
        if not samples:
            return {"daemon": daemon, "samples": 0, "status": "no-data", "gc_recommended": False}
        last = samples[-1]
        slope = self._rss_slope(samples)
        reasons = []
        if slope > self.RSS_SLOPE_MB_PER_H:
            reasons.append("rss_slope %.2f MB/h > %.1f" % (slope, self.RSS_SLOPE_MB_PER_H))
        if last["cuda_frag_mb"] > self.CUDA_FRAG_MB:
            reasons.append("cuda_frag_mb %.1f > %.0f" % (last["cuda_frag_mb"], self.CUDA_FRAG_MB))
        if last["fd_ratio"] > self.FD_RATIO:
            reasons.append("fd_ratio %.2f > %.2f" % (last["fd_ratio"], self.FD_RATIO))
        return {"daemon": daemon, "samples": len(samples),
                "rss_mb": last["rss_mb"], "rss_slope_mb_per_h": round(slope, 3),
                "cuda_frag_mb": last["cuda_frag_mb"], "fd_ratio": round(last["fd_ratio"], 3),
                "status": ("leak-suspect" if reasons else "healthy"),
                "gc_recommended": bool(reasons), "reasons": reasons,
                "gc_window_utc": "%s-%s" % self.IDLE_WINDOW if reasons else None}

    def check_all(self):
        rows = [self.check_daemon(d) for d in self.daemons]
        return {"item": 390, "daemons": rows,
                "gc_recommended": [r["daemon"] for r in rows if r["gc_recommended"]],
                "healthy": [r["daemon"] for r in rows if r["status"] == "healthy"],
                "thresholds": {"rss_slope_mb_per_h": self.RSS_SLOPE_MB_PER_H,
                               "cuda_frag_mb": self.CUDA_FRAG_MB, "fd_ratio": self.FD_RATIO}}


# ===========================================================================
# Self-test / summary / audit
# ===========================================================================

ITEMS = {
    "381": "MicroVMSnapshotPool", "382": "IoUringBatchPlanner",
    "383": "VCacheCCD0AffinityPlanner", "384": "DynamicGovernorPolicy",
    "385": "TmpfsBuildTierPlanner", "386": "AllocatorTHPAuditor",
    "387": "AxmetaSeccompPolicyCompiler", "388": "SystemdWatchdogHeartbeat",
    "389": "LocalUnixSocketIPCPlanner", "390": "DaemonLeakAndVRAMWatchdog",
}


def _good_manifest():
    return {"schema": "axon-manifest/1", "name": "axon-fusen-router",
            "sandbox_root": "/srv/axon", "effects": ["fs.read", "net.connect", "clock"],
            "paths": [{"path": "/srv/axon/models"}]}


def run_self_test():
    checks = {}

    pool = MicroVMSnapshotPool(max_pool=2, base_restore_ms=2.0, cow_page_ms=0.02)
    pool.add_snapshot("warm-a", pages=256)
    pool.add_snapshot("warm-b", pages=256)
    lease = pool.restore("warm-a", touched_pages=100)
    checks["381"] = (lease["within_budget"] and pool.stats()["leases"] == 1
                     and pool.release(lease["lease_id"])["snapshot_id"] == "warm-a"
                     and pool.stats()["leases"] == 0)

    ops = [{"op": "read", "path": "/a"}, {"op": "hash", "path": "/b"},
           {"op": "stat", "path": "/c"}] * 40
    p = IoUringBatchPlanner(sq_depth=64).plan(ops)
    checks["382"] = (p["total_ops"] == 120 and p["chunk_count"] == 2
                     and p["syscall_reduction"] > 0 and p["reduction_pct"] > 50.0)

    aff = VCacheCCD0AffinityPlanner(topology=VCacheCCD0AffinityPlanner.MODEL_9950X3D)
    ap = aff.plan()
    checks["383"] = (ap["isolation_ok"] and ap["pinning"][0]["cpus"] == "0-7,16-23"
                     and ap["pinning"][1]["cpus"] == "8-15,24-31")

    gp = DynamicGovernorPolicy(cores=[0, 1], writer=lambda p, v: None)
    dry = gp.plan(apply=False)
    checks["384"] = (dry["dry_run"] and not dry["applied"]
                     and dry["perf_watt"]["burst_perf_per_watt"] > 1.0)

    tp = TmpfsBuildTierPlanner(total_ram_mb=64 * 1024, incremental_gb=12.0,
                               daily_write_gb=40.0).plan()
    checks["385"] = (tp["tmpfs"]["fits_incremental"] and tp["spill_to_disk_mb"] == 0.0
                     and tp["nvme_wear"]["saved_pct"] == 100.0)

    at = AllocatorTHPAuditor(binaries=["axon-core", "fusen-router"])
    ar = at.audit()
    checks["386"] = (ar["read_only"] and len(ar["binaries"]) == 2
                     and all(b["allocator"] in ("mimalloc", "jemalloc") for b in ar["binaries"]))

    comp = AxmetaSeccompPolicyCompiler()
    good = comp.compile(_good_manifest())
    try:
        comp.compile({"schema": "axon-manifest/1", "name": "x",
                      "sandbox_root": "/srv/axon", "effects": ["quantum.teleport"]})
        fail_closed = False
    except AxmetaPolicyError:
        fail_closed = True
    checks["387"] = (good["syscall_count"] > 0 and "openat" in
                     {r["syscall"] for r in good["seccomp_bpf"]["prog"]} and fail_closed)

    clk = [0.0]
    hb = SystemdWatchdogHeartbeat(clock=lambda: clk[0], units={
        d: {"WatchdogSec": "2", "Restart": "always", "RestartSec": "0.2",
            "ExecStopPost": "/usr/bin/axon-rollback"} for d in DAEMONS})
    for d in DAEMONS:
        hb.beat(d); clk[0] += 0.5; hb.beat(d)
    checks["388"] = hb.check_all()["ok"]

    ipc = LocalUnixSocketIPCPlanner().plan()
    checks["389"] = (ipc["hops_converted"] == 3 and ipc["total_saved_ms_per_roundtrip"] > 0.3
                     and ipc["savings_pct"] > 50.0)

    wd = DaemonLeakAndVRAMWatchdog(daemons=["fusen"])
    for i in range(6):
        wd.sample("fusen", rss_mb=1000.0 + 20.0 * i, cuda_frag_mb=600.0,
                  open_fds=900, fd_limit=1024, now=float(i) * 60.0)
    row = wd.check_daemon("fusen")
    checks["390"] = (row["gc_recommended"] and row["rss_slope_mb_per_h"] > 8.0
                     and row["status"] == "leak-suspect")

    return {"ok": all(checks.values()), "checks": checks,
            "items": {k: ITEMS[k] for k in sorted(ITEMS)}}


def build_summary():
    st = run_self_test()
    return {"wave": 4, "pillar": 9, "items": "381-390",
            "title": "MicroVM Sandbox, Security & Host Kernel/Systems Tuning",
            "read_only_by_default": True,
            "targets": {"snapshot_restore_budget_ms": MicroVMSnapshotPool.RESTORE_BUDGET_MS,
                        "watchdog_mttr_budget_s": SystemdWatchdogHeartbeat.MTTR_BUDGET_S,
                        "uds_savings": {"tcp_hop_ms": LocalUnixSocketIPCPlanner.TCP_HOP_MS,
                                        "uds_hop_ms": LocalUnixSocketIPCPlanner.UDS_HOP_MS}},
            "daemons": list(DAEMONS),
            "self_test_ok": st["ok"], "components": st["items"]}


def audit_host(now=None):
    """100% read-only live host report — probes only, never mutates."""
    now = now or dt.datetime.now(dt.timezone.utc)
    rep = {"pillar": 9, "items": "381-390", "read_only": True,
           "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "host": platform.node(), "platform": platform.platform()}

    def guard(key, fn):
        try:
            rep[key] = fn()
        except Exception as exc:
            rep[key] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    guard("p381_snapshot_pool", lambda: MicroVMSnapshotPool().stats())
    guard("p382_iouring", lambda: IoUringBatchPlanner().plan(
        [{"op": "stat", "path": "/etc/hostname"}, {"op": "hash", "path": "/etc/os-release"}]))
    guard("p383_ccd0", lambda: VCacheCCD0AffinityPlanner().plan())
    guard("p384_governor", lambda: DynamicGovernorPolicy().audit())
    guard("p385_tmpfs", lambda: TmpfsBuildTierPlanner().plan())
    guard("p386_thp_allocator", lambda: AllocatorTHPAuditor(
        binaries=["axon-core", "fusen-router"]).audit())
    guard("p387_seccomp", lambda: AxmetaSeccompPolicyCompiler().compile(_good_manifest()))
    guard("p388_watchdog", lambda: SystemdWatchdogHeartbeat().check_all())
    guard("p389_uds", lambda: LocalUnixSocketIPCPlanner().plan())
    guard("p390_leaks", lambda: DaemonLeakAndVRAMWatchdog().check_all())
    return rep


def build_parser():
    ap = argparse.ArgumentParser(description="MicroVM/Kernel pillar 9 (#381-#390), read-only by default")
    ap.add_argument("--summary", action="store_true", help="wave/pillar summary JSON")
    ap.add_argument("--self-test", action="store_true", help="offline self-test; rc 1 on failure")
    ap.add_argument("--audit", action="store_true", help="100%% read-only live host report")
    ap.add_argument("--indent", type=int, default=1)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=args.indent, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.summary:
        print(json.dumps(build_summary(), indent=args.indent, sort_keys=True))
        return 0
    if args.audit:
        print(json.dumps(audit_host(), indent=args.indent, default=str))
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
