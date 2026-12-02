#!/usr/bin/env python3
"""#271-#280 — Pillar 8: Host Systems Tuning for the Inkling dev box.

Pure-stdlib, import-safe, READ-ONLY by default. Nothing here writes a live
sysctl, installs a systemd unit, mutates a live DB, or deletes a file unless
the caller passes an explicit apply/clobber flag.

  #271 NumaCpuIsolationPlanner        CPUAffinity=/isolcpus plan from /sys NUMA + GPU PCIe affinity
  #272 InteractivePriorityDropInGenerator  Nice/IO drop-ins so `cargo build` never starves inference
  #273 PcieAspmPersistenceAuditor      pcie_aspm policy + nvidia-smi persistence/clocks, safe remediation
  #274 TcpWanSysctlProfile             generate/audit /etc/sysctl.d/99-axon-lowlatency.conf vs /proc/sys/net
  #275 NvmeShardPrefaulter             posix_fadvise(WILLNEED) pre-fault for shards + WeightLab caches
  #276 ZramMlockAdvisor                 meminfo/swap audit, LimitMEMLOCK + zram sizing plan
  #277 ThpAndAllocatorAuditor           THP=madvise check + Cargo.toml jemalloc/mimalloc scan
  #278 SqliteWalMmapTuner               WAL + mmap_size=268435456 + synchronous=NORMAL (dry_run default)
  #279 WeeklyDiskHygieneCleaner         target/, orphan worktrees, stale logs; dry_run default
  #280 OffPeakTouScheduler              off-peak kWh windows for GPU 0/1/5090 sweeps, evo blackout

CLI: python3 tools/forge_inkling_eval/systems_tuning_p271_280.py --audit
       -> 100% read-only live host report as JSON.
"""

from __future__ import annotations

import argparse
import datetime as dt
import errno
import glob
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import time

IS_LINUX = platform.system() == "Linux"
SYS = "/sys"
PROC = "/proc"

SERVICES = ("cered", "axon-fusen-router", "loopgate")
NVIDIA_VENDOR = "0x10de"


# --------------------------------------------------------------------------
# Read-only helpers (never raise on missing sysfs/procfs paths)
# --------------------------------------------------------------------------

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


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _run(cmd, timeout=10.0):
    """Run a command read-only; return (rc, stdout, stderr), never raising."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", "%s: %s" % (type(exc).__name__, exc)


def _parse_bracketed(raw):
    """`always [madvise] never` -> ('madvise', ['always','madvise','never'])."""
    if not raw:
        return None, []
    opts = re.findall(r"\[?(\w+)\]?", raw)
    active = re.search(r"\[(\w+)\]", raw)
    return (active.group(1) if active else None), opts


def _human_gb(nbytes):
    return round(float(nbytes) / (1024.0 ** 3), 3)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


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
    """{0,1,2,5} -> `0-2,5` (systemd CPUAffinity= / isolcpus= syntax)."""
    nums = sorted(set(int(c) for c in cpus))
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


# --------------------------------------------------------------------------
# #271 — NUMA / CPU isolation planner
# --------------------------------------------------------------------------

class NumaCpuIsolationPlanner:
    """Recommend dedicated *physical* cores for the latency-critical daemons
    from /sys/devices/system/node plus GPU PCIe NUMA affinity."""

    DEFAULT_SERVICES = SERVICES
    # Request-path daemons get the cores nearest the GPU first.
    WEIGHTS = {"axon-fusen-router": 3, "cered": 2, "loopgate": 1}

    def __init__(self, sys_root=SYS, services=None, cores_per_service=None,
                 gpu_devices=None):
        self.sys_root = sys_root
        self.services = tuple(services or self.DEFAULT_SERVICES)
        self.cores_per_service = cores_per_service
        self._gpu_devices = gpu_devices  # test seam: [{bdf,numa_node,...}]

    # -- topology ----------------------------------------------------------
    def nodes(self):
        out = []
        pattern = os.path.join(self.sys_root, "devices/system/node/node*")
        for node_dir in sorted(glob.glob(pattern), key=self._node_key):
            node = self._node_key(node_dir)
            if node is None:
                continue
            cpus = parse_cpu_list(_read_text(os.path.join(node_dir, "cpulist"), ""))
            cores = sorted({c for c in (self._core_id(c) for c in cpus) if c is not None})
            out.append({
                "node": node,
                "cpus": sorted(cpus),
                "core_ids": cores,
                "physical_cores": len(cores),
                "mem_total_mb": self._node_mem_mb(node_dir),
                "distance": self._parse_distance(_read_text(os.path.join(node_dir, "distance"), "")),
            })
        return out

    @staticmethod
    def _node_key(path):
        m = re.search(r"node(\d+)$", path)
        return int(m.group(1)) if m else None

    @staticmethod
    def _node_mem_mb(node_dir):
        raw = _read_text(os.path.join(node_dir, "meminfo"), "")
        m = re.search(r"MemTotal:\s+(\d+)\s+kB", raw or "")
        return int(m.group(1)) // 1024 if m else 0

    @staticmethod
    def _parse_distance(raw):
        try:
            return [int(t) for t in (raw or "").split()]
        except ValueError:
            return []

    def _core_id(self, cpu):
        base = os.path.join(self.sys_root, "devices/system/cpu/cpu%d" % cpu)
        val = _read_int(os.path.join(base, "topology/core_id"))
        return cpu if val is None else val

    def topology(self):
        """{physical_core_id: [sibling cpus]} — one entry per physical core."""
        topo = {}
        pattern = os.path.join(self.sys_root, "devices/system/cpu/cpu[0-9]*")
        for cpu_dir in glob.glob(pattern):
            m = re.search(r"cpu(\d+)$", cpu_dir)
            if not m:
                continue
            cpu = int(m.group(1))
            sibs = parse_cpu_list(_read_text(
                os.path.join(cpu_dir, "topology/thread_siblings_list"))) or {cpu}
            core = _read_int(os.path.join(cpu_dir, "topology/core_id"))
            topo.setdefault(cpu if core is None else core, set()).update(sibs)
        return {c: sorted(v) for c, v in sorted(topo.items())}

    # -- GPU PCIe affinity -------------------------------------------------
    def gpu_affinity(self):
        """NVIDIA PCIe functions with NUMA node + local CPU mask.

        Prefers /sys/bus/pci/devices (present on every kernel); falls back to
        the node-scoped `.../node/nodeN/devices/pci*` tree when it exists.
        """
        if self._gpu_devices is not None:
            return [dict(g) for g in self._gpu_devices]
        found = {}
        for base in (os.path.join(self.sys_root, "bus/pci/devices"),):
            for dev_dir in sorted(glob.glob(os.path.join(base, "*"))):
                rec = self._pci_record(dev_dir)
                if rec:
                    found[rec["bdf"]] = rec
        for node_dir in sorted(glob.glob(os.path.join(self.sys_root, "devices/system/node/node*/devices/pci*"))):
            for dev_dir in sorted(glob.glob(os.path.join(node_dir, "*"))):
                rec = self._pci_record(dev_dir)
                if rec:
                    rec["numa_node"] = NumaCpuIsolationPlanner._node_key(
                        os.path.dirname(node_dir))
                    found[rec["bdf"]] = rec
        return [found[k] for k in sorted(found)]

    def _pci_record(self, dev_dir):
        vendor = (_read_text(os.path.join(dev_dir, "vendor"), "") or "").strip()
        if vendor.lower() != NVIDIA_VENDOR:
            return None
        bdf = os.path.basename(dev_dir)
        numa = _read_int(os.path.join(dev_dir, "numa_node"))
        if numa is not None and numa < 0:
            numa = None  # kernel reports -1 == "no preference / single node"
        mask = _read_text(os.path.join(dev_dir, "local_cpulist"), "")
        return {
            "bdf": bdf,
            "vendor": vendor,
            "device": (_read_text(os.path.join(dev_dir, "device"), "") or "").strip(),
            "class": (_read_text(os.path.join(dev_dir, "class"), "") or "").strip(),
            "numa_node": numa,
            "local_cpulist": (mask or "").strip(),
            "local_cpus": sorted(parse_cpu_list(mask)),
            "max_link_speed": (_read_text(os.path.join(dev_dir, "current_link_speed"), "") or "").strip(),
            "max_link_width": (_read_text(os.path.join(dev_dir, "current_link_width"), "") or "").strip(),
        }

    def _gpu_nodes(self, gpus):
        nodes = {g["numa_node"] for g in gpus if g.get("numa_node") is not None}
        return sorted(nodes)

    # -- plan --------------------------------------------------------------
    def plan(self):
        nodes = self.nodes()
        topo = self.topology()
        gpus = self.gpu_affinity()
        gpu_nodes = self._gpu_nodes(gpus)

        # Prefer physical cores on the GPU-adjacent node; then everything else.
        ordered_cores = []
        for node in nodes:
            if gpu_nodes and node["node"] in gpu_nodes:
                ordered_cores.extend(node["core_ids"])
        for node in nodes:
            if not gpu_nodes or node["node"] not in gpu_nodes:
                ordered_cores.extend(node["core_ids"])
        for core in sorted(topo):
            if core not in ordered_cores:
                ordered_cores.append(core)

        total_cores = len(ordered_cores)
        per = self.cores_per_service
        if per is None:
            # Leave >= 25% of physical cores for the OS / build jobs.
            per = max(1, int(total_cores * 0.75 // max(1, len(self.services)))) if total_cores else 1

        pool = list(ordered_cores)
        allocations, isolated = {}, []
        for svc in sorted(self.services, key=lambda s: -self.WEIGHTS.get(s, 0)):
            take = pool[:per]
            pool = pool[per:]
            cpus = sorted({c for core in take for c in topo.get(core, [core])})
            allocations[svc] = {
                "service": svc,
                "weight": self.WEIGHTS.get(svc, 0),
                "physical_cores": take,
                "cpus": cpus,
                "cpu_affinity": format_cpu_list(cpus),
                "isolated": bool(take),
            }
            isolated.extend(take)

        iso_cpus = sorted({c for core in isolated for c in topo.get(core, [core])})
        return {
            "pillar": 8, "item": 271, "component": "numa_cpu_isolation",
            "read_only": True,
            "numa_nodes": nodes,
            "physical_core_count": total_cores,
            "logical_cpu_count": sum(len(v) for v in topo.values()),
            "gpus": gpus,
            "gpu_numa_nodes": gpu_nodes,
            "cores_per_service": per,
            "allocations": allocations,
            "isolated_physical_cores": isolated,
            "isolated_cpus": iso_cpus,
            "isolcpus": format_cpu_list(iso_cpus),
            "systemd_drops": {
                svc: "CPUAffinity=%s" % a["cpu_affinity"]
                for svc, a in allocations.items() if a["cpu_affinity"]
            },
            "kernel_cmdline": ("isolcpus=%s,irqaffinity=%s"
                               % (format_cpu_list(iso_cpus), format_cpu_list(iso_cpus))
                               if iso_cpus else ""),
            "notes": self._notes(nodes, gpus, gpu_nodes, total_cores, per),
        }

    @staticmethod
    def _notes(nodes, gpus, gpu_nodes, total_cores, per):
        notes = []
        if not nodes:
            notes.append("no /sys/devices/system/node/node* visible; plan is synthetic")
        if gpus and not gpu_nodes:
            notes.append("GPU numa_node reported -1 (single-node or BIOS opt-out): "
                         "affinity falls back to whole-socket cores")
        if total_cores and per * 3 > total_cores:
            notes.append("requested allocation exceeds available physical cores; "
                         "reduce cores_per_service")
        notes.append("isolcpus requires a kernel cmdline change + reboot; apply manually")
        return notes

    def render(self):
        p = self.plan()
        lines = ["# 271 NUMA / CPU isolation plan (read-only recommendation)",
                 "# physical cores: %d  gpus: %d  gpu numa nodes: %s"
                 % (p["physical_core_count"], len(p["gpus"]), p["gpu_numa_nodes"] or "unknown")]
        for svc, a in p["allocations"].items():
            lines.append("[Service: %s]" % svc)
            lines.append("CPUAffinity=%s" % a["cpu_affinity"])
            lines.append("")
        if p["kernel_cmdline"]:
            lines.append("# kernel cmdline: %s" % p["kernel_cmdline"])
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# #272 — Interactive priority drop-in generator
# --------------------------------------------------------------------------

INTERACTIVE_SERVICES = ("axon-fusen-router", "axon-forge-warm-weightlab", "cere-inkling-dev")
BUILD_SERVICES = ("axon-forge-build", "cargo-build", "cere-inkling-dev")


class InteractivePriorityDropInGenerator:
    """Emit systemd drop-ins so interactive/inference services outrank
    `cargo build`, which must never starve live inference.

    Inference services: Nice=-10, IOSchedulingClass=best-effort,
    IOSchedulingPriority=0, optional CPUSchedulingPolicy=fifo.
    Build services (the inverse): Nice=10, IOSchedulingClass=idle.
    """

    HEADER = "# 272 axon interactive priority drop-in (generated; pillar 8)"

    def __init__(self, services=None, nice=-10, io_class="best-effort",
                 io_priority=0, fifo=False, fifo_priority=1,
                 build_nice=10, build_io_class="idle", build_io_priority=7):
        self.services = tuple(services or INTERACTIVE_SERVICES)
        self.nice = int(nice)
        self.io_class = io_class
        self.io_priority = int(io_priority)
        self.fifo = bool(fifo)
        self.fifo_priority = int(fifo_priority)
        self.build_nice = int(build_nice)
        self.build_io_class = build_io_class
        self.build_io_priority = int(build_io_priority)

    def snippet(self, service):
        lines = [self.HEADER, "[Service]"]
        if service in BUILD_SERVICES:
            lines += ["Nice=%d" % self.build_nice,
                      "IOSchedulingClass=%s" % self.build_io_class,
                      "IOSchedulingPriority=%d" % self.build_io_priority]
        else:
            lines += ["Nice=%d" % self.nice,
                      "IOSchedulingClass=%s" % self.io_class,
                      "IOSchedulingPriority=%d" % self.io_priority]
            if self.fifo:
                lines += ["CPUSchedulingPolicy=fifo",
                          "CPUSchedulingPriority=%d" % self.fifo_priority]
        return "\n".join(lines) + "\n"

    def path_for(self, service, unit_dir="/etc/systemd/system"):
        return os.path.join(unit_dir, "%s.service.d" % service, "30-axon-priority.conf")

    def generate(self, apply=False, unit_dir="/etc/systemd/system"):
        """Return the snippets; write them only when apply=True."""
        out = []
        for svc in list(self.services) + list(BUILD_SERVICES):
            path = self.path_for(svc, unit_dir)
            text = self.snippet(svc)
            entry = {"service": svc, "path": path, "snippet": text,
                     "written": False, "build_side": svc in BUILD_SERVICES}
            if apply:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _write_text(path, text)
                entry["written"] = True
            out.append(entry)
        return {"pillar": 8, "item": 272, "component": "interactive_priority_dropins",
                "apply": bool(apply), "dropins": out,
                "reload_hint": "systemctl daemon-reload && systemctl restart <unit>",
                "notes": ["CPUSchedulingPolicy=fifo needs CAP_SYS_NICE / LimitRTPRIO",
                          "build side is the inverse profile: cargo build must stay below inference"]}

    def audit(self):
        """Read-only: report current Nice/IO class of running services."""
        rows = []
        for svc in list(self.services) + list(BUILD_SERVICES):
            rc, out, _ = _run(["systemctl", "show", svc, "-p", "Nice",
                               "-p", "IOSchedulingClass", "-p", "CPUSchedulingPolicy",
                               "-p", "ActiveState"])
            props = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
            rows.append({"service": svc, "available": rc == 0 and bool(out.strip()),
                         "nice": props.get("Nice"), "io_class": props.get("IOSchedulingClass"),
                         "cpu_policy": props.get("CPUSchedulingPolicy"),
                         "active": props.get("ActiveState")})
        return {"pillar": 8, "item": 272, "component": "interactive_priority_audit",
                "read_only": True, "services": rows}


# --------------------------------------------------------------------------
# #273 — PCIe ASPM / persistence auditor
# --------------------------------------------------------------------------

class PcieAspmPersistenceAuditor:
    """Read-only audit of PCIe ASPM policy and NVIDIA persistence/clock state,
    emitting remediation *commands* only (never executing them)."""

    ASPM_POLICY_PATH = "/sys/module/pcie_aspm/parameters/policy"
    GOOD_ASPM = ("default", "performance")

    def __init__(self, sys_root=SYS, nvidia_smi="nvidia-smi", runner=None):
        self.sys_root = sys_root
        self.nvidia_smi = nvidia_smi
        self._runner = runner  # test seam: fn(cmd) -> (rc, out, err)

    def _exec(self, cmd):
        return self._runner(cmd) if self._runner else _run(cmd)

    def aspm(self):
        path = os.path.join(self.sys_root, "module/pcie_aspm/parameters/policy")
        raw = _read_text(path)
        active, opts = _parse_bracketed(raw)
        return {
            "path": path, "available": raw is not None,
            "policy": active, "options": opts,
            "ok": active in self.GOOD_ASPM if active else raw is None,
            "cmdline_hint": "pcie_aspm=off" if active and active not in self.GOOD_ASPM else "",
        }

    def persistence(self):
        rc, out, _ = self._exec([
            self.nvidia_smi,
            "--query-gpu=index,name,pci.bus_id,persistence_mode,"
            "clocks.current.sm,clocks.max.sm,pstate,clocks_event_reasons.active",
            "--format=csv,noheader,nounits"])
        gpus = []
        if rc == 0:
            for line in out.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) < 7:
                    continue
                gpus.append({
                    "index": f[0], "name": f[1], "pci_bus_id": f[2],
                    "persistence_mode": f[3],
                    "sm_clock_mhz": self._num(f[4]), "sm_clock_max_mhz": self._num(f[5]),
                    "pstate": f[6], "clock_throttle_reasons": f[7] if len(f) > 7 else "",
                })
        return {"available": rc == 0 and bool(gpus), "gpus": gpus,
                "error": None if rc == 0 else "nvidia-smi unavailable"}

    @staticmethod
    def _num(tok):
        m = re.search(r"-?\d+", tok or "")
        return int(m.group(0)) if m else None

    def audit(self):
        aspm, per = self.aspm(), self.persistence()
        remediation, findings = [], []
        if aspm["available"] and not aspm["ok"]:
            findings.append("ASPM policy %r can add PCIe wake latency" % aspm["policy"])
            remediation.append("echo %s | sudo tee %s"
                               % (self.GOOD_ASPM[0], aspm["path"]))
            remediation.append("# persistent: add pcie_aspm=off to GRUB_CMDLINE_LINUX_DEFAULT")
        for g in per["gpus"]:
            if str(g["persistence_mode"]).lower() not in ("enabled",):
                findings.append("GPU %s persistence_mode=%s" % (g["index"], g["persistence_mode"]))
                remediation.append("sudo nvidia-smi -pm 1 -i %s" % g["index"])
            cur, mx = g["sm_clock_mhz"], g["sm_clock_max_mhz"]
            if cur is not None and mx and cur < mx:
                findings.append("GPU %s SM clock %s/%s MHz (pstate %s): idle downclock"
                                % (g["index"], cur, mx, g["pstate"]))
                remediation.append("sudo nvidia-smi -lgc %d,%d -i %s" % (mx, mx, g["index"]))
        return {"pillar": 8, "item": 273, "component": "pcie_aspm_persistence",
                "read_only": True, "aspm": aspm, "nvidia": per,
                "findings": findings, "remediation_commands": remediation,
                "ok": not findings}


# --------------------------------------------------------------------------
# #274 — TCP WAN low-latency sysctl profile
# --------------------------------------------------------------------------

class TcpWanSysctlProfile:
    """Generate and audit /etc/sysctl.d/99-axon-lowlatency.conf against live
    /proc/sys values. Writing requires apply=True."""

    PATH = "/etc/sysctl.d/99-axon-lowlatency.conf"
    DEFAULTS = {
        "net.ipv4.tcp_congestion_control": "bbr",
        "net.core.default_qdisc": "fq",
        "net.ipv4.tcp_low_latency": 1,
        "net.core.busy_poll": 50,
        "net.core.busy_read": 50,
        "net.core.rmem_max": 16 * 1024 * 1024,
        "net.core.wmem_max": 16 * 1024 * 1024,
        "net.ipv4.tcp_rmem": "4096 131072 16777216",
        "net.ipv4.tcp_wmem": "4096 131072 16777216",
        "net.ipv4.tcp_mtu_probing": 1,
    }

    def __init__(self, proc_root=PROC, values=None):
        self.proc_root = proc_root
        self.values = dict(self.DEFAULTS)
        if values:
            self.values.update(values)

    @staticmethod
    def proc_path(key):
        return os.path.join("/proc/sys", key.replace(".", "/"))

    def live(self):
        """Read-only snapshot of every key in the profile."""
        out = {}
        for key in self.values:
            path = self.proc_path(key)
            raw = _read_text(path)
            out[key] = {"path": path, "live": raw.strip() if raw else None,
                        "present": raw is not None}
        return out

    def render(self):
        lines = ["# 274 axon low-latency WAN profile (generated; pillar 8)",
                 "# apply: sudo sysctl --system"]
        for key, val in self.values.items():
            lines.append("%s = %s" % (key, val))
        return "\n".join(lines) + "\n"

    def audit(self):
        live = self.live()
        rows, drift = [], []
        for key, want in self.values.items():
            got = live[key]["live"]
            ok = got is not None and str(got).split()[0] == str(want).split()[0]
            rows.append({"key": key, "want": want, "live": got,
                         "present": live[key]["present"], "ok": ok})
            if not ok:
                drift.append(key)
        return {"pillar": 8, "item": 274, "component": "tcp_wan_sysctl",
                "read_only": True, "path": self.PATH, "rows": rows,
                "drift": drift, "ok": not drift,
                "remediation": ["sudo sysctl --system"] if drift else []}

    def generate(self, path=None, apply=False):
        target = path or self.PATH
        text = self.render()
        entry = {"path": target, "content": text, "written": False}
        if apply:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            _write_text(target, text)
            entry["written"] = True
        entry["audit"] = self.audit()
        return entry


# --------------------------------------------------------------------------
# #275 — NVMe shard / WeightLab pre-faulter
# --------------------------------------------------------------------------

POSIX_FADV_NORMAL = 0
POSIX_FADV_SEQUENTIAL = 2
POSIX_FADV_WILLNEED = 3
POSIX_FADV_DONTNEED = 4

SHARD_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".ckpt", ".onnx")


class NvmeShardPrefaulter:
    """posix_fadvise(POSIX_FADV_WILLNEED) pre-faulting for model shards and
    WeightLab caches, with throughput telemetry. Degrades gracefully on
    non-Linux / libc-less hosts (advice is skipped, never fatal)."""
    def __init__(self, fadvise=None):
        # test seam: fn(fd, offset, length, advice); raises OSError on failure
        self._fadvise = fadvise

    @property
    def libc(self):
        """The fadvise callable, or None where unsupported (non-Linux)."""
        if self._fadvise is not None:
            return self._fadvise
        return getattr(os, "posix_fadvise", None)

        return self._libc or None

    @staticmethod
    def discover(paths, suffixes=SHARD_SUFFIXES, max_bytes=None):
        """Expand dirs/globs into candidate shard files, largest first."""
        files = []
        for p in paths or []:
            if os.path.isdir(p):
                for root, _dirs, names in os.walk(p):
                    for n in names:
                        if n.endswith(tuple(suffixes)):
                            files.append(os.path.join(root, n))
            elif os.path.isfile(p):
                files.append(p)
            else:
                files.extend(glob.glob(p))
        uniq, seen = [], set()
        for f in files:
            rp = os.path.realpath(f)
            if rp in seen:
                continue
            seen.add(rp)
            try:
                uniq.append((rp, os.path.getsize(rp)))
            except OSError:
                continue
        uniq.sort(key=lambda t: -t[1])
        if max_bytes:
            trimmed, acc = [], 0
            for path, size in uniq:
                trimmed.append((path, size))
                acc += size
                if acc >= max_bytes:
                    break
            return trimmed
        return uniq

    def prefault(self, path, advice=POSIX_FADV_WILLNEED, chunk=64 * 1024 * 1024):
        """Advise one file; return telemetry dict. Never raises on I/O error."""
        t0 = time.monotonic()
        rec = {"path": path, "size_bytes": 0, "advised_bytes": 0, "ok": False,
               "advice": advice, "method": None, "error": None}
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            rec["error"] = "%s: %s" % (type(exc).__name__, exc.strerror)
            rec["elapsed_ms"] = round((time.monotonic() - t0) * 1000, 3)
            return rec
        rec["size_bytes"] = size
        fn = self.libc
        if fn is None:
            # Fallback: sequential read touches the page cache like WILLNEED.
            try:
                with open(path, "rb") as fh:
                    while True:
                        buf = fh.read(chunk)
                        if not buf:
                            break
                rec["advised_bytes"] = size
                rec["ok"] = True
                rec["method"] = "sequential_read_fallback"
            except OSError as exc:
                rec["error"] = "%s: %s" % (type(exc).__name__, exc.strerror)
        else:
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError as exc:
                rec["error"] = "open: %s" % exc.strerror
                rec["elapsed_ms"] = round((time.monotonic() - t0) * 1000, 3)
                return rec
            try:
                off, total, failed = 0, 0, None
                while off < size:
                    n = min(chunk, size - off)
                    try:
                        fn(fd, off, n, advice)
                    except OSError as exc:
                        failed = errno.errorcode.get(exc.errno, exc.errno)
                        break
                    off += n
                    total += n
                rec["advised_bytes"] = total
                rec["ok"] = failed is None
                rec["method"] = "posix_fadvise"
                if failed is not None:
                    rec["error"] = "posix_fadvise=%s" % failed
            finally:
                os.close(fd)
        el = max(time.monotonic() - t0, 1e-9)
        rec["elapsed_ms"] = round(el * 1000, 3)
        rec["throughput_gib_s"] = round((rec["advised_bytes"] / (1024.0 ** 3)) / el, 3)
        return rec

    def run(self, paths, suffixes=SHARD_SUFFIXES, max_bytes=None,
            advice=POSIX_FADV_WILLNEED):
        files = self.discover(paths, suffixes, max_bytes)
        recs = [self.prefault(p, advice=advice) for p, _s in files]
        total = sum(r["advised_bytes"] for r in recs)
        el = sum(r.get("elapsed_ms", 0.0) for r in recs) / 1000.0
        return {"pillar": 8, "item": 275, "component": "nvme_shard_prefault",
                "posix_fadvise_available": self.libc is not None,
                "files": recs, "file_count": len(recs),
                "total_bytes": total, "total_gb": _human_gb(total),
                "elapsed_s": round(el, 3),
                "aggregate_gib_s": round((total / (1024.0 ** 3)) / max(el, 1e-9), 3),
                "failures": [r["path"] for r in recs if not r["ok"]]}


# --------------------------------------------------------------------------
# #276 — zram / memlock advisor
# --------------------------------------------------------------------------

class ZramMlockAdvisor:
    """Audit /proc/meminfo + swap/zram state and produce a safe
    LimitMEMLOCK=infinity + zram sizing plan so page-cache reclaim never pages
    out cered / warm-weightlab."""

    WATCHED = ("cered", "axon-forge-warm-weightlab")
    MB = 1024 ** 2

    def __init__(self, proc_root=PROC, sys_root=SYS, mem_total_mb=None,
                 swap_total_mb=None, swap_used_mb=None, locked_kb=None):
        self.proc_root = proc_root
        self.sys_root = sys_root
        self._override = {"MemTotal": mem_total_mb, "SwapTotal": swap_total_mb,
                          "SwapFree": None, "Mlocked": None}
        self._swap_override = (swap_total_mb, swap_used_mb)
        self._locked_override = locked_kb

    def meminfo(self):
        want = ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree",
                "Mlocked", "Dirty", "Writeback", "SwapCached")
        info = {}
        raw = _read_text(os.path.join(self.proc_root, "meminfo"), "") or ""
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in want:
                try:
                    info[parts[0].rstrip(":")] = int(parts[1])
                except ValueError:
                    pass
        for key, val in (("MemTotal", self._override["MemTotal"]),
                         ("SwapTotal", self._override["SwapTotal"])):
            if val is not None:
                info[key] = int(val) * 1024
        if self._locked_override is not None:
            info["Mlocked"] = int(self._locked_override)
        return info

    def zram_devices(self):
        out = []
        for blk in sorted(glob.glob(os.path.join(self.sys_root, "block/zram*"))):
            name = os.path.basename(blk)
            raw = _read_text(os.path.join(blk, "disksize"), "")
            out.append({"name": name, "disksize_bytes": _read_int(os.path.join(blk, "disksize"), 0),
                        "disksize_gb": _human_gb(int(raw) if raw else 0),
                        "compacted_data_bytes": _read_int(os.path.join(blk, "mm_stat"), 0)})
        return out

    def swap_devices(self):
        rows = []
        raw = _read_text(os.path.join(self.proc_root, "swaps"), "") or ""
        for line in raw.splitlines()[1:]:
            f = line.split()
            if len(f) >= 5:
                rows.append({"filename": f[0], "type": f[1],
                             "size_mb": int(f[2]) // 1024, "used_mb": int(f[3]) // 1024,
                             "priority": int(f[4]), "is_zram": "zram" in f[0]})
        if self._swap_override[0] is not None:
            rows.append({"filename": "/override", "type": "partition",
                         "size_mb": self._swap_override[0], "used_mb": self._swap_override[1],
                         "priority": -1, "is_zram": False})
        return rows

    def audit(self):
        info, zram, swaps = self.meminfo(), self.zram_devices(), self.swap_devices()
        mem_mb = info.get("MemTotal", 0) // 1024
        swap_mb = sum(s["size_mb"] for s in swaps)
        used_mb = sum(s["used_mb"] for s in swaps)
        mlocked_mb = info.get("Mlocked", 0) // 1024
        findings, remediation = [], []

        if not swaps:
            findings.append("no active swap: an OOM kill takes cered directly")
        if swap_mb and mem_mb and used_mb / float(swap_mb) > 0.9:
            findings.append("swap %.1f%% full (%d/%d MB): reclaim pressure on page cache"
                            % (100.0 * used_mb / swap_mb, used_mb, swap_mb))
        if not any(s["is_zram"] for s in swaps) and not zram:
            findings.append("no zram device: swap spills to NVMe and stalls inference I/O")
        if mlocked_mb == 0:
            findings.append("Mlocked=0 kB: nothing pins cered / warm-weightlab weights")

        # zram sizing: 25% of RAM, clamped to [2 GB, 32 GB]
        zram_gb = max(2, min(32, int(round(mem_mb * 0.25 / 1024.0)))) if mem_mb else 4
        if mem_mb:
            remediation += [
                "sudo modprobe zram num_devices=1",
                "echo %dG | sudo tee /sys/block/zram0/disksize" % zram_gb,
                "sudo mkswap /dev/zram0 && sudo swapon -p 100 /dev/zram0",
            ]
        for svc in self.WATCHED:
            remediation.append("sudo systemctl edit %s  # add [Service] LimitMEMLOCK=infinity" % svc)
        remediation.append("# drop-in: /etc/systemd/system/<svc>.service.d/40-memlock.conf")
        return {"pillar": 8, "item": 276, "component": "zram_mlock",
                "read_only": True, "meminfo_mb": {k: v // 1024 for k, v in info.items()},
                "mem_total_mb": mem_mb, "swap": swaps, "zram": zram,
                "swap_used_pct": round(100.0 * used_mb / swap_mb, 1) if swap_mb else 0.0,
                "mlocked_mb": mlocked_mb,
                "watched_services": list(self.WATCHED),
                "zram_plan": {"recommended_gb": zram_gb, "priority": 100,
                              "algorithm": "zstd"},
                "memlock_plan": {"LimitMEMLOCK": "infinity",
                                 "services": list(self.WATCHED),
                                 "path_template": "/etc/systemd/system/%s.service.d/40-memlock.conf"},
                "findings": findings, "remediation_commands": remediation,
                "ok": not findings}


# --------------------------------------------------------------------------
# #277 — THP + global allocator auditor
# --------------------------------------------------------------------------

class ThpAndAllocatorAuditor:
    """Check transparent_hugepage=madvise and scan Cargo.toml manifests for a
    jemalloc/mimalloc global allocator. Read-only."""

    THP_PATH = "/sys/kernel/mm/transparent_hugepage/enabled"
    ALLOCATORS = ("tikv-jemallocator", "jemallocator", "jemalloc-ctl", "mimalloc")
    SKIP_DIRS = {"target", ".git", "node_modules", ".venv", "__pycache__"}

    def __init__(self, sys_root=SYS, roots=None, max_manifests=500):
        self.sys_root = sys_root
        self.roots = list(roots or ["."])
        self.max_manifests = max_manifests

    def thp(self):
        base = os.path.join(self.sys_root, "kernel/mm/transparent_hugepage")
        raw = _read_text(os.path.join(base, "enabled"))
        active, opts = _parse_bracketed(raw)
        defrag, _ = _parse_bracketed(_read_text(os.path.join(base, "defrag")))
        return {"available": raw is not None, "enabled": active, "options": opts,
                "defrag": defrag, "ok": active == "madvise" if raw is not None else True,
                "remediation": ("echo madvise | sudo tee %s" % self.THP_PATH
                                if raw is not None and active != "madvise" else None)}

    def find_manifests(self):
        found = []
        for root in self.roots:
            for cur, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if d not in self.SKIP_DIRS]
                if "Cargo.toml" in files:
                    found.append(os.path.join(cur, "Cargo.toml"))
                    if len(found) >= self.max_manifests:
                        return found
        return sorted(found)

    def scan_manifest(self, path):
        text = _read_text(path, "") or ""
        has_pkg = re.search(r"^\s*\[package\]", text, re.M) is not None
        is_bin = has_pkg and (re.search(r"^\s*\[\[bin\]\]", text, re.M) is not None
                              or os.path.exists(os.path.join(os.path.dirname(path), "src", "main.rs")))
        used = sorted({a for a in self.ALLOCATORS
                       if re.search(r"^\s*%s\s*[=.{]" % re.escape(a), text, re.M)})
        return {"manifest": path, "package": has_pkg, "binary": bool(is_bin),
                "allocators": used, "has_allocator": bool(used),
                "recommend": bool(is_bin and not used)}

    def audit(self):
        thp = self.thp()
        rows = [self.scan_manifest(p) for p in self.find_manifests()]
        need = [r["manifest"] for r in rows if r["recommend"]]
        return {"pillar": 8, "item": 277, "component": "thp_allocator",
                "read_only": True, "thp": thp, "manifests": rows,
                "manifest_count": len(rows),
                "with_allocator": [r["manifest"] for r in rows if r["has_allocator"]],
                "recommend_allocator": need,
                "recommendation": ("add tikv-jemallocator (or mimalloc) as #[global_allocator] "
                                   "to long-lived binaries" if need else None),
                "ok": thp["ok"]}


# --------------------------------------------------------------------------
# #278 — SQLite WAL + mmap tuner
# --------------------------------------------------------------------------

class SqliteWalMmapTuner:
    """Inspect SQLite DBs and apply WAL + mmap_size + synchronous=NORMAL.

    dry_run=True is the default and opens the file read-only (mode=ro URI), so a
    live DB is never mutated. apply=True is required to change anything."""

    TARGET = {"journal_mode": "wal", "synchronous": 1,
              "mmap_size": 268435456}
    SYNC_NAMES = {0: "OFF", 1: "NORMAL", 2: "FULL", 3: "EXTRA"}

    def __init__(self, mmap_size=268435456, cache_size=-65536):
        self.mmap_size = int(mmap_size)
        self.cache_size = int(cache_size)  # negative = KiB

    @staticmethod
    def _uri(path, mode):
        return "file:%s?mode=%s" % (os.path.abspath(path).replace("?", "%3f"), mode)

    def inspect(self, path):
        rec = {"path": path, "exists": os.path.isfile(path), "ok": False, "error": None}
        if not rec["exists"]:
            rec["error"] = "missing"
            return rec
        try:
            con = sqlite3.connect(self._uri(path, "ro"), uri=True, timeout=2.0)
        except sqlite3.Error as exc:
            rec["error"] = str(exc)
            return rec
        try:
            q = lambda p: con.execute("PRAGMA %s" % p).fetchone()[0]
            rec["journal_mode"] = str(q("journal_mode")).lower()
            sync = q("synchronous")
            rec["synchronous"] = sync
            rec["synchronous_name"] = self.SYNC_NAMES.get(sync, str(sync))
            rec["mmap_size"] = q("mmap_size")
            rec["cache_size"] = q("cache_size")
            rec["page_size"] = q("page_size")
            rec["ok"] = True
        except sqlite3.Error as exc:
            rec["error"] = str(exc)
        finally:
            con.close()
        rec["needs_tuning"] = rec["ok"] and (
            rec["journal_mode"] != "wal" or rec["synchronous"] != 1
            or rec["mmap_size"] < self.mmap_size)
        return rec

    def tune(self, path, dry_run=True, apply=False):
        """Plan (default) or apply. `apply=True` overrides dry_run."""
        if apply:
            dry_run = False
        before = self.inspect(path)
        rec = {"path": path, "dry_run": bool(dry_run), "before": before,
               "after": None, "applied": False, "plan": [], "error": before.get("error")}
        if not before["ok"]:
            return rec
        if before["journal_mode"] != "wal":
            rec["plan"].append("PRAGMA journal_mode=WAL")
        if before["synchronous"] != 1:
            rec["plan"].append("PRAGMA synchronous=NORMAL")
        if before["mmap_size"] < self.mmap_size:
            rec["plan"].append("PRAGMA mmap_size=%d" % self.mmap_size)
        if dry_run:
            return rec
        try:
            con = sqlite3.connect(self._uri(path, "rw"), uri=True, timeout=5.0)
            try:
                got = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                con.execute("PRAGMA synchronous=NORMAL")
                con.execute("PRAGMA mmap_size=%d" % self.mmap_size)
                con.execute("PRAGMA cache_size=%d" % self.cache_size)
                rec["journal_mode_result"] = str(got).lower()
                con.commit()
                # synchronous/mmap/cache are per-connection; verify on this one.
                rec["after_connection"] = {
                    "journal_mode": str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower(),
                    "synchronous": con.execute("PRAGMA synchronous").fetchone()[0],
                    "mmap_size": con.execute("PRAGMA mmap_size").fetchone()[0],
                    "cache_size": con.execute("PRAGMA cache_size").fetchone()[0],
                }
            finally:
                con.close()
            rec["applied"] = True
            rec["after"] = self.inspect(path)  # journal_mode WAL persists in file
        except sqlite3.Error as exc:
            rec["error"] = str(exc)
        return rec

    def run(self, paths, dry_run=True, apply=False):
        files = []
        for p in paths or []:
            if os.path.isdir(p):
                for cur, _d, names in os.walk(p):
                    files += [os.path.join(cur, n) for n in names
                              if n.endswith((".db", ".sqlite", ".sqlite3"))]
            else:
                files.append(p)
        recs = [self.tune(f, dry_run=dry_run, apply=apply) for f in sorted(set(files))]
        return {"pillar": 8, "item": 278, "component": "sqlite_wal_mmap",
                "dry_run": not apply and dry_run, "databases": recs,
                "needs_tuning": [r["path"] for r in recs
                                 if r["before"].get("needs_tuning")],
                "applied": [r["path"] for r in recs if r["applied"]]}


# --------------------------------------------------------------------------
# #279 — Weekly disk hygiene cleaner
# --------------------------------------------------------------------------

def _dir_size(path, deadline=None):
    """Sum of regular-file bytes under path (no symlink following)."""
    total = 0
    for cur, dirs, files in os.walk(path, followlinks=False):
        for n in files:
            try:
                st = os.lstat(os.path.join(cur, n))
            except OSError:
                continue
            total += st.st_size
        if deadline is not None and time.monotonic() > deadline:
            break
    return total


class WeeklyDiskHygieneCleaner:
    """Scan cargo target/ dirs, orphan git worktrees and stale logs.

    dry_run=True is the default: NOTHING is deleted. With dry_run=False only
    stale logs and cargo `incremental/` caches are removed; worktrees are never
    deleted (a `git worktree prune` command is emitted instead). Candidates are
    selected until free space would exceed `min_free_pct` (default 25%)."""

    SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__"}
    LOG_SUFFIXES = (".log", ".log.1", ".out", ".err")

    def __init__(self, roots=None, log_dirs=None, repo=None, min_free_pct=25.0,
                 log_max_age_days=14, target_max_age_days=7, scan_budget_s=20.0,
                 now=None):
        self.roots = [os.path.abspath(r) for r in (roots or ["."])]
        self.log_dirs = [os.path.abspath(d) for d in (log_dirs or [])]
        self.repo = os.path.abspath(repo or ".")
        self.min_free_pct = float(min_free_pct)
        self.log_max_age_days = float(log_max_age_days)
        self.target_max_age_days = float(target_max_age_days)
        self.scan_budget_s = float(scan_budget_s)
        self.now = time.time() if now is None else now

    # -- scanners ----------------------------------------------------------
    def find_target_dirs(self):
        out = []
        for root in self.roots:
            for cur, dirs, _files in os.walk(root):
                if os.path.basename(cur) == "target" and (
                        os.path.exists(os.path.join(cur, "CACHEDIR.TAG"))
                        or os.path.isdir(os.path.join(cur, "debug"))
                        or os.path.isdir(os.path.join(cur, "release"))):
                    out.append(cur)
                    dirs[:] = []
                    continue
                dirs[:] = [d for d in dirs if d not in self.SKIP_DIRS
                           and not os.path.islink(os.path.join(cur, d))]
        return sorted(set(out))

    def scan_targets(self):
        deadline = time.monotonic() + self.scan_budget_s
        rows = []
        for t in self.find_target_dirs():
            inc = []
            for prof in ("debug", "release"):
                p = os.path.join(t, prof, "incremental")
                if os.path.isdir(p):
                    age = self._age_days(p)
                    inc.append({"path": p, "bytes": _dir_size(p, deadline), "age_days": age,
                                "stale": age >= self.target_max_age_days})
            rows.append({"target": t, "bytes": _dir_size(t, deadline),
                         "incremental": inc,
                         "reclaimable_bytes": sum(i["bytes"] for i in inc if i["stale"])})
        return rows

    def scan_worktrees(self):
        rc, out, _ = _run(["git", "-C", self.repo, "worktree", "list", "--porcelain"])
        rows, cur = [], {}
        if rc != 0:
            return {"available": False, "worktrees": [], "orphans": [], "prune_cmd": None}
        for line in out.splitlines() + [""]:
            if not line.strip():
                if cur:
                    rows.append(cur)
                cur = {}
                continue
            k, _, v = line.partition(" ")
            cur[k] = v or True
        wts = []
        for r in rows:
            path = r.get("worktree", "")
            missing = bool(path) and not os.path.isdir(path)
            wts.append({"path": path, "branch": r.get("branch"),
                        "prunable": "prunable" in r or missing, "missing": missing,
                        "bytes": 0 if missing else None})
        orphans = [w["path"] for w in wts if w["prunable"]]
        return {"available": True, "worktrees": wts, "orphans": orphans,
                "prune_cmd": ("git -C %s worktree prune" % self.repo) if orphans else None}

    def scan_logs(self):
        rows = []
        for d in self.log_dirs:
            for cur, _dirs, files in os.walk(d, followlinks=False):
                for n in files:
                    if not n.endswith(self.LOG_SUFFIXES):
                        continue
                    p = os.path.join(cur, n)
                    try:
                        st = os.lstat(p)
                    except OSError:
                        continue
                    age = (self.now - st.st_mtime) / 86400.0
                    if age >= self.log_max_age_days and os.path.isfile(p) and not os.path.islink(p):
                        rows.append({"path": p, "bytes": st.st_size, "age_days": round(age, 2)})
        return rows

    def _age_days(self, path):
        try:
            return (self.now - os.stat(path).st_mtime) / 86400.0
        except OSError:
            return 0.0

    def disk(self):
        try:
            u = shutil.disk_usage(self.roots[0])
        except OSError:
            return {"total_bytes": 0, "free_bytes": 0, "free_pct": 0.0}
        return {"total_bytes": u.total, "free_bytes": u.free,
                "free_pct": round(100.0 * u.free / u.total, 2) if u.total else 0.0}

    # -- plan / execute ----------------------------------------------------
    def plan(self):
        disk = self.disk()
        targets, wts, logs = self.scan_targets(), self.scan_worktrees(), self.scan_logs()
        cands = [{"kind": "log", "path": l["path"], "bytes": l["bytes"]} for l in logs]
        for t in targets:
            cands += [{"kind": "incremental", "path": i["path"], "bytes": i["bytes"]}
                      for i in t["incremental"] if i["stale"]]
        cands.sort(key=lambda c: -c["bytes"])
        need = max(0, int(disk["total_bytes"] * self.min_free_pct / 100.0) - disk["free_bytes"])
        selected = list(cands)
        reclaim = sum(c["bytes"] for c in selected)
        projected_free = disk["free_bytes"] + reclaim
        pct = 100.0 * projected_free / disk["total_bytes"] if disk["total_bytes"] else 0.0
        return {"pillar": 8, "item": 279, "component": "weekly_disk_hygiene",
                "disk": disk, "min_free_pct": self.min_free_pct,
                "below_target": disk["free_pct"] < self.min_free_pct,
                "bytes_needed_for_target": need,
                "targets": targets, "worktrees": wts, "stale_logs": logs,
                "candidates": selected,
                "reclaimable_bytes": reclaim, "reclaimable_gb": _human_gb(reclaim),
                "target_dirs_gb": _human_gb(sum(t["bytes"] for t in targets)),
                "projected_free_pct": round(pct, 2),
                "meets_target_after": pct >= self.min_free_pct}

    def clean(self, dry_run=True):
        rep = self.plan()
        rep["dry_run"] = bool(dry_run)
        rep["deleted"], rep["errors"] = [], []
        if dry_run:
            return rep
        roots = self.roots + self.log_dirs
        for c in rep["candidates"]:
            p = os.path.realpath(c["path"])
            if not any(p.startswith(os.path.realpath(r) + os.sep) for r in roots):
                rep["errors"].append({"path": p, "error": "outside allowed roots"})
                continue
            try:
                if c["kind"] == "log":
                    os.remove(p)
                else:
                    shutil.rmtree(p)
                rep["deleted"].append(c["path"])
            except OSError as exc:
                rep["errors"].append({"path": p, "error": str(exc)})
        rep["after"] = self.disk()
        return rep


# --------------------------------------------------------------------------
# #280 — Off-peak Time-of-Use scheduler
# --------------------------------------------------------------------------

TOU_OFF, TOU_MID, TOU_ON = "off_peak", "mid_peak", "on_peak"


def _parse_hhmm(s):
    h, m = s.strip().rstrip("Z").split(":")
    return int(h) * 60 + int(m)


class OffPeakTouScheduler:
    """Classify hours into off_peak/mid_peak/on_peak and place multi-hour
    WeightLab sweeps for GPU 0 / GPU 1 / RTX 5090 in the cheapest kWh window,
    never overlapping the evo blackout (07:25Z-09:55Z by default).

    All clock maths is UTC; `tz_offset_hours` shifts the *tariff* (local
    utility clock) relative to UTC."""

    DEFAULT_TIERS = (  # (start_hour, end_hour) local, end exclusive, wraps allowed
        (TOU_OFF, ((23, 7),)),
        (TOU_ON, ((16, 21),)),
    )
    DEFAULT_RATES = {TOU_OFF: 0.08, TOU_MID: 0.14, TOU_ON: 0.28}   # USD/kWh
    DEFAULT_KW = {"gpu0": 0.30, "gpu1": 0.30, "rtx5090": 0.575, "evo": 0.12}
    STEP_MIN = 15

    def __init__(self, rates=None, kw=None, tz_offset_hours=0.0,
                 blackout=("07:25Z", "09:55Z"), blackout_targets=None,
                 tiers=None):
        self.rates = dict(self.DEFAULT_RATES)
        if rates:
            self.rates.update(rates)
        self.kw = dict(self.DEFAULT_KW)
        if kw:
            self.kw.update(kw)
        self.tz = float(tz_offset_hours)
        self.blackout = (_parse_hhmm(blackout[0]), _parse_hhmm(blackout[1])) if blackout else None
        self.blackout_targets = set(blackout_targets) if blackout_targets else None  # None == all
        self.tiers = tuple(tiers or self.DEFAULT_TIERS)

    # -- classification ----------------------------------------------------
    def classify_hour(self, hour):
        h = int(hour) % 24
        for name, spans in self.tiers:
            for a, b in spans:
                if (a <= h < b) if a < b else (h >= a or h < b):
                    return name
        return TOU_MID

    def classify(self, when):
        """Tier at a UTC datetime."""
        local = when + dt.timedelta(hours=self.tz)
        return self.classify_hour(local.hour)

    def rate(self, when):
        return self.rates[self.classify(when)]

    def hourly_table(self):
        return [{"hour_local": h, "tier": self.classify_hour(h),
                 "usd_per_kwh": self.rates[self.classify_hour(h)]} for h in range(24)]

    # -- blackout ----------------------------------------------------------
    def in_blackout(self, when, target=None):
        if not self.blackout:
            return False
        if self.blackout_targets is not None and target not in self.blackout_targets:
            return False
        a, b = self.blackout
        m = when.hour * 60 + when.minute
        return (a <= m < b) if a < b else (m >= a or m < b)

    def overlaps_blackout(self, start, hours, target=None):
        step = dt.timedelta(minutes=self.STEP_MIN)
        t, end = start, start + dt.timedelta(hours=hours)
        while t < end:
            if self.in_blackout(t, target):
                return True
            t += step
        return False

    # -- costing -----------------------------------------------------------
    def window_cost(self, target, start, hours):
        kw = self.kw[target]
        step = dt.timedelta(minutes=self.STEP_MIN)
        t, end, usd, mix = start, start + dt.timedelta(hours=hours), 0.0, {}
        while t < end:
            tier = self.classify(t)
            usd += kw * (self.STEP_MIN / 60.0) * self.rates[tier]
            mix[tier] = mix.get(tier, 0.0) + self.STEP_MIN / 60.0
            t += step
        return round(usd, 4), {k: round(v, 2) for k, v in mix.items()}

    def schedule_one(self, target, hours, now, horizon_hours=48):
        if target not in self.kw:
            raise KeyError("unknown target %r (known: %s)" % (target, sorted(self.kw)))
        if hours <= 0:
            raise ValueError("hours must be > 0")
        step = dt.timedelta(minutes=self.STEP_MIN)
        t0 = now.replace(second=0, microsecond=0)
        t0 += dt.timedelta(minutes=(-t0.minute) % self.STEP_MIN)
        best = None
        t = t0
        end_scan = now + dt.timedelta(hours=horizon_hours)
        while t <= end_scan:
            if not self.overlaps_blackout(t, hours, target):
                cost, mix = self.window_cost(target, t, hours)
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, t, mix)
            t += step
        if best is None:
            return {"target": target, "feasible": False, "hours": hours}
        cost, start, mix = best
        run_now, _ = self.window_cost(target, t0, hours)
        return {"target": target, "feasible": True, "hours": hours,
                "start": start.strftime("%Y-%m-%dT%H:%MZ"),
                "end": (start + dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%MZ"),
                "wait_hours": round((start - now).total_seconds() / 3600.0, 2),
                "deferred": start > t0, "kwh": round(self.kw[target] * hours, 3),
                "cost_usd": cost, "cost_if_started_now_usd": run_now,
                "saved_usd": round(run_now - cost, 4), "tier_hours": mix,
                "blackout_clear": not self.overlaps_blackout(start, hours, target)}

    def schedule(self, jobs, now=None, horizon_hours=48):
        """jobs: {target: hours} or [(target, hours)]. Returns the plan."""
        now = now or dt.datetime.now(dt.timezone.utc)
        items = list(jobs.items()) if isinstance(jobs, dict) else list(jobs)
        plans = [self.schedule_one(t, h, now, horizon_hours) for t, h in items]
        return {"pillar": 8, "item": 280, "component": "off_peak_tou",
                "now": now.strftime("%Y-%m-%dT%H:%MZ"),
                "current_tier": self.classify(now),
                "blackout_utc": ("%02d:%02dZ-%02d:%02dZ" % (self.blackout[0] // 60, self.blackout[0] % 60,
                                                           self.blackout[1] // 60, self.blackout[1] % 60)
                                 if self.blackout else None),
                "rates_usd_per_kwh": self.rates, "plans": plans,
                "total_cost_usd": round(sum(p.get("cost_usd", 0) for p in plans), 4),
                "total_saved_usd": round(sum(p.get("saved_usd", 0) for p in plans), 4)}


# --------------------------------------------------------------------------
# CLI — --audit is 100% read-only
# --------------------------------------------------------------------------

def _repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


def _find_dbs(root, limit=25, max_depth=3):
    found = []
    base_depth = root.rstrip(os.sep).count(os.sep)
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("target", ".git", "node_modules", ".venv")]
        if cur.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
        for n in files:
            if n.endswith((".db", ".sqlite", ".sqlite3")):
                found.append(os.path.join(cur, n))
                if len(found) >= limit:
                    return found
    return sorted(found)


def audit_host(repo=None, now=None):
    """Complete read-only systems-tuning report for #271-#280."""
    repo = repo or _repo_root()
    now = now or dt.datetime.now(dt.timezone.utc)
    rep = {"pillar": 8, "items": "271-280", "read_only": True,
           "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "host": platform.node(), "platform": platform.platform(),
           "repo": repo}

    def guard(key, fn):
        try:
            rep[key] = fn()
        except Exception as exc:  # an audit section must never kill the report
            rep[key] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    guard("p271_numa_cpu_isolation", lambda: NumaCpuIsolationPlanner().plan())
    guard("p272_priority_dropins", lambda: {
        "preview": InteractivePriorityDropInGenerator().generate(apply=False),
        "live": InteractivePriorityDropInGenerator().audit()})
    guard("p273_pcie_aspm_persistence", lambda: PcieAspmPersistenceAuditor().audit())
    guard("p274_tcp_wan_sysctl", lambda: TcpWanSysctlProfile().audit())
    guard("p275_nvme_prefault", lambda: {
        "posix_fadvise_available": NvmeShardPrefaulter().libc is not None,
        "mode": "capability probe only (no files advised in --audit)"})
    guard("p276_zram_mlock", lambda: ZramMlockAdvisor().audit())
    guard("p277_thp_allocator", lambda: ThpAndAllocatorAuditor(roots=[repo]).audit())
    guard("p278_sqlite_wal_mmap", lambda: SqliteWalMmapTuner().run(_find_dbs(repo), dry_run=True))
    guard("p279_disk_hygiene", lambda: WeeklyDiskHygieneCleaner(
        roots=[repo], repo=repo, scan_budget_s=10.0).clean(dry_run=True))
    guard("p280_off_peak_tou", lambda: OffPeakTouScheduler().schedule(
        {"gpu0": 6, "gpu1": 6, "rtx5090": 4}, now=now))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pillar 8 #271-#280 systems tuning (read-only by default)")
    ap.add_argument("--audit", action="store_true", help="full read-only live host report (JSON)")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--indent", type=int, default=2)
    args = ap.parse_args(argv)
    if not args.audit:
        ap.print_help()
        return 2
    print(json.dumps(audit_host(args.repo), indent=args.indent, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
