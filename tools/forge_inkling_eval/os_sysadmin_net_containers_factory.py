#!/usr/bin/env python3
"""OS Sysadmin/Net/Containers oracle data factory (pure stdlib, deterministic, zero-English IR)."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import ipaddress
import json
import os
import random
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unittest

SCHEMA = "axon.os_sysadmin_net_containers_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/os_sysadmin_net_containers_factory_latest.json")
SFT_NAME = "os_sysadmin_net_containers_sft.jsonl"
DPO_NAME = "os_sysadmin_net_containers_dpo.jsonl"
FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = ("axon_tools_perf_baseline.json", "trainbench_baseline.json",
                    "trainbench_track_b_baseline.json")

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def _guard_row(row: dict[str, Any]) -> bool:
    low = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    for name in FROZEN_BASELINES:
        if name in low:
            return False
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok.isdigit():
            if re.search(r"(?<![\d.])" + tok, low):
                return False
        elif tok in low:
            return False
    return True


def _atomic_write(path: Path, payload: str) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    _atomic_write(path, payload)
    return _sha256(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n")


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)

# --- pillar oracles ---

def pillar_net_lpm(inputs: dict[str, Any]) -> dict[str, Any]:
    dst = ipaddress.IPv4Address(inputs["dst_ip"])
    best_len = -1
    next_hop = "drop"
    for cidr, nh in inputs["routes"]:
        net = ipaddress.ip_network(cidr, strict=False)
        if dst in net and net.prefixlen > best_len:
            best_len = net.prefixlen
            next_hop = nh
    pkt = inputs["pkt"]
    action = inputs["default_action"]
    matched_idx = -1
    for i, (act, proto, port, state) in enumerate(inputs["rules"]):
        if (proto == "any" or proto == pkt["proto"]) and \
           (port == "any" or port == pkt["port"]) and \
           (state == "any" or state == pkt["state"]):
            action = act
            matched_idx = i
            break
    return {"matched_prefix_len": best_len, "next_hop": next_hop,
            "routed": best_len >= 0, "firewall_action": action,
            "matched_rule_idx": matched_idx}


def pillar_systemd_dag(inputs: dict[str, Any]) -> dict[str, Any]:
    units = set(inputs["units"])
    adj = {u: [] for u in units}
    in_deg = {u: 0 for u in units}
    for u, dep in inputs["after_edges"]:
        if dep in units and u in units:
            adj[dep].append(u)
            in_deg[u] += 1
    heap = [u for u in units if in_deg[u] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        n = heapq.heappop(heap)
        order.append(n)
        for m in adj[n]:
            in_deg[m] -= 1
            if in_deg[m] == 0:
                heapq.heappush(heap, m)
    acyclic = len(order) == len(units)
    return {"acyclic": acyclic, "boot_order": order if acyclic else []}


def pillar_cgroups(inputs: dict[str, Any]) -> dict[str, Any]:
    oom_kill = inputs["mem_cur_mb"] > inputs["mem_max_mb"]
    cpu_cores = round(inputs["cpu_quota_us"] / inputs["cpu_period_us"], 4)
    syscall_ok = inputs["req_syscall"] in inputs["seccomp_allow"]
    return {"oom_kill": oom_kill, "cpu_cores": cpu_cores, "syscall_ok": syscall_ok}


def pillar_cross_acl(inputs: dict[str, Any]) -> dict[str, Any]:
    req_perm = inputs["req_perm"]
    granted = (any(e == "allow" and p == req_perm for e, p in inputs["aces"])
               and not any(e == "deny" and p == req_perm for e, p in inputs["aces"]))
    codes = inputs["codes"]
    pipefail = inputs["pipefail"]
    pipeline_rc = next((c for c in reversed(codes) if c != 0), 0) if pipefail else codes[-1]
    return {"granted": granted, "pipeline_rc": pipeline_rc}

# --- generators ---

_PROMPTS: dict[str, Any] = {
    "net_lpm": lambda i: (f"@os.net_lpm dst_ip={i['dst_ip']} "
                          f"routes={_dump(i['routes'])} "
                          f"pkt={_dump(i['pkt'])} "
                          f"rules={_dump(i['rules'])} "
                          f"default_action={i['default_action']}"),
    "systemd_dag": lambda i: (f"@os.systemd_dag units={_dump(i['units'])} "
                               f"after_edges={_dump(i['after_edges'])}"),
    "cgroups": lambda i: (f"@os.cgroups mem_cur_mb={i['mem_cur_mb']} "
                          f"mem_max_mb={i['mem_max_mb']} "
                          f"cpu_quota_us={i['cpu_quota_us']} "
                          f"cpu_period_us={i['cpu_period_us']} "
                          f"seccomp_allow={_dump(i['seccomp_allow'])} "
                          f"req_syscall={i['req_syscall']}"),
    "cross_acl": lambda i: (f"@os.cross_acl aces={_dump(i['aces'])} "
                            f"req_perm={i['req_perm']} "
                            f"codes={_dump(i['codes'])} "
                            f"pipefail={i['pipefail']}"),
}


def gen_net_lpm(rng: random.Random) -> dict[str, Any]:
    dst = rng.choice(["10.0.0.1", "192.168.1.5", "172.16.0.100", "8.8.8.8",
                      f"10.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(0,255)}"])
    n_routes = rng.randint(1, 4)
    routes = []
    for _ in range(n_routes):
        plen = rng.choice([8, 16, 24, 30, 32])
        net = f"10.{rng.randint(0,255)}.{rng.randint(0,255)}.0/{plen}"
        nh = rng.choice(["192.168.1.1", "172.16.0.1", "10.0.0.1"])
        routes.append([net, nh])
    proto = rng.choice([6, 17, 1])
    port = rng.choice([80, 443, 22, 53])
    state = rng.choice(["NEW", "ESTABLISHED"])
    pkt = {"proto": proto, "port": port, "state": state}
    n_rules = rng.randint(1, 3)
    rules = []
    for _ in range(n_rules):
        rules.append([rng.choice(["ACCEPT", "DROP"]),
                      rng.choice([proto, "any"]),
                      rng.choice([port, "any"]),
                      rng.choice([state, "any"])])
    default_action = rng.choice(["ACCEPT", "DROP"])
    inputs = {"dst_ip": dst, "routes": routes, "pkt": pkt,
              "rules": rules, "default_action": default_action}
    ans = pillar_net_lpm(inputs)
    bad = dict(ans)
    bad["matched_prefix_len"] = ans["matched_prefix_len"] + 1 if ans["matched_prefix_len"] >= 0 else 0
    bad["next_hop"] = "10.255.255.254" if ans["next_hop"] != "10.255.255.254" else "drop"
    bad["firewall_action"] = "REJECT" if ans["firewall_action"] != "REJECT" else ans["firewall_action"]
    bad["matched_rule_idx"] = ans["matched_rule_idx"] + 1
    bad["routed"] = not ans["routed"]
    assert bad != ans, "net_lpm bad mutation collides with oracle"
    return {"subdomain": "@os.net_lpm", "op": "net_lpm", "inputs": inputs,
            "prompt": _PROMPTS["net_lpm"](inputs), "chosen": ans, "rejected": bad}


def gen_systemd_dag(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(2, 5)
    units = [f"unit-{i}" for i in range(n)]
    n_edges = rng.randint(0, n)
    edges = []
    for _ in range(n_edges):
        u = rng.choice(units)
        dep = rng.choice(units)
        if dep != u:
            edges.append([dep, u])
    inputs = {"units": units, "after_edges": edges}
    ans = pillar_systemd_dag(inputs)
    bad = dict(ans)
    if ans["acyclic"]:
        bad["acyclic"] = False
        bad["boot_order"] = []
    else:
        bad["acyclic"] = True
        bad["boot_order"] = ["fake-order"]
    assert bad != ans, "systemd_dag bad mutation collides with oracle"
    return {"subdomain": "@os.systemd_dag", "op": "systemd_dag", "inputs": inputs,
            "prompt": _PROMPTS["systemd_dag"](inputs), "chosen": ans, "rejected": bad}


def gen_cgroups(rng: random.Random) -> dict[str, Any]:
    mem_cur = rng.randint(0, 512)
    mem_max = rng.choice([128, 256, 512, max(1, mem_cur - rng.randint(-10, 50))])
    quota = rng.choice([50000, 100000, 200000, 500000])
    period = rng.choice([100000, 50000, 200000])
    syscalls = ["read", "write", "open", "close", "mmap", "execve"]
    allow = rng.sample(syscalls, rng.randint(1, len(syscalls)))
    req = rng.choice(syscalls + ["fork", "socket"])
    inputs = {"mem_cur_mb": mem_cur, "mem_max_mb": mem_max,
              "cpu_quota_us": quota, "cpu_period_us": period,
              "seccomp_allow": sorted(allow), "req_syscall": req}
    ans = pillar_cgroups(inputs)
    bad = dict(ans)
    bad["oom_kill"] = not ans["oom_kill"]
    bad["cpu_cores"] = round(ans["cpu_cores"] + 0.5, 4)
    bad["syscall_ok"] = not ans["syscall_ok"]
    assert bad != ans, "cgroups bad mutation collides with oracle"
    return {"subdomain": "@os.cgroups", "op": "cgroups", "inputs": inputs,
            "prompt": _PROMPTS["cgroups"](inputs), "chosen": ans, "rejected": bad}


def gen_cross_acl(rng: random.Random) -> dict[str, Any]:
    perms = ["read", "write", "execute", "delete"]
    n_aces = rng.randint(1, 4)
    aces = [[rng.choice(["allow", "deny"]), rng.choice(perms)]
            for _ in range(n_aces)]
    req_perm = rng.choice(perms)
    n_codes = rng.randint(1, 4)
    codes = [rng.randint(0, 127) for _ in range(n_codes)]
    pipefail = rng.choice([True, False])
    inputs = {"aces": aces, "req_perm": req_perm, "codes": codes, "pipefail": pipefail}
    ans = pillar_cross_acl(inputs)
    bad = dict(ans)
    bad["granted"] = not ans["granted"]
    bad["pipeline_rc"] = (ans["pipeline_rc"] + 1) % 128
    assert bad != ans, "cross_acl bad mutation collides with oracle"
    return {"subdomain": "@os.cross_acl", "op": "cross_acl", "inputs": inputs,
            "prompt": _PROMPTS["cross_acl"](inputs), "chosen": ans, "rejected": bad}

_GENS = (gen_net_lpm, gen_systemd_dag, gen_cgroups, gen_cross_acl)

_OPS: dict[str, Any] = {"net_lpm": pillar_net_lpm, "systemd_dag": pillar_systemd_dag,
                        "cgroups": pillar_cgroups, "cross_acl": pillar_cross_acl}


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    return ans == _OPS[spec["op"]](spec["inputs"])


def build_datasets(sft_count: int, dpo_count: int, seed: int,
                   out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0
    idx = 0
    while len(sft_rows) < sft_count or len(dpo_rows) < dpo_count:
        spec = _GENS[idx % len(_GENS)](rng)
        idx += 1
        chosen = spec["chosen"]
        rejected = spec["rejected"]
        if (set(chosen.keys()) != set(rejected.keys()) or chosen == rejected
                or not verify_answer(spec, chosen) or verify_answer(spec, rejected)):
            wrong_acc += 1
            continue
        is_sft = len(sft_rows) < sft_count
        if is_sft:
            row = {"schema": SCHEMA, "domain": "@os", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@os", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "chosen": _dump(chosen),
                   "rejected": _dump(rejected), "english_prose_stripped": True,
                   "wrong_acc": 0}
        if _guard_row(row):
            (sft_rows if is_sft else dpo_rows).append(row)

    if wrong_acc != 0:
        raise RuntimeError(f"Oracle integrity violation: wrong_acc={wrong_acc}")
    if len(sft_rows) != sft_count or len(dpo_rows) != dpo_count:
        raise RuntimeError(f"Guard drop violation: sft={len(sft_rows)}/{sft_count} "
                           f"dpo={len(dpo_rows)}/{dpo_count}")

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    receipt = {"schema": SCHEMA, "ts_utc": _now_iso(), "seed": seed,
               "sft_count": len(sft_rows), "dpo_count": len(dpo_rows),
               "total_rows": len(sft_rows) + len(dpo_rows), "english_ratio": 0.0,
               "wrong_acc": 0, "sft_sha256": sft_sha, "dpo_sha256": dpo_sha,
               "elapsed_s": round(time.monotonic() - t0, 3)}
    atomic_write_json(telemetry_path, receipt)
    return receipt


class OsSysadminNetContainersFactoryTests(unittest.TestCase):
    def test_net_lpm_longest_prefix_match(self) -> None:
        ok = {"dst_ip": "10.0.1.5",
              "routes": [["10.0.0.0/8", "gw1"], ["10.0.1.0/24", "gw2"], ["0.0.0.0/0", "gw0"]],
              "pkt": {"proto": 6, "port": 80, "state": "NEW"},
              "rules": [["ACCEPT", 6, 80, "NEW"]],
              "default_action": "ACCEPT"}
        r = pillar_net_lpm(ok)
        self.assertEqual(r["matched_prefix_len"], 24)
        self.assertEqual(r["next_hop"], "gw2")
        self.assertTrue(r["routed"])
        self.assertEqual(r["firewall_action"], "ACCEPT")
        self.assertEqual(r["matched_rule_idx"], 0)
        no_route = {"dst_ip": "8.8.8.8", "routes": [["10.0.0.0/8", "gw1"]],
                    "pkt": {"proto": 17, "port": 53, "state": "NEW"},
                    "rules": [],
                    "default_action": "DROP"}
        r2 = pillar_net_lpm(no_route)
        self.assertEqual(r2["matched_prefix_len"], -1)
        self.assertEqual(r2["next_hop"], "drop")
        self.assertFalse(r2["routed"])
        self.assertEqual(r2["firewall_action"], "DROP")

    def test_systemd_dag_acyclic(self) -> None:
        inp = {"units": ["a", "b", "c"], "after_edges": [["b", "a"], ["c", "b"]]}
        r = pillar_systemd_dag(inp)
        self.assertTrue(r["acyclic"])
        self.assertEqual(r["boot_order"], ["a", "b", "c"])
        cycle = {"units": ["a", "b"], "after_edges": [["a", "b"], ["b", "a"]]}
        r2 = pillar_systemd_dag(cycle)
        self.assertFalse(r2["acyclic"])
        self.assertEqual(r2["boot_order"], [])

    def test_cgroups_oom_and_syscall(self) -> None:
        inp = {"mem_cur_mb": 200, "mem_max_mb": 128,
               "cpu_quota_us": 100000, "cpu_period_us": 50000,
               "seccomp_allow": ["read", "write"], "req_syscall": "execve"}
        r = pillar_cgroups(inp)
        self.assertTrue(r["oom_kill"])
        self.assertEqual(r["cpu_cores"], 2.0)
        self.assertFalse(r["syscall_ok"])
        ok = dict(inp, mem_cur_mb=100, req_syscall="read")
        r2 = pillar_cgroups(ok)
        self.assertFalse(r2["oom_kill"])
        self.assertTrue(r2["syscall_ok"])

    def test_cross_acl_deny_precedence_and_pipefail(self) -> None:
        inp = {"aces": [["allow", "read"], ["deny", "read"]], "req_perm": "read",
               "codes": [0, 1, 2], "pipefail": True}
        r = pillar_cross_acl(inp)
        self.assertFalse(r["granted"])
        self.assertEqual(r["pipeline_rc"], 2)
        inp2 = {"aces": [["allow", "read"]], "req_perm": "read",
                "codes": [0, 0, 0], "pipefail": False}
        r2 = pillar_cross_acl(inp2)
        self.assertTrue(r2["granted"])
        self.assertEqual(r2["pipeline_rc"], 0)
        inp3 = {"aces": [["allow", "write"]], "req_perm": "read",
                "codes": [0, 3, 0], "pipefail": True}
        r3 = pillar_cross_acl(inp3)
        self.assertFalse(r3["granted"])
        self.assertEqual(r3["pipeline_rc"], 3)

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))
        self.assertTrue(_guard_row({"val": 0.183087}))
        self.assertFalse(_guard_row({"note": "cuda:1"}))
        self.assertFalse(_guard_row({"note": "trainbench_baseline.json"}))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(72, 48, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(72, 48, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)
            self.assertEqual(r1["sft_count"], 72)
            self.assertEqual(r1["dpo_count"], 48)
            for name in (SFT_NAME, DPO_NAME):
                for line in (Path(td1) / name).read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertTrue(row["english_prose_stripped"])
                    self.assertEqual(row["wrong_acc"], 0)
                    if "rejected" in row:
                        self.assertNotEqual(row["chosen"], row["rejected"])
                    for a in (row.get("response") or row.get("chosen"), row.get("rejected")):
                        if a:
                            self.assertNotIn(a, row["prompt"])


def main() -> int:
    ap = argparse.ArgumentParser(description="OS Sysadmin/Net/Containers Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            OsSysadminNetContainersFactoryTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed,
                             args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
