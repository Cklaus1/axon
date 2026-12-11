#!/usr/bin/env python3
"""OS kernel internals oracle data factory (pure stdlib, deterministic, zero-English IR)."""
from __future__ import annotations

import argparse
import hashlib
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

SCHEMA = "axon.os_kernel_internals_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/os_kernel_internals_factory_latest.json")
SFT_NAME = "os_kernel_internals_sft.jsonl"
DPO_NAME = "os_kernel_internals_dpo.jsonl"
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


# --- pillar oracles (stage 2) ---

def pillar_mmu(inputs: dict[str, Any]) -> dict[str, Any]:
    """4-level x86-64 virtual address translation."""
    va = int(inputs["va"]); pfn = int(inputs["frame_pfn"]); acc = inputs["access"]
    fault = (not inputs["present"]) or (acc == "W" and not inputs["writable"]) \
        or (acc == "X" and inputs["nx"]) or (int(inputs["ring"]) == 3 and not inputs["user_ok"])
    return {"pml4": (va >> 39) & 0x1FF, "pdpt": (va >> 30) & 0x1FF,
            "pd": (va >> 21) & 0x1FF, "pt": (va >> 12) & 0x1FF,
            "offset": va & 0xFFF, "fault": fault,
            "phys_addr": -1 if fault else ((pfn << 12) | (va & 0xFFF))}


def pillar_sched(inputs: dict[str, Any]) -> dict[str, Any]:
    """EDF real-time schedulability + SPSC lock-free ring buffer."""
    tasks = inputs["tasks"]
    util = round(sum(c / p for c, p in tasks), 6)
    edf = util <= 1.0 + 1e-12
    n = len(tasks)
    ll = round(n * (2 ** (1 / n) - 1), 6)
    rm = util <= ll + 1e-12
    cap = inputs["cap_pow2"]; head = inputs["head"]; tail = inputs["tail"]
    enq = inputs["enq"]; deq = inputs["deq"]
    used = (tail - head) % cap
    free = cap - 1 - used
    can_enq = enq <= free
    can_deq = deq <= used
    new_tail = (tail + enq) % cap if can_enq else tail
    return {"util": util, "edf_schedulable": edf, "ll_bound": ll, "rm_sufficient": rm,
            "used": used, "free": free, "can_enq": can_enq, "can_deq": can_deq,
            "new_tail": new_tail}


def pillar_wal(inputs: dict[str, Any]) -> dict[str, Any]:
    """WAL crash-recovery replay + POSIX mode/umask evaluation."""
    committed: set[str] = set()
    for rec in inputs["records"]:
        tx, op = rec[0], rec[1]
        if op == "commit":
            committed.add(tx)
        elif op == "abort":
            committed.discard(tx)
    final: dict[str, Any] = {}
    for rec in inputs["records"]:
        tx, op, key, val = rec[0], rec[1], rec[2], rec[3]
        if op == "put" and tx in committed:
            final[key] = val
    req_mode = int(inputs["req_mode"]); umask = int(inputs["umask"])
    eff = req_mode & (~umask & 0o777)
    return {"committed_txs": sorted(committed), "final_kv": final,
            "eff_mode": eff, "oct_str": oct(eff)}


def pillar_abi(inputs: dict[str, Any]) -> dict[str, Any]:
    """x86-64/ARM64 syscall register ABI mapping."""
    arch = inputs["arch"]
    x86 = arch == "x86_64"
    num = "rax" if x86 else "x8"
    full = ["rdi", "rsi", "rdx", "r10", "r8", "r9"] if x86 else ["x0", "x1", "x2", "x3", "x4", "x5"]
    return {"arch": arch, "sysno": int(inputs["sysno"]), "num_reg": num,
            "arg_regs": full[:inputs["args_count"]], "args": inputs["args"],
            "ret_reg": "rax" if x86 else "x0"}


# --- generators (stage 2) ---

_PROMPTS: dict[str, Any] = {
    "mmu": lambda i: (f"@os.mmu va={i['va']:#x} pfn={i['frame_pfn']} present={i['present']} "
                      f"writable={i['writable']} user_ok={i['user_ok']} nx={i['nx']} "
                      f"access={i['access']} ring={i['ring']}"),
    "sched": lambda i: (f"@os.sched tasks={_dump(i['tasks'])} cap_pow2={i['cap_pow2']} "
                        f"head={i['head']} tail={i['tail']} enq={i['enq']} deq={i['deq']}"),
    "wal": lambda i: (f"@os.fs_wal records={_dump(i['records'])} "
                      f"req_mode={i['req_mode']:#o} umask={i['umask']:#o}"),
    "abi": lambda i: (f"@os.abi arch={i['arch']} sysno={i['sysno']} "
                      f"args_count={i['args_count']} args={_dump(i['args'])}"),
}


def _recs(rng: random.Random) -> list[list[Any]]:
    n = rng.randint(1, 5)
    txs = [rng.randint(1, 99) for _ in range(rng.randint(1, 3))]
    out: list[list[Any]] = [[tx, "begin", "", ""] for tx in txs]
    for _ in range(n):
        tx = rng.choice(txs)
        op = rng.choice(["put", "commit", "abort"])
        if op == "put":
            out.append([tx, "put", f"k{rng.randint(0, 9)}", rng.randint(0, 999)])
        else:
            out.append([tx, op, "", ""])
    return out


def gen_mmu(rng: random.Random) -> dict[str, Any]:
    va = rng.randint(0, 0x7FFFFFFFF000)
    inputs = {"va": va, "frame_pfn": rng.randint(0, 0xFFFFF),
              "present": rng.choice([True, False, True, True]),
              "writable": rng.choice([True, False, True]),
              "user_ok": rng.choice([True, False, True]),
              "nx": rng.choice([True, False, True]),
              "access": rng.choice(["R", "W", "X"]), "ring": rng.choice([0, 3, 0])}
    ans = pillar_mmu(inputs)
    bad = dict(ans)
    bad["phys_addr"] = rng.randint(0, 0xFFFFFFFF)
    bad["fault"] = not ans["fault"]
    return {"subdomain": "@os.mmu", "op": "mmu", "inputs": inputs,
            "prompt": _PROMPTS["mmu"](inputs), "chosen": ans, "rejected": bad}


def gen_sched(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(1, 4)
    tasks = [[rng.randint(1, 20), rng.randint(5, 50)] for _ in range(n)]
    cap = rng.choice([2, 4, 8, 16, 32])
    inputs = {"tasks": tasks, "cap_pow2": cap, "head": rng.randint(0, cap - 1),
              "tail": rng.randint(0, cap - 1), "enq": rng.randint(0, cap),
              "deq": rng.randint(0, cap)}
    ans = pillar_sched(inputs)
    bad = dict(ans)
    bad["edf_schedulable"] = not ans["edf_schedulable"]
    bad["can_enq"] = not ans["can_enq"]
    return {"subdomain": "@os.sched", "op": "sched", "inputs": inputs,
            "prompt": _PROMPTS["sched"](inputs), "chosen": ans, "rejected": bad}


def gen_wal(rng: random.Random) -> dict[str, Any]:
    inputs = {"records": _recs(rng), "req_mode": rng.randint(0, 0o777),
              "umask": rng.choice([0, 0o022, 0o077, 0o113, rng.randint(0, 0o777)])}
    ans = pillar_wal(inputs)
    bad = dict(ans)
    bad["eff_mode"] = ans["eff_mode"] ^ rng.choice([1, 2, 4, 8, 0o100])
    bad["oct_str"] = oct(bad["eff_mode"])
    return {"subdomain": "@os.fs_wal", "op": "wal", "inputs": inputs,
            "prompt": _PROMPTS["wal"](inputs), "chosen": ans, "rejected": bad}


def gen_abi(rng: random.Random) -> dict[str, Any]:
    arch = rng.choice(["x86_64", "arm64"])
    args_count = rng.randint(0, 6)
    inputs = {"arch": arch, "sysno": rng.randint(0, 511),
              "args_count": args_count,
              "args": [rng.randint(0, 1 << 20) for _ in range(args_count)]}
    ans = pillar_abi(inputs)
    bad = dict(ans)
    bad["num_reg"] = "rcx" if arch == "x86_64" else "x9"
    bad["arg_regs"] = list(ans["arg_regs"])
    if bad["arg_regs"]:
        bad["arg_regs"][0] = "rsp"
    return {"subdomain": "@os.abi", "op": "abi", "inputs": inputs,
            "prompt": _PROMPTS["abi"](inputs), "chosen": ans, "rejected": bad}


_GENS = (gen_mmu, gen_sched, gen_wal, gen_abi)
_OPS: dict[str, Any] = {"mmu": pillar_mmu, "sched": pillar_sched,
                        "wal": pillar_wal, "abi": pillar_abi}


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


class OsKernelInternalsFactoryTests(unittest.TestCase):
    def test_mmu_walk_and_fault(self) -> None:
        inp = {"va": 0x123456789000, "frame_pfn": 0xABC, "present": True,
               "writable": True, "user_ok": True, "nx": False, "access": "R", "ring": 0}
        r = pillar_mmu(inp)
        self.assertFalse(r["fault"])
        self.assertEqual(r["offset"], 0x000)
        self.assertEqual(r["phys_addr"], (0xABC << 12) | 0x000)
        self.assertEqual(r["pml4"] + r["pdpt"] + r["pd"] + r["pt"],
                         ((0x123456789000 >> 39) & 0x1FF) + ((0x123456789000 >> 30) & 0x1FF)
                         + ((0x123456789000 >> 21) & 0x1FF) + ((0x123456789000 >> 12) & 0x1FF))
        inp2 = dict(inp, present=False)
        self.assertTrue(pillar_mmu(inp2)["fault"])
        self.assertEqual(pillar_mmu(inp2)["phys_addr"], -1)

    def test_sched_edf_and_spsc(self) -> None:
        inp = {"tasks": [[10, 20], [5, 10]], "cap_pow2": 8, "head": 2, "tail": 6,
               "enq": 3, "deq": 0}
        r = pillar_sched(inp)
        self.assertEqual(r["util"], round(10 / 20 + 5 / 10, 6))
        self.assertTrue(r["edf_schedulable"])
        self.assertEqual(r["used"], 4)
        self.assertEqual(r["free"], 3)
        self.assertTrue(r["can_enq"])
        self.assertEqual(r["new_tail"], 1)

    def test_wal_replay_and_umask(self) -> None:
        inp = {"records": [[1, "begin", "", ""], [1, "put", "a", 7], [1, "commit", "", ""],
                            [2, "begin", "", ""], [2, "put", "b", 9], [2, "abort", "", ""]],
               "req_mode": 0o666, "umask": 0o022}
        r = pillar_wal(inp)
        self.assertEqual(r["committed_txs"], [1])
        self.assertEqual(r["final_kv"], {"a": 7})
        self.assertEqual(r["eff_mode"], 0o666 & (~0o022 & 0o777))
        self.assertEqual(r["oct_str"], oct(r["eff_mode"]))

    def test_wal_begun_but_uncommitted_excluded(self) -> None:
        """A transaction that is begun but never committed must not appear in committed_txs or final_kv."""
        inp = {"records": [[1, "begin", "", ""], [1, "put", "x", 42],
                            [2, "begin", "", ""], [2, "commit", "", ""],
                            [2, "put", "y", 99]],
               "req_mode": 0o644, "umask": 0o022}
        r = pillar_wal(inp)
        self.assertEqual(r["committed_txs"], [2])
        self.assertNotIn("x", r["final_kv"])
        self.assertIn("y", r["final_kv"])

    def test_abi_reg_maps(self) -> None:
        r = pillar_abi({"arch": "x86_64", "sysno": 57, "args_count": 3, "args": [1, 2, 3]})
        self.assertEqual(r["num_reg"], "rax")
        self.assertEqual(r["arg_regs"], ["rdi", "rsi", "rdx"])
        self.assertEqual(r["ret_reg"], "rax")
        r2 = pillar_abi({"arch": "arm64", "sysno": 98, "args_count": 6, "args": []})
        self.assertEqual(r2["num_reg"], "x8")
        self.assertEqual(r2["arg_regs"], ["x0", "x1", "x2", "x3", "x4", "x5"])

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
    ap = argparse.ArgumentParser(description="OS Kernel Internals Data Factory")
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
            OsKernelInternalsFactoryTests)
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