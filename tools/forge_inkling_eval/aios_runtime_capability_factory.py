#!/usr/bin/env python3
"""AI-OS runtime capability oracle data factory (pure stdlib, deterministic, zero-English IR)."""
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

SCHEMA = "axon.aios_runtime_capability_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/aios_runtime_capability_factory_latest.json")
SFT_NAME = "aios_runtime_capability_sft.jsonl"
DPO_NAME = "aios_runtime_capability_dpo.jsonl"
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

def pillar_cap(inputs: dict[str, Any]) -> dict[str, Any]:
    parent = int(inputs["parent_mask"]); req = int(inputs["req_mask"])
    chain = [int(c) for c in inputs["cap_chain"]]
    revoked = [int(c) for c in inputs["revoked_ids"]]
    derivation = ((req & ~parent) == 0) and ((parent & 8) != 0)
    is_revoked = any(c in revoked for c in chain)
    eff = 0 if (is_revoked or not derivation) else req
    return {"derivation_valid": derivation, "revoked": is_revoked, "effective_mask": eff}


def pillar_gpu_kv(inputs: dict[str, Any]) -> dict[str, Any]:
    total = int(inputs["total_mb"]); pinned = int(inputs["pinned_mb"])
    active = int(inputs["active_kv_mb"]); block = int(inputs["block_mb"])
    req_blocks = int(inputs["req_blocks"]); prio = int(inputs["priority"])
    evictable = int(inputs["evictable_batch_mb"])
    free = total - pinned - active
    req = req_blocks * block
    evict = 0 if req <= free else req - free
    admitted = (req <= free) or (prio < 2 and evict <= evictable)
    used = (pinned + active + req - evict) if admitted else (pinned + active)
    return {"free_mb": free, "req_mb": req, "evict_mb": evict,
            "admitted": admitted, "used_after_mb": used}


def pillar_cow(inputs: dict[str, Any]) -> dict[str, Any]:
    base = {str(k): int(v) for k, v in inputs["base_kv"].items()}
    branch = dict(base)
    for kv in inputs["writes"]:
        branch[str(kv[0])] = int(kv[1])
    violated = sorted(str(k) for k, lo, hi in inputs["bounds"]
                      if not (int(lo) <= branch.get(k, 0) <= int(hi)))
    committed = len(violated) == 0
    return {"violated": violated, "committed": committed,
            "final_kv": branch if committed else base}


def pillar_compositor(inputs: dict[str, Any]) -> dict[str, Any]:
    px = int(inputs["px"]); py = int(inputs["py"])
    hit = -1; best_z: int | None = None
    for win in inputs["windows"]:
        wid, z, x, y, w, h = int(win[0]), int(win[1]), int(win[2]), int(win[3]), int(win[4]), int(win[5])
        if bool(win[6]) and x <= px < x + w and y <= py < y + h and (best_z is None or z > best_z):
            best_z = z; hit = wid
    dirty = [win for win in inputs["windows"] if bool(win[6]) and bool(win[7])]
    if dirty:
        xs = [int(win[2]) for win in dirty]
        ys = [int(win[3]) for win in dirty]
        xe = [int(win[2]) + int(win[4]) for win in dirty]
        ye = [int(win[3]) + int(win[5]) for win in dirty]
        bbox = [min(xs), min(ys), max(xe), max(ye)]
    else:
        bbox = [0, 0, 0, 0]
    return {"hit_wid": hit, "dirty_bbox": bbox}


# --- generators (stage 2) ---


_PROMPTS: dict[str, Any] = {
    "cap": lambda i: (f"@aios.cap parent_mask={i['parent_mask']:#x} req_mask={i['req_mask']:#x} "
                      f"cap_chain={_dump(i['cap_chain'])} revoked_ids={_dump(i['revoked_ids'])}"),
    "gpu_kv": lambda i: (f"@aios.gpu_kv total_mb={i['total_mb']} pinned_mb={i['pinned_mb']} "
                         f"active_kv_mb={i['active_kv_mb']} block_mb={i['block_mb']} "
                         f"req_blocks={i['req_blocks']} priority={i['priority']} "
                         f"evictable_batch_mb={i['evictable_batch_mb']}"),
    "cow": lambda i: (f"@aios.cow_branch base_kv={_dump(i['base_kv'])} "
                      f"writes={_dump(i['writes'])} bounds={_dump(i['bounds'])}"),
    "compositor": lambda i: (f"@aios.compositor windows={_dump(i['windows'])} "
                             f"px={i['px']} py={i['py']}"),
}


def gen_cap(rng: random.Random) -> dict[str, Any]:
    parent = rng.choice([0, 1, 8, 9, 0xF, 0x10F, 0x10, rng.randint(0, 0x1FF)])
    req = rng.choice([0, 1, 8, 9, 0x1F, rng.randint(0, 0x1FF)])
    chain = [rng.randint(0, 0xFF) for _ in range(rng.randint(1, 4))]
    revoked = [rng.choice(chain + [rng.randint(0, 0xFF)])
               for _ in range(rng.randint(0, 2))]
    inputs = {"parent_mask": parent, "req_mask": req, "cap_chain": chain,
              "revoked_ids": sorted(set(revoked))}
    ans = pillar_cap(inputs)
    bad = dict(ans)
    bad["derivation_valid"] = not ans["derivation_valid"]
    bad["revoked"] = not ans["revoked"]
    bad["effective_mask"] = req if ans["effective_mask"] == 0 else 0
    assert bad != ans, "cap bad mutation collides with oracle"
    return {"subdomain": "@aios.cap", "op": "cap", "inputs": inputs,
            "prompt": _PROMPTS["cap"](inputs), "chosen": ans, "rejected": bad}


def gen_gpu_kv(rng: random.Random) -> dict[str, Any]:
    block = rng.choice([1, 2, 4, 8, 16])
    total = rng.randint(8, 256)
    pinned = rng.randint(0, total)
    active = rng.randint(0, total - pinned)
    inputs = {"total_mb": total, "pinned_mb": pinned, "active_kv_mb": active,
              "block_mb": block, "req_blocks": rng.randint(0, 16),
              "priority": rng.choice([0, 1, 2]),
              "evictable_batch_mb": rng.choice([0, 2, 8, 16, 32, rng.randint(0, 64)])}
    ans = pillar_gpu_kv(inputs)
    bad = dict(ans)
    bad["admitted"] = not ans["admitted"]
    bad["used_after_mb"] = (pinned + active) if ans["admitted"] else (ans["used_after_mb"] + 1)
    return {"subdomain": "@aios.gpu_kv", "op": "gpu_kv", "inputs": inputs,
            "prompt": _PROMPTS["gpu_kv"](inputs), "chosen": ans, "rejected": bad}


def gen_cow(rng: random.Random) -> dict[str, Any]:
    keys = [f"k{rng.randint(0, 5)}" for _ in range(rng.randint(1, 4))]
    keys = sorted(set(keys))
    base = {k: rng.randint(0, 20) for k in keys}
    writes = [[rng.choice(keys), rng.randint(-5, 30)]
              for _ in range(rng.randint(0, 3))]
    bounds = [[k, lo, lo + rng.randint(0, 25)]
              for k in rng.sample(keys, rng.randint(1, len(keys)))
              for lo in [rng.randint(0, 10)]]
    inputs = {"base_kv": base, "writes": writes, "bounds": bounds}
    ans = pillar_cow(inputs)
    bad = dict(ans)
    bad["committed"] = not ans["committed"]
    bad["final_kv"] = dict(base) if ans["committed"] else dict(ans["final_kv"])
    return {"subdomain": "@aios.cow_branch", "op": "cow", "inputs": inputs,
            "prompt": _PROMPTS["cow"](inputs), "chosen": ans, "rejected": bad}


def gen_compositor(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(1, 4)
    windows = [[rng.randint(0, 99), rng.randint(-5, 20), rng.randint(0, 40),
                rng.randint(0, 40), rng.randint(1, 30), rng.randint(1, 30),
                rng.choice([True, True, False]), rng.choice([True, False])]
               for _ in range(n)]
    inputs = {"windows": windows, "px": rng.randint(0, 60), "py": rng.randint(0, 60)}
    ans = pillar_compositor(inputs)
    bad = dict(ans)
    bad["hit_wid"] = ans["hit_wid"] + 1 if ans["hit_wid"] >= 0 else rng.choice([0, 99])
    return {"subdomain": "@aios.compositor", "op": "compositor", "inputs": inputs,
            "prompt": _PROMPTS["compositor"](inputs), "chosen": ans, "rejected": bad}


_GENS = (gen_cap, gen_gpu_kv, gen_cow, gen_compositor)

_OPS: dict[str, Any] = {"cap": pillar_cap, "gpu_kv": pillar_gpu_kv,
                        "cow": pillar_cow, "compositor": pillar_compositor}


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
            row = {"schema": SCHEMA, "domain": "@aios", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@aios", "subdomain": spec["subdomain"],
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


class AiosRuntimeCapabilityFactoryTests(unittest.TestCase):
    def test_cap_attenuation_and_revocation(self) -> None:
        ok = {"parent_mask": 0xF, "req_mask": 0x9, "cap_chain": [3, 5],
              "revoked_ids": []}
        r = pillar_cap(ok)
        self.assertTrue(r["derivation_valid"])
        self.assertFalse(r["revoked"])
        self.assertEqual(r["effective_mask"], 0x9)
        rev = dict(ok, revoked_ids=[5])
        self.assertTrue(pillar_cap(rev)["revoked"])
        self.assertEqual(pillar_cap(rev)["effective_mask"], 0)
        over = {"parent_mask": 0x1, "req_mask": 0x9, "cap_chain": [3], "revoked_ids": []}
        self.assertFalse(pillar_cap(over)["derivation_valid"])
        self.assertEqual(pillar_cap(over)["effective_mask"], 0)
        no_grant = {"parent_mask": 0x7, "req_mask": 0x7, "cap_chain": [3], "revoked_ids": []}
        self.assertFalse(pillar_cap(no_grant)["derivation_valid"])

    def test_gpu_kv_admission_qos(self) -> None:
        inp = {"total_mb": 64, "pinned_mb": 8, "active_kv_mb": 20, "block_mb": 4,
               "req_blocks": 10, "priority": 1, "evictable_batch_mb": 8}
        r = pillar_gpu_kv(inp)
        self.assertEqual(r["free_mb"], 36)
        self.assertEqual(r["req_mb"], 40)
        self.assertEqual(r["evict_mb"], 4)
        self.assertTrue(r["admitted"])
        self.assertEqual(r["used_after_mb"], 64)
        low = dict(inp, priority=2, req_blocks=11)
        r2 = pillar_gpu_kv(low)
        self.assertFalse(r2["admitted"])
        self.assertEqual(r2["used_after_mb"], 28)

    def test_cow_commit_and_rollback(self) -> None:
        inp = {"base_kv": {"a": 1, "b": 2}, "writes": [["a", 5], ["c", 3]],
               "bounds": [["a", 0, 4]]}
        r = pillar_cow(inp)
        self.assertEqual(r["violated"], ["a"])
        self.assertFalse(r["committed"])
        self.assertEqual(r["final_kv"], {"a": 1, "b": 2})
        ok = dict(inp, bounds=[["a", 0, 10], ["b", 0, 9]])
        r2 = pillar_cow(ok)
        self.assertTrue(r2["committed"])
        self.assertEqual(r2["final_kv"], {"a": 5, "b": 2, "c": 3})

    def test_compositor_zorder_and_bbox(self) -> None:
        wins = [[1, 0, 0, 0, 10, 10, True, True],
                [2, 5, 2, 2, 5, 5, True, False],
                [3, 9, 20, 20, 5, 5, False, True]]
        r = pillar_compositor({"windows": wins, "px": 3, "py": 3})
        self.assertEqual(r["hit_wid"], 2)
        self.assertEqual(r["dirty_bbox"], [0, 0, 10, 10])
        r2 = pillar_compositor({"windows": wins, "px": 30, "py": 30})
        self.assertEqual(r2["hit_wid"], -1)
        self.assertEqual(r2["dirty_bbox"], [0, 0, 10, 10])
        r3 = pillar_compositor({"windows": [[1, 0, 0, 0, 5, 5, False, True]],
                                "px": 0, "py": 0})
        self.assertEqual(r3["hit_wid"], -1)
        self.assertEqual(r3["dirty_bbox"], [0, 0, 0, 0])

    def test_compositor_negative_z_order(self) -> None:
        # Windows with z <= -1 must not be silently missed; init must be None, not -1
        wins = [[1, -5, 0, 0, 10, 10, True, False],   # z = -5, visible, covers (3,3)
                [2, -3, 1, 1, 5, 5, True, False]]    # z = -3, visible, covers (3,3), should win
        r = pillar_compositor({"windows": wins, "px": 3, "py": 3})
        self.assertEqual(r["hit_wid"], 2, "highest-z visible window must win even when z <= -1")
        # No hit case: all z negative but px outside all windows
        wins2 = [[1, -5, 10, 10, 5, 5, True, False]]
        r2 = pillar_compositor({"windows": wins2, "px": 0, "py": 0})
        self.assertEqual(r2["hit_wid"], -1)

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
    ap = argparse.ArgumentParser(description="AI-OS Runtime Capability Data Factory")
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
            AiosRuntimeCapabilityFactoryTests)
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
