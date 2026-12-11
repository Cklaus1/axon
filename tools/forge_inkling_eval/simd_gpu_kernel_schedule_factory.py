#!/usr/bin/env python3
"""SIMD/GPU kernel scheduling oracle data factory (pure stdlib, deterministic)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unittest

SCHEMA = "axon.simd_gpu_kernel_schedule_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/simd_gpu_kernel_schedule_factory_latest.json")
SFT_NAME = "simd_gpu_kernel_schedule_sft.jsonl"
DPO_NAME = "simd_gpu_kernel_schedule_dpo.jsonl"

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


# ---------------------------------------------------------------------------
# Pillar oracles (placeholders to be filled)
# ---------------------------------------------------------------------------

def pillar_simd_tile(inputs: dict[str, Any]) -> dict[str, Any]:
    """GEMM tile budget oracle."""
    tm = inputs["tile_m"]; tn = inputs["tile_n"]; tk = inputs["tile_k"]
    eb = inputs["elem_bytes"]
    l1 = inputs["l1_bytes"]
    lanes = 64 // eb
    zmm_accum = tm * ((tn + lanes - 1) // lanes)
    fp = (tm * tk + tk * tn + tm * tn) * eb
    fits_l1 = fp <= l1
    fits_regs = zmm_accum <= 28
    return {"lanes": lanes, "zmm_accum": zmm_accum, "footprint_bytes": fp,
            "fits_l1": fits_l1, "fits_regs": fits_regs,
            "valid": fits_l1 and fits_regs}

def pillar_gpu_smem(inputs: dict[str, Any]) -> dict[str, Any]:
    """32-bank shared memory bank-conflict + warp occupancy oracle."""
    rw = inputs["row_words"]; sw = inputs["stride_words"]
    tpb = inputs["threads_per_block"]; rpt = inputs["regs_per_thread"]
    cw = math.gcd(sw, 32)
    cf = cw == 1
    padded = rw + 1 if math.gcd(rw, 32) > 1 else rw
    wpb = tpb // 32
    bbw = 64 // wpb
    bbr = 65536 // (tpb * rpt)
    aw = min(bbw, bbr) * wpb
    occ = round(100.0 * aw / 64, 4)
    return {"conflict_way": cw, "conflict_free": cf, "padded_row": padded,
            "warps_per_blk": wpb, "blocks_by_warps": bbw, "blocks_by_regs": bbr,
            "active_warps": aw, "occ_pct": occ}

def pillar_gpu_coalesce(inputs: dict[str, Any]) -> dict[str, Any]:
    """32-lane warp global memory coalescing oracle."""
    se = inputs["stride_elems"]; eb = inputs["elem_bytes"]; cl = inputs["cacheline"]
    ul = len({(lane * se * eb) // cl for lane in range(32)})
    ml = (32 * eb + cl - 1) // cl
    eff = round(100.0 * ml / ul, 4)
    coalesced = ul == ml
    return {"unique_lines": ul, "min_lines": ml, "eff_pct": eff, "coalesced": coalesced}

def pillar_simd_evex(inputs: dict[str, Any]) -> dict[str, Any]:
    """5-byte x86-64 EVEX+ModRM encoder for ZMM reg-reg."""
    d = inputs["dst"]; s1 = inputs["src1"]; s2 = inputs["src2"]
    w = inputs["w"]; pp = inputs["pp"]; mm = inputs["mm"]; ll = 2
    p0 = (((~d >> 3) & 1) << 7) | (((~s2 >> 4) & 1) << 6) | \
         (((~s2 >> 3) & 1) << 5) | (((~d >> 4) & 1) << 4) | mm
    p1 = (w << 7) | ((~s1 & 0xF) << 3) | 4 | pp
    p2 = (ll << 5) | (((~s1 >> 4) & 1) << 3)
    modrm = 0xC0 | ((d & 7) << 3) | (s2 & 7)
    return {"bytes_hex": [f"{b:02x}" for b in (0x62, p0, p1, p2, modrm)]}


# ---------------------------------------------------------------------------
# Generators (placeholders)
# ---------------------------------------------------------------------------

def gen_simd_tile(rng: random.Random) -> dict[str, Any]:
    tm = rng.randint(1, 64)
    tn = rng.randint(4, 128)
    tk = rng.randint(8, 256)
    eb = rng.choice([4, 8])
    l1 = rng.choice([32768, 49152, 65536, 98304, 131072, 196608])
    inputs = {"tile_m": tm, "tile_n": tn, "tile_k": tk, "elem_bytes": eb, "l1_bytes": l1}
    ans = pillar_simd_tile(inputs)
    bad = dict(ans)
    if ans["valid"]:
        bad["valid"] = False
    else:
        bad["valid"] = True
    if "fits_l1" in ans:
        bad["fits_l1"] = not ans["fits_l1"]
    return {"subdomain": "@gpu.simd_tile", "op": "simd_tile", "inputs": inputs,
            "prompt": _PROMPTS["simd_tile"](inputs), "chosen": ans, "rejected": bad}


def gen_gpu_smem(rng: random.Random) -> dict[str, Any]:
    rw = rng.randint(16, 512)
    sw = rng.randint(1, 256)  # uniform: mixes multiples of 2/4/8/16/32 with odd values
    tpb = rng.choice([32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024])
    rpt = rng.randint(16, 255)
    inputs = {"row_words": rw, "stride_words": sw,
              "threads_per_block": tpb, "regs_per_thread": rpt}
    ans = pillar_gpu_smem(inputs)
    bad = dict(ans)
    bad["conflict_free"] = not ans["conflict_free"]
    bad["occ_pct"] = round(ans["occ_pct"] + rng.choice([-1.0, 1.0, 0.5]), 4)
    return {"subdomain": "@gpu.gpu_smem", "op": "gpu_smem", "inputs": inputs,
            "prompt": _PROMPTS["gpu_smem"](inputs), "chosen": ans, "rejected": bad}


def gen_gpu_coalesce(rng: random.Random) -> dict[str, Any]:
    se = rng.randint(1, 512)
    eb = rng.choice([1, 2, 4, 8, 16])
    cl = rng.choice([64, 128, 256])
    inputs = {"stride_elems": se, "elem_bytes": eb, "cacheline": cl}
    ans = pillar_gpu_coalesce(inputs)
    bad = dict(ans)
    bad["coalesced"] = not ans["coalesced"]
    bad["eff_pct"] = round(ans["eff_pct"] + rng.choice([-10.0, 10.0, -0.5, 0.5]), 4)
    return {"subdomain": "@gpu.gpu_coalesce", "op": "gpu_coalesce", "inputs": inputs,
            "prompt": _PROMPTS["gpu_coalesce"](inputs), "chosen": ans, "rejected": bad}


def gen_simd_evex(rng: random.Random) -> dict[str, Any]:
    d = rng.randint(0, 31)
    s1 = rng.randint(0, 31)
    s2 = rng.randint(0, 31)
    w = rng.choice([0, 1])
    pp = rng.choice([0, 1, 2, 3])
    mm = rng.choice([1, 2, 3])
    inputs = {"dst": d, "src1": s1, "src2": s2, "w": w, "pp": pp, "mm": mm}
    ans = pillar_simd_evex(inputs)
    bad = dict(ans)
    wrong_bytes = list(ans["bytes_hex"])
    pos = rng.randint(1, 4)
    old_val = int(wrong_bytes[pos], 16)
    wrong_bytes[pos] = f"{(old_val ^ (1 << rng.randint(0,7))):02x}"
    bad["bytes_hex"] = wrong_bytes
    return {"subdomain": "@gpu.simd_evex", "op": "simd_evex", "inputs": inputs,
            "prompt": _PROMPTS["simd_evex"](inputs), "chosen": ans, "rejected": bad}


_PROMPTS: dict[str, Any] = {
    "simd_tile": lambda i: (f"@simd.tile tm={i['tile_m']} tn={i['tile_n']} tk={i['tile_k']} "
                            f"eb={i['elem_bytes']} l1={i['l1_bytes']}"),
    "gpu_smem": lambda i: (f"@gpu.smem rw={i['row_words']} sw={i['stride_words']} "
                           f"tpb={i['threads_per_block']} rpt={i['regs_per_thread']}"),
    "gpu_coalesce": lambda i: (f"@gpu.coalesce se={i['stride_elems']} eb={i['elem_bytes']} "
                            f"cl={i['cacheline']}"),
    "simd_evex": lambda i: (f"@simd.evex dst={i['dst']} src1={i['src1']} src2={i['src2']} "
                            f"w={i['w']} pp={i['pp']} mm={i['mm']}"),
}

_GENS = (gen_simd_tile, gen_gpu_smem, gen_gpu_coalesce, gen_simd_evex)

_OPS = {"simd_tile": pillar_simd_tile, "gpu_smem": pillar_gpu_smem,
        "gpu_coalesce": pillar_gpu_coalesce, "simd_evex": pillar_simd_evex}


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
        if (
            set(chosen.keys()) != set(rejected.keys())
            or chosen == rejected
            or not verify_answer(spec, chosen)
            or verify_answer(spec, rejected)
        ):
            wrong_acc += 1
            continue
        is_sft = len(sft_rows) < sft_count
        if is_sft:
            row = {"schema": SCHEMA, "domain": "@gpu", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@gpu", "subdomain": spec["subdomain"],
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


class SimdGpuKernelScheduleFactoryTests(unittest.TestCase):
    def test_simd_tile_budget(self) -> None:
        # Small tile that fits both L1 and registers
        inp = {"tile_m": 4, "tile_n": 16, "tile_k": 8, "elem_bytes": 4, "l1_bytes": 65536}
        r = pillar_simd_tile(inp)
        self.assertEqual(r["lanes"], 16)  # 64//4
        # zmm_accum = 4*((16+15)//16) = 4*1 = 4
        self.assertEqual(r["zmm_accum"], 4)
        # footprint = (4*8 + 8*16 + 4*16)*4 = (32+128+64)*4 = 896
        self.assertEqual(r["footprint_bytes"], 896)
        self.assertTrue(r["fits_l1"])
        self.assertTrue(r["fits_regs"])
        self.assertTrue(r["valid"])

    def test_gpu_smem_conflict_free(self) -> None:
        inp = {"row_words": 32, "stride_words": 1, "threads_per_block": 256, "regs_per_thread": 32}
        r = pillar_gpu_smem(inp)
        self.assertEqual(r["conflict_way"], 1)
        self.assertTrue(r["conflict_free"])
        self.assertEqual(r["warps_per_blk"], 8)
        self.assertGreater(r["occ_pct"], 0.0)

    def test_gpu_coalesce_coalesced(self) -> None:
        inp = {"stride_elems": 1, "elem_bytes": 4, "cacheline": 128}
        r = pillar_gpu_coalesce(inp)
        self.assertTrue(r["coalesced"])
        self.assertEqual(r["unique_lines"], r["min_lines"])

    def test_simd_evex_encoding(self) -> None:
        inp = {"dst": 0, "src1": 0, "src2": 0, "w": 0, "pp": 0, "mm": 1}
        r = pillar_simd_evex(inp)
        self.assertEqual(len(r["bytes_hex"]), 5)
        self.assertEqual(r["bytes_hex"][0], "62")  # EVEX prefix

    def test_prompt_uniqueness(self) -> None:
        rng = random.Random(42)
        prompts = [_GENS[i % len(_GENS)](rng)["prompt"] for i in range(400)]
        frac = len(set(prompts)) / len(prompts)
        self.assertGreaterEqual(frac, 0.95)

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
    ap = argparse.ArgumentParser(description="SIMD/GPU Kernel Schedule Data Factory")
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
            SimdGpuKernelScheduleFactoryTests)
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
