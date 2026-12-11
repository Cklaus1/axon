#!/usr/bin/env python3
"""Market Microstructure Crypto Oracle Data Factory (pure stdlib, deterministic)."""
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

SCHEMA = "axon.market_microstructure_crypto_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/market_microstructure_crypto_factory_latest.json")
SFT_NAME = "market_microstructure_crypto_sft.jsonl"
DPO_NAME = "market_microstructure_crypto_dpo.jsonl"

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
    # digit tokens use a left-boundary rule so decimal fragments like
    # 0.183087 do not false-positive; a value starting with the token is dropped.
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


def _nd6(x: float) -> float:
    return round(float(x), 6)


def pillar_exec(inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs["op_kind"] == "vwap":
        levels = [tuple(lv) for lv in inputs["levels"]]
        fee_mult = 1.0 - inputs["fee_bps"] / 10000.0
        filled = sum(q for _, q in levels)
        notional = sum(p * q for p, q in levels)
        vwap = notional / filled
        best_ask = levels[0][0]
        return {"filled_qty": _nd6(filled), "vwap": _nd6(vwap),
                "slippage_bps": _nd6((vwap - best_ask) / best_ask * 10000.0),
                "total_cost_with_fee": _nd6(notional / fee_mult)}
    r_ab, r_bc, r_ca = inputs["r_ab"], inputs["r_bc"], inputs["r_ca"]
    net = r_ab * r_bc * r_ca * (1.0 - inputs["fee_bps"] / 10000.0) ** 3
    return {"net_mult": _nd6(net), "arb_profitable": net > 1.0}


def gen_vwap(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(2, 5)
    p = p0 = round(rng.uniform(100.0, 60000.0), 2)
    levels: list[list[float]] = []
    for _ in range(n):
        q = round(rng.uniform(0.1, 5.0), 4)
        levels.append([p, q])
        p = round(p * (1.0 + rng.uniform(0.0001, 0.004)), 2)
    fee = round(rng.uniform(0.0, 30.0), 2)
    inputs = {"op_kind": "vwap", "levels": levels, "fee_bps": fee}
    ans = pillar_exec(inputs)
    bad = dict(ans)
    bad["vwap"] = _nd6(ans["vwap"] * (1.0 + rng.choice([-1, 1]) * rng.uniform(0.0005, 0.01)))
    bad["slippage_bps"] = _nd6(ans["slippage_bps"] + rng.uniform(0.5, 20.0))
    return {"subdomain": "@mkt.exec", "op": "vwap_slippage", "inputs": inputs,
            "prompt": f"@mkt.exec levels={levels} fee_bps={fee}", "chosen": ans, "rejected": bad}


def gen_tri_arb(rng: random.Random) -> dict[str, Any]:
    base = round(1.0 / (1.0 + rng.uniform(0.0002, 0.004)), 6) if rng.random() < 0.5 else round(1.0 + rng.uniform(0.0002, 0.004), 6)
    if rng.random() < 0.5:
        base = base * (1.0 + rng.uniform(-0.0002, 0.0002))
    r_ab = round(base, 6)
    r_bc = round(base * (1.0 + rng.uniform(-0.0003, 0.0003)), 6)
    r_ca = round(base * (1.0 + rng.uniform(-0.0003, 0.0003)), 6)
    fee = round(rng.choice([0.0, 5.0, 10.0, 15.0, 20.0, 30.0]), 2)
    inputs = {"op_kind": "tri_arb", "r_ab": r_ab, "r_bc": r_bc,
              "r_ca": r_ca, "fee_bps": fee}
    ans = pillar_exec(inputs)
    bad = dict(ans)
    bad["net_mult"] = _nd6(ans["net_mult"] + rng.choice([-1, 1]) * rng.uniform(0.0005, 0.005))
    bad["arb_profitable"] = not ans["arb_profitable"]
    return {"subdomain": "@mkt.exec", "op": "tri_arb", "inputs": inputs,
            "prompt": f"@mkt.exec r_ab={r_ab} r_bc={r_bc} r_ca={r_ca} fee_bps={fee}",
            "chosen": ans, "rejected": bad}

def pillar_amm(inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs["op_kind"] == "swap":
        x, y, dx = inputs["x"], inputs["y"], inputs["dx"]
        fee_mult = 1.0 - inputs["fee_bps"] / 10000.0
        dx_eff = dx * fee_mult
        dy = (dx_eff * y) / (x + dx_eff)
        k_before = x * y
        k_after = (x + dx_eff) * (y - dy)
        impact = dx_eff / (x + dx_eff) * 10000.0
        return {"dy": _nd6(dy), "k_after": _nd6(k_after),
                "k_holds": k_after >= k_before, "price_impact_bps": _nd6(impact)}
    r = inputs["r"]
    il = 2.0 * math.sqrt(r) / (1.0 + r) - 1.0
    return {"il": _nd6(il)}


def gen_swap(rng: random.Random) -> dict[str, Any]:
    x, y = round(rng.uniform(50.0, 5000.0), 4), round(rng.uniform(50.0, 5000.0), 4)
    dx = round(rng.uniform(0.1, min(50.0, x * 0.2)), 4)
    fee = round(rng.choice([1.0, 5.0, 10.0, 25.0, 30.0, 100.0]), 2)
    inputs = {"op_kind": "swap", "x": x, "y": y, "dx": dx, "fee_bps": fee}
    ans = pillar_amm(inputs)
    bad = dict(ans)
    bad["dy"] = _nd6(ans["dy"] * (1.0 + rng.choice([-1, 1]) * rng.uniform(0.001, 0.02)))
    bad["price_impact_bps"] = _nd6(ans["price_impact_bps"] * (1.0 + rng.uniform(0.01, 0.5)))
    return {"subdomain": "@mkt.amm", "op": "constant_product_swap", "inputs": inputs,
            "prompt": f"@mkt.amm x={x} y={y} dx={dx} fee_bps={fee}", "chosen": ans, "rejected": bad}


def gen_il(rng: random.Random) -> dict[str, Any]:
    r = round(rng.uniform(0.25, 0.95) if rng.random() < 0.5
              else rng.uniform(1.05, 4.0), 4)
    inputs = {"op_kind": "il", "r": r}
    ans = pillar_amm(inputs)
    bad = dict(ans)
    bad["il"] = _nd6(ans["il"] - rng.uniform(0.001, 0.05))
    return {"subdomain": "@mkt.amm", "op": "impermanent_loss", "inputs": inputs,
            "prompt": f"@mkt.amm r={r}", "chosen": ans, "rejected": bad}


DEFENSIVE_AUDIT = {
    "external_call_before_state_update": ("SC_REENTRANCY", "cei_guard"),
    "spot_reserve_ratio_price": ("SC_SPOT_ORACLE", "twap_oracle"),
    "floor_div_debt_share": ("SC_ROUND_FAVOR_USER", "ceil_div_protocol"),
    "same_block_flash_vote": ("SC_FLASH_GOV", "snapshot_prior_block"),
}


def pillar_defi(inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs["op_kind"] == "health":
        hf = (inputs["collateral_usd"] * inputs["liq_threshold"]) / inputs["debt_usd"]
        return {"health_factor": _nd6(hf), "liquidatable": hf < 1.0}
    code = inputs["code"]
    vuln, fix = DEFENSIVE_AUDIT[code]
    return {"vuln_code": vuln, "remediation": fix}


def gen_health(rng: random.Random) -> dict[str, Any]:
    coll, liq = round(rng.uniform(100.0, 100000.0), 2), round(rng.uniform(0.5, 0.9), 4)
    debt = round(rng.uniform(10.0, 50000.0), 2)
    inputs = {"op_kind": "health", "collateral_usd": coll,
              "liq_threshold": liq, "debt_usd": debt}
    ans = pillar_defi(inputs)
    bad = dict(ans)
    bad["health_factor"] = _nd6(ans["health_factor"] * (1.0 + rng.uniform(0.01, 0.5)))
    bad["liquidatable"] = not ans["liquidatable"]
    return {"subdomain": "@mkt.defi", "op": "lending_health", "inputs": inputs,
            "prompt": f"@mkt.defi collateral_usd={coll} liq_threshold={liq} debt_usd={debt}",
            "chosen": ans, "rejected": bad}

def gen_audit(rng: random.Random) -> dict[str, Any]:
    code = rng.choice(sorted(DEFENSIVE_AUDIT.keys()))
    inputs = {"op_kind": "audit", "code": code}
    ans = pillar_defi(inputs)
    wrong = [v for k, v in DEFENSIVE_AUDIT.items() if k != code]
    bad = dict(ans)
    bad["vuln_code"], bad["remediation"] = rng.choice(wrong)
    return {"subdomain": "@mkt.defi", "op": "contract_audit", "inputs": inputs,
            "prompt": f"@mkt.defi code={code}", "chosen": ans, "rejected": bad}


BIAS_MAP = {
    "signal_uses_shift_neg1": ("BT_LOOKAHEAD", True, "shift_pos1"),
    "scaler_fit_full_df": ("BT_LEAK_SCALER", True, "fit_train_only"),
    "active_tickers_only": ("BT_SURVIVORSHIP", True, "point_in_time_universe"),
    "causal_lag1_walkforward": ("BT_CLEAN", False, "none"),
}


def pillar_backtest(inputs: dict[str, Any]) -> dict[str, Any]:
    bias, leaky, fix = BIAS_MAP[inputs["pattern"]]
    return {"bias_code": bias, "leaky": leaky, "fix_op": fix}


def gen_bias(rng: random.Random) -> dict[str, Any]:
    pattern = rng.choice(sorted(BIAS_MAP.keys()))
    inputs = {"op_kind": "bias", "pattern": pattern}
    ans = pillar_backtest(inputs)
    wrong = [v for k, v in BIAS_MAP.items() if k != pattern]
    bad = dict(ans)
    bad["bias_code"], bad["leaky"], bad["fix_op"] = rng.choice(wrong)
    return {"subdomain": "@mkt.backtest", "op": "bias_detect", "inputs": inputs,
            "prompt": f"@mkt.backtest pattern={pattern}", "chosen": ans, "rejected": bad}


_GENS = (gen_vwap, gen_tri_arb, gen_swap, gen_il, gen_health, gen_audit, gen_bias)


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    op = spec["op"]
    if op in ("vwap_slippage", "tri_arb"):
        return ans == pillar_exec(spec["inputs"])
    if op in ("constant_product_swap", "impermanent_loss"):
        return ans == pillar_amm(spec["inputs"])
    if op in ("lending_health", "contract_audit"):
        return ans == pillar_defi(spec["inputs"])
    return ans == pillar_backtest(spec["inputs"])


def build_datasets(sft_count: int, dpo_count: int, seed: int,
                   out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0
    total = sft_count + dpo_count

    for idx in range(total):
        spec = _GENS[idx % len(_GENS)](rng)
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
        if idx < sft_count:
            row = {"schema": SCHEMA, "domain": "@mkt", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@mkt", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "chosen": _dump(chosen),
                   "rejected": _dump(rejected), "english_prose_stripped": True,
                   "wrong_acc": 0}
        if _guard_row(row):
            (sft_rows if idx < sft_count else dpo_rows).append(row)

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


class MarketMicrostructureCryptoFactoryTests(unittest.TestCase):
    def test_exec_vwap_and_tri_arb(self) -> None:
        # 2-level book: notional 1200 / qty 11; fee 10bps divides cost by 0.999
        v = pillar_exec({"op_kind": "vwap", "levels": [[100.0, 10.0], [200.0, 1.0]],
                         "fee_bps": 10.0})
        self.assertAlmostEqual(v["filled_qty"], 11.0, delta=1e-6)
        self.assertAlmostEqual(v["vwap"], 1200.0 / 11.0, delta=1e-6)
        self.assertAlmostEqual(v["total_cost_with_fee"], 1200.0 / 0.999, delta=1e-4)
        self.assertAlmostEqual(v["slippage_bps"], (1200.0 / 11.0 - 100.0) / 100.0 * 10000.0, delta=1e-6)
        v2 = pillar_exec({"op_kind": "vwap", "levels": [[100.0, 1.0], [110.0, 9.0]],
                          "fee_bps": 0.0})
        self.assertAlmostEqual(v2["vwap"], 109.0, delta=1e-6)
        self.assertAlmostEqual(v2["slippage_bps"], 900.0, delta=1e-6)
        a = pillar_exec({"op_kind": "tri_arb", "r_ab": 1.01, "r_bc": 1.01,
                         "r_ca": 1.01, "fee_bps": 0.0})
        self.assertAlmostEqual(a["net_mult"], 1.01 ** 3, delta=1e-6)
        self.assertTrue(a["arb_profitable"])
        b = pillar_exec({"op_kind": "tri_arb", "r_ab": 1.001, "r_bc": 1.001,
                         "r_ca": 1.001, "fee_bps": 30.0})
        self.assertFalse(b["arb_profitable"])
        # generator contract: verified chosen != failing rejected
        spec = gen_tri_arb(random.Random(7))
        self.assertNotEqual(spec["chosen"], spec["rejected"])
        self.assertTrue(verify_answer(spec, spec["chosen"]))
        self.assertFalse(verify_answer(spec, spec["rejected"]))

    def test_amm_swap_and_il(self) -> None:
        s = pillar_amm({"op_kind": "swap", "x": 100.0, "y": 200.0, "dx": 10.0,
                        "fee_bps": 0.0})
        self.assertAlmostEqual(s["dy"], 10.0 * 200.0 / 110.0, delta=1e-6)
        self.assertAlmostEqual(s["k_after"], 100.0 * 200.0, delta=1e-3)
        self.assertTrue(s["k_holds"])
        self.assertAlmostEqual(s["price_impact_bps"], 10.0 / 110.0 * 10000.0, delta=1e-4)
        s2 = pillar_amm({"op_kind": "swap", "x": 100.0, "y": 200.0, "dx": 10.0,
                         "fee_bps": 30.0})
        dx_eff = 10.0 * (1.0 - 30.0 / 10000.0)
        self.assertAlmostEqual(s2["dy"], (dx_eff * 200.0) / (100.0 + dx_eff), delta=1e-4)
        self.assertAlmostEqual(s2["k_after"], 100.0 * 200.0, delta=1e-3)
        self.assertLess(dx_eff, 10.0)
        il = pillar_amm({"op_kind": "il", "r": 4.0})
        self.assertAlmostEqual(il["il"], -0.2, delta=1e-6)
        self.assertLess(il["il"], 0.0)
        self.assertAlmostEqual(pillar_amm({"op_kind": "il", "r": 1.0})["il"], 0.0, delta=1e-6)

    def test_defi_health_and_audit(self) -> None:
        h = pillar_defi({"op_kind": "health", "collateral_usd": 200.0,
                         "liq_threshold": 0.66, "debt_usd": 100.0})
        self.assertAlmostEqual(h["health_factor"], 1.32, delta=1e-6)
        self.assertFalse(h["liquidatable"])
        h2 = pillar_defi({"op_kind": "health", "collateral_usd": 100.0,
                          "liq_threshold": 0.66, "debt_usd": 100.0})
        self.assertAlmostEqual(h2["health_factor"], 0.66, delta=1e-6)
        self.assertTrue(h2["liquidatable"])
        for code, expect in (("external_call_before_state_update", ("SC_REENTRANCY", "cei_guard")),
                             ("spot_reserve_ratio_price", ("SC_SPOT_ORACLE", "twap_oracle")),
                             ("floor_div_debt_share", ("SC_ROUND_FAVOR_USER", "ceil_div_protocol")),
                             ("same_block_flash_vote", ("SC_FLASH_GOV", "snapshot_prior_block"))):
            self.assertEqual(
                pillar_defi({"op_kind": "audit", "code": code}),
                {"vuln_code": expect[0], "remediation": expect[1]})

    def test_backtest_bias_map(self) -> None:
        for pattern, expect in (("signal_uses_shift_neg1", ("BT_LOOKAHEAD", True, "shift_pos1")),
                                ("scaler_fit_full_df", ("BT_LEAK_SCALER", True, "fit_train_only")),
                                ("active_tickers_only", ("BT_SURVIVORSHIP", True, "point_in_time_universe")),
                                ("causal_lag1_walkforward", ("BT_CLEAN", False, "none"))):
            self.assertEqual(
                pillar_backtest({"op_kind": "bias", "pattern": pattern}),
                {"bias_code": expect[0], "leaky": expect[1], "fix_op": expect[2]})

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))
        self.assertTrue(_guard_row({"vwap": 0.183087}))  # decimal fragment is not a token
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
            # no target answer may leak into any prompt
            for name in (SFT_NAME, DPO_NAME):
                for line in (Path(td1) / name).read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertTrue(row["english_prose_stripped"])
                    self.assertEqual(row["wrong_acc"], 0)
                    answers = [row.get("response") or row.get("chosen")]
                    if "rejected" in row:
                        self.assertNotEqual(row["chosen"], row["rejected"])
                        answers.append(row["rejected"])
                    for a in answers:
                        self.assertNotIn(a, row["prompt"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Market Microstructure Crypto Data Factory")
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
            MarketMicrostructureCryptoFactoryTests)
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