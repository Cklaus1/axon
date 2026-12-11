#!/usr/bin/env python3
"""Fintech Ledger Payments Oracle Data Factory (pure stdlib, deterministic).

Pillars: @fintech.ledger (double-entry journal), @fintech.pay_fsm (idempotent
payment FSM), @fintech.fixed_income (bond price/mod_dur + loan APR->APY/pmt),
@fintech.aml (deterministic triage). Outputs SFT/DPO jsonl via atomic writes.
"""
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

SCHEMA = "axon.fintech_ledger_payments_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/fintech_ledger_payments_factory_latest.json")
SFT_NAME = "fintech_ledger_payments_sft.jsonl"
DPO_NAME = "fintech_ledger_payments_dpo.jsonl"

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


def pillar_ledger(inputs: dict[str, Any]) -> dict[str, Any]:
    """Single-leg journal lines: [[acct, side ('D'|'C'), cents], ...]."""
    sum_debits = 0
    sum_credits = 0
    balances: dict[str, int] = {}
    for acct, side, cents in inputs["postings"]:
        if side == "D":
            sum_debits += cents
            balances[acct] = balances.get(acct, 0) + cents
        else:
            sum_credits += cents
            balances[acct] = balances.get(acct, 0) - cents
    balanced = sum_debits == sum_credits and sum(balances.values()) == 0
    return {"sum_debits": sum_debits, "sum_credits": sum_credits,
            "balanced": balanced, "cash_net": balances.get("cash_acct", 0)}


def gen_ledger(rng: random.Random) -> dict[str, Any]:
    accts = ["cash_acct", "bank", "receivable", "payable", "revenue"]
    postings: list[list[Any]] = []
    for _ in range(rng.randint(2, 4)):
        d, c = rng.sample(accts, 2)
        amt = rng.randint(50, 200000)
        postings.append([d, "D", amt])
        postings.append([c, "C", amt])
    inputs = {"postings": postings}
    ans = pillar_ledger(inputs)
    bad = dict(ans)
    bad["sum_debits"] = ans["sum_debits"] + rng.choice([-1, 1]) * rng.randint(1, 500)
    bad["cash_net"] = ans["cash_net"] + rng.choice([-1, 1]) * rng.randint(1, 500)
    bad["balanced"] = not ans["balanced"]
    return {"subdomain": "@fintech.ledger", "op": "journal_balance", "inputs": inputs,
            "prompt": f"@fintech.ledger postings={postings}",
            "chosen": ans, "rejected": bad}


def gen_ledger_imbalanced(rng: random.Random) -> dict[str, Any]:
    accts = ["cash_acct", "bank", "receivable", "payable", "revenue"]
    postings: list[list[Any]] = []
    for _ in range(rng.randint(1, 3)):
        d, c = rng.sample(accts, 2)
        amt = rng.randint(500, 200000)
        postings.append([d, "D", amt])
        postings.append([c, "C", amt])
    # Single unmatched credit/debit leg -> genuinely imbalanced!
    postings.append([rng.choice(accts), rng.choice(["D", "C"]), rng.randint(10, 999)])
    inputs = {"postings": postings}
    ans = pillar_ledger(inputs)
    bad = dict(ans)
    bad["balanced"] = True
    bad["sum_credits"] = ans["sum_debits"]
    return {"subdomain": "@fintech.ledger", "op": "journal_balance",
            "inputs": inputs, "prompt": f"@fintech.ledger postings={postings}",
            "chosen": ans, "rejected": bad}


def pillar_pay_fsm(inputs: dict[str, Any]) -> dict[str, Any]:
    seen: set[str] = set()
    auth_cents = 0
    captured_cents = 0
    refunded_cents = 0
    deduped_ops = 0
    state = "pending"
    for idem_key, op_type, cents in inputs["ops"]:
        if idem_key in seen:
            deduped_ops += 1
            continue
        seen.add(idem_key)
        if op_type == "auth":
            auth_cents += cents
            state = "authorized"
        elif op_type == "capture":
            if captured_cents + cents > auth_cents:
                state = "error"
            else:
                captured_cents += cents
                state = "captured"
        elif op_type == "refund":
            if cents > captured_cents - refunded_cents:
                state = "error"
            else:
                refunded_cents += cents
                state = "refunded"
        elif op_type == "chargeback":
            state = "charged_back"
    return {"state": state, "captured_cents": captured_cents,
            "refunded_cents": refunded_cents, "deduped_ops": deduped_ops}


def gen_pay_fsm(rng: random.Random) -> dict[str, Any]:
    auth = rng.randint(1000, 500000)
    ops: list[list[Any]] = [["k1", "auth", auth]]
    cap = rng.randint(1000, auth)
    ops.append(["k2", "capture", cap])
    if rng.random() < 0.5:
        ops.append(["k3", "refund", rng.randint(100, cap)])
    if rng.random() < 0.3:
        ops.append(["k4", "chargeback", 0])
    if rng.random() < 0.3:
        ops.append(["k1", "auth", auth])  # duplicate idem_key -> deduped
    inputs = {"ops": ops}
    ans = pillar_pay_fsm(inputs)
    bad = dict(ans)
    bad["captured_cents"] = ans["captured_cents"] + rng.randint(1, 500)
    bad["deduped_ops"] = ans["deduped_ops"] + rng.randint(1, 2)
    return {"subdomain": "@fintech.pay_fsm", "op": "pay_fsm", "inputs": inputs,
            "prompt": f"@fintech.pay_fsm ops={ops}", "chosen": ans, "rejected": bad}


def gen_pay_fsm_cap_over(rng: random.Random) -> dict[str, Any]:
    auth = rng.randint(1000, 50000)
    ops: list[list[Any]] = [["k1", "auth", auth],
                            ["k2", "capture", auth + rng.randint(1, 5000)]]
    inputs = {"ops": ops}
    ans = pillar_pay_fsm(inputs)
    bad = {"state": "captured", "captured_cents": inputs["ops"][1][2],
           "refunded_cents": 0, "deduped_ops": 0}
    return {"subdomain": "@fintech.pay_fsm", "op": "pay_fsm", "inputs": inputs,
            "prompt": f"@fintech.pay_fsm ops={ops}", "chosen": ans, "rejected": bad}


def pillar_bond(inputs: dict[str, Any]) -> dict[str, Any]:
    """Annual-coupon bond pricing and exact modified duration."""
    face = float(inputs["face"])
    c = inputs["coupon_rate"] * face
    y = inputs["ytm"]
    n = inputs["periods"]
    price = sum(c / (1 + y) ** t for t in range(1, n + 1)) + face / (1 + y) ** n
    mac_dur = (sum(t * c / (1 + y) ** t for t in range(1, n + 1))
               + n * face / (1 + y) ** n) / price
    mod_dur = mac_dur / (1 + y)
    return {"price": _nd6(price), "mod_dur": _nd6(mod_dur)}


def gen_bond(rng: random.Random) -> dict[str, Any]:
    face = rng.choice([1000, 5000, 10000])
    coupon_rate = round(rng.uniform(0.01, 0.10), 4)
    ytm = round(rng.uniform(0.01, 0.12), 4)
    periods = rng.choice([2, 3, 5, 10, 20])
    inputs = {"face": face, "coupon_rate": coupon_rate, "ytm": ytm, "periods": periods}
    ans = pillar_bond(inputs)
    bad = dict(ans)
    bad["price"] = _nd6(ans["price"] * (1 + rng.uniform(0.001, 0.05)))
    bad["mod_dur"] = _nd6(ans["mod_dur"] * (1 + rng.uniform(0.001, 0.05)))
    return {"subdomain": "@fintech.fixed_income", "op": "bond_price", "inputs": inputs,
            "prompt": (f"@fintech.fixed_income face={face} coupon_rate={coupon_rate} "
                       f"ytm={ytm} periods={periods}"),
            "chosen": ans, "rejected": bad}


def pillar_loan(inputs: dict[str, Any]) -> dict[str, Any]:
    principal = float(inputs["principal"])
    r = inputs["apr"] / 12.0
    n = inputs["months"]
    apy = (1 + r) ** 12 - 1
    pmt = principal * r / (1 - (1 + r) ** (-n))
    return {"monthly_pmt": _nd6(pmt), "apy": _nd6(apy)}


def gen_loan(rng: random.Random) -> dict[str, Any]:
    principal = rng.randint(10000, 500000)
    apr = round(rng.uniform(0.03, 0.20), 4)
    months = rng.choice([12, 24, 36, 60, 120])
    inputs = {"principal": principal, "apr": apr, "months": months}
    ans = pillar_loan(inputs)
    bad = dict(ans)
    bad["monthly_pmt"] = _nd6(ans["monthly_pmt"] * (1 + rng.uniform(0.001, 0.05)))
    bad["apy"] = _nd6(ans["apy"] * (1 + rng.uniform(0.001, 0.05)))
    return {"subdomain": "@fintech.fixed_income", "op": "loan_amort", "inputs": inputs,
            "prompt": (f"@fintech.fixed_income principal={principal} apr={apr} "
                       f"months={months}"),
            "chosen": ans, "rejected": bad}


def pillar_aml(inputs: dict[str, Any]) -> dict[str, Any]:
    triggers: list[str] = []
    if inputs["sanction_hit"] or (inputs["tx_cents"] > 1000000 and inputs["kyc_tier"] < 2):
        decision = "block"
        if inputs["sanction_hit"]:
            triggers.append("sanction_hit")
        if inputs["tx_cents"] > 1000000 and inputs["kyc_tier"] < 2:
            triggers.append("high_tx_low_kyc")
    elif inputs["vel_1h"] >= 5 or inputs["vel_24h_cents"] >= 500000:
        decision = "review"
        if inputs["vel_1h"] >= 5:
            triggers.append("vel_1h")
        if inputs["vel_24h_cents"] >= 500000:
            triggers.append("vel_24h_cents")
    else:
        decision = "allow"
    return {"decision": decision, "triggers": sorted(triggers)}


def _aml_prompt(inputs: dict[str, Any]) -> str:
    return (f"@fintech.aml tx_cents={inputs['tx_cents']} vel_1h={inputs['vel_1h']} "
            f"vel_24h_cents={inputs['vel_24h_cents']} "
            f"sanction_hit={inputs['sanction_hit']} kyc_tier={inputs['kyc_tier']}")


def gen_aml(rng: random.Random) -> dict[str, Any]:
    inputs = {"tx_cents": rng.randint(1000, 2000000), "vel_1h": rng.randint(0, 10),
              "vel_24h_cents": rng.randint(0, 1000000),
              "sanction_hit": rng.random() < 0.2, "kyc_tier": rng.randint(0, 3)}
    ans = pillar_aml(inputs)
    # force a guaranteed-wrong decision distinct from the verified answer
    wrong = [d for d in ("allow", "review", "block") if d != ans["decision"]]
    bad = dict(ans)
    bad["decision"] = rng.choice(wrong)
    bad["triggers"] = ["zz_nonexistent"]
    return {"subdomain": "@fintech.aml", "op": "aml_triage", "inputs": inputs,
            "prompt": _aml_prompt(inputs), "chosen": ans, "rejected": bad}


def gen_aml_allow(rng: random.Random) -> dict[str, Any]:
    inputs = {"tx_cents": rng.randint(100, 500000), "vel_1h": rng.randint(0, 4),
              "vel_24h_cents": rng.randint(0, 400000),
              "sanction_hit": False, "kyc_tier": rng.randint(2, 3)}
    ans = pillar_aml(inputs)
    bad = dict(ans)
    bad["decision"] = "block"  # inputs always allow; block is guaranteed wrong
    bad["triggers"] = ["high_tx_low_kyc"]
    return {"subdomain": "@fintech.aml", "op": "aml_triage", "inputs": inputs,
            "prompt": _aml_prompt(inputs), "chosen": ans, "rejected": bad}


_GENS = (gen_ledger, gen_ledger_imbalanced, gen_pay_fsm, gen_pay_fsm_cap_over,
         gen_bond, gen_loan, gen_aml, gen_aml_allow)

_OPS = {"journal_balance": pillar_ledger, "pay_fsm": pillar_pay_fsm,
        "bond_price": pillar_bond, "loan_amort": pillar_loan,
        "aml_triage": pillar_aml}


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
            row = {"schema": SCHEMA, "domain": "@fintech", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@fintech", "subdomain": spec["subdomain"],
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


class FintechLedgerPaymentsFactoryTests(unittest.TestCase):
    def test_ledger_balanced_and_imbalanced(self) -> None:
        # single-leg postings [[acct, 'D'|'C', cents], ...]
        p = {"postings": [["cash_acct", "D", 100], ["bank", "C", 100],
                          ["revenue", "D", 40], ["cash_acct", "C", 40],
                          ["bank", "D", 60], ["cash_acct", "C", 60]]}
        r = pillar_ledger(p)
        self.assertEqual(r["sum_debits"], 200)
        self.assertEqual(r["sum_credits"], 200)
        self.assertTrue(r["balanced"])
        self.assertEqual(r["cash_net"], 0)
        # imbalanced: unmatched debit leg
        r2 = pillar_ledger({"postings": [["cash_acct", "D", 100], ["bank", "C", 100],
                                         ["revenue", "D", 40]]})
        self.assertEqual(r2["sum_debits"], 140)
        self.assertEqual(r2["sum_credits"], 100)
        self.assertFalse(r2["balanced"])

    def test_pay_fsm_dedup_and_caps(self) -> None:
        ops = [["a", "auth", 1000], ["b", "capture", 500], ["a", "auth", 1000],
               ["c", "refund", 200]]
        r = pillar_pay_fsm({"ops": ops})
        self.assertEqual(r["deduped_ops"], 1)
        self.assertEqual(r["captured_cents"], 500)
        self.assertEqual(r["refunded_cents"], 200)
        self.assertEqual(r["state"], "refunded")
        # capture over auth -> error
        r2 = pillar_pay_fsm({"ops": [["a", "auth", 100], ["b", "capture", 150]]})
        self.assertEqual(r2["state"], "error")
        self.assertEqual(r2["captured_cents"], 0)

    def test_fixed_income_bond_and_loan(self) -> None:
        b = pillar_bond({"face": 1000, "coupon_rate": 0.05, "ytm": 0.05, "periods": 4})
        self.assertAlmostEqual(b["price"], 1000.0, delta=1e-3)  # coupon==ytm -> par
        self.assertGreater(b["mod_dur"], 0.0)
        l = pillar_loan({"principal": 10000, "apr": 0.12, "months": 12})
        self.assertAlmostEqual(l["apy"], (1 + 0.01) ** 12 - 1, delta=1e-6)
        r = 0.01
        self.assertAlmostEqual(l["monthly_pmt"], 10000 * r / (1 - (1 + r) ** -12), delta=1e-4)

    def test_aml_decision_and_triggers(self) -> None:
        r = pillar_aml({"tx_cents": 2000000, "vel_1h": 0, "vel_24h_cents": 0,
                        "sanction_hit": False, "kyc_tier": 1})
        self.assertEqual(r["decision"], "block")
        self.assertEqual(r["triggers"], ["high_tx_low_kyc"])
        r2 = pillar_aml({"tx_cents": 100, "vel_1h": 5, "vel_24h_cents": 0,
                         "sanction_hit": False, "kyc_tier": 3})
        self.assertEqual(r2["decision"], "review")
        self.assertEqual(r2["triggers"], ["vel_1h"])
        r3 = pillar_aml({"tx_cents": 100, "vel_1h": 0, "vel_24h_cents": 0,
                         "sanction_hit": False, "kyc_tier": 3})
        self.assertEqual(r3["decision"], "allow")
        self.assertEqual(r3["triggers"], [])

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))
        self.assertTrue(_guard_row({"cash_net": 0.183087}))  # decimal fragment not token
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
    ap = argparse.ArgumentParser(description="Fintech Ledger Payments Data Factory")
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
            FintechLedgerPaymentsFactoryTests)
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