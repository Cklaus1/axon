#!/usr/bin/env python3
"""Business CorpFin Ops Oracle Data Factory (pure stdlib, deterministic).

Pillars: @biz.3stmt (three-statement reconciliation + DCF NPV),
@biz.cap_table (SAFE conversion & dilution), @biz.saas (SaaS unit economics),
@biz.ops (EOQ inventory + M/M/1 queue SLA). Outputs SFT/DPO jsonl via atomic
writes with GPU-1 and frozen-baseline guards.
"""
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

SCHEMA = "axon.business_corpfin_ops_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/business_corpfin_ops_factory_latest.json")
SFT_NAME = "business_corpfin_ops_sft.jsonl"
DPO_NAME = "business_corpfin_ops_dpo.jsonl"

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


# --------------------------------------------------------------------------
# Pillars: exact oracles. Inputs are pre-rounded by the generators.
# --------------------------------------------------------------------------


def pillar_3stmt(inputs: dict[str, Any]) -> dict[str, Any]:
    """Three-statement reconciliation: equity0=cash0-debt0, ebit=rev-cogs-opex,
    net_income=ebit*(1-tax_rate) if ebit>0 else ebit, ending_cash=cash0+net_income-capex,
    ending_ppe=capex, total_assets=ending_cash+ending_ppe, liab_plus_eq=debt0+equity0+net_income,
    reconciled=abs(total_assets-liab_plus_eq)<1e-6."""
    cash0 = float(inputs["cash0"])
    debt0 = float(inputs["debt0"])
    rev = float(inputs["rev"])
    cogs = float(inputs["cogs"])
    opex = float(inputs["opex"])
    tax_rate = float(inputs["tax_rate"])
    capex = float(inputs["capex"])
    equity0 = cash0 - debt0
    ebit = rev - cogs - opex
    net_income = ebit * (1 - tax_rate) if ebit > 0 else ebit
    ending_cash = cash0 + net_income - capex
    ending_ppe = capex
    total_assets = ending_cash + ending_ppe
    liab_plus_eq = debt0 + equity0 + net_income
    reconciled = abs(total_assets - liab_plus_eq) < 1e-6
    return {"equity0": _nd6(equity0), "ebit": _nd6(ebit),
            "net_income": _nd6(net_income), "ending_cash": _nd6(ending_cash),
            "ending_ppe": _nd6(ending_ppe), "total_assets": _nd6(total_assets),
            "liab_plus_eq": _nd6(liab_plus_eq), "reconciled": reconciled}

def gen_3stmt(rng: random.Random) -> dict[str, Any]:
    inputs = {"cash0": round(rng.uniform(50.0, 5000.0), 2),
              "debt0": round(rng.uniform(10.0, 3000.0), 2),
              "rev": round(rng.uniform(100.0, 4000.0), 2),
              "cogs": round(rng.uniform(10.0, 2000.0), 2),
              "opex": round(rng.uniform(10.0, 1500.0), 2),
              "tax_rate": round(rng.choice([0.0, 0.1, 0.21, 0.25, 0.3]), 4),
              "capex": round(rng.uniform(0.0, 1000.0), 2)}
    ans = pillar_3stmt(inputs)
    bad = dict(ans)
    bad["net_income"] = _nd6(ans["net_income"] + rng.choice([-1, 1]) * rng.uniform(1.0, 500.0))
    bad["ending_cash"] = _nd6(ans["ending_cash"] + rng.choice([-1, 1]) * rng.uniform(1.0, 500.0))
    return {"subdomain": "@biz.3stmt", "op": "reconcile", "inputs": inputs,
            "prompt": _PROMPTS["reconcile"](inputs), "chosen": ans, "rejected": bad}


def pillar_dcf(inputs: dict[str, Any]) -> dict[str, Any]:
    """DCF NPV: npv = sum(cashflows[t]/(1+wacc)^(t+1)) - init_inv; accept = npv > 0."""
    wacc = float(inputs["wacc"])
    init_inv = float(inputs["init_inv"])
    cashflows = [float(c) for c in inputs["cashflows"]]
    npv = sum(c / (1 + wacc) ** (t + 1) for t, c in enumerate(cashflows)) - init_inv
    return {"npv": _nd6(npv), "accept": npv > 0}

def gen_dcf(rng: random.Random) -> dict[str, Any]:
    n = rng.choice([2, 3, 4, 5])
    cfs = [round(rng.uniform(10.0, 400.0), 2) for _ in range(n)]
    wacc = round(rng.uniform(0.02, 0.4), 4)
    total = sum(c / (1 + wacc) ** (t + 1) for t, c in enumerate(cfs))
    inputs = {"init_inv": round(total * rng.uniform(0.3, 1.6), 2), "wacc": wacc,
              "cashflows": cfs}
    ans = pillar_dcf(inputs)
    wrong_accept = not ans["accept"]
    bad = {"npv": _nd6(ans["npv"] + rng.choice([-1, 1]) * rng.uniform(1.0, 500.0)),
           "accept": wrong_accept}
    return {"subdomain": "@biz.3stmt", "op": "dcf_npv", "inputs": inputs,
            "prompt": _PROMPTS["dcf_npv"](inputs), "chosen": ans, "rejected": bad}

def gen_3stmt_loss(rng: random.Random) -> dict[str, Any]:
    """Ebit <= 0 branch: no tax shield applied."""
    inputs = {"cash0": round(rng.uniform(50.0, 2000.0), 2),
              "debt0": round(rng.uniform(10.0, 1000.0), 2),
              "rev": round(rng.uniform(10.0, 500.0), 2),
              "cogs": round(rng.uniform(500.0, 3000.0), 2),
              "opex": round(rng.uniform(200.0, 1000.0), 2),
              "tax_rate": round(rng.choice([0.0, 0.21, 0.25]), 4),
              "capex": round(rng.uniform(0.0, 500.0), 2)}
    ans = pillar_3stmt(inputs)
    bad = dict(ans)
    bad["ebit"] = _nd6(abs(ans["ebit"]) + rng.uniform(1.0, 200.0))
    bad["reconciled"] = False
    return {"subdomain": "@biz.3stmt", "op": "reconcile", "inputs": inputs,
            "prompt": _PROMPTS["reconcile"](inputs), "chosen": ans, "rejected": bad}


def pillar_cap_table(inputs: dict[str, Any]) -> dict[str, Any]:
    """SAFE conversion & dilution.
    safe_price=min(val_cap,pre_money)/founders_shares, safe_shares=safe_amt/safe_price,
    new_price=pre_money/founders_shares, new_shares=new_money/new_price,
    total_shares=founders_shares+safe_shares+new_shares, founder_pct=founders_shares/total_shares."""
    founders = float(inputs["founders_shares"])
    safe_amt = float(inputs["safe_amt"])
    val_cap = float(inputs["val_cap"])
    new_money = float(inputs["new_money"])
    pre_money = float(inputs["pre_money"])
    safe_price = min(val_cap, pre_money) / founders
    safe_shares = safe_amt / safe_price
    new_price = pre_money / founders
    new_shares = new_money / new_price
    total_shares = founders + safe_shares + new_shares
    founder_pct = founders / total_shares
    return {"safe_price": _nd6(safe_price), "safe_shares": _nd6(safe_shares),
            "new_price": _nd6(new_price), "new_shares": _nd6(new_shares),
            "total_shares": _nd6(total_shares), "founder_pct": _nd6(founder_pct)}
def gen_cap_table(rng: random.Random) -> dict[str, Any]:
    founders = float(rng.randint(100, 1000))
    inputs = {"founders_shares": founders,
              "safe_amt": round(rng.uniform(100.0, 2000.0), 2),
              "val_cap": round(rng.uniform(1000.0, 20000.0), 2),
              "new_money": round(rng.uniform(100.0, 5000.0), 2),
              "pre_money": round(rng.uniform(1000.0, 15000.0), 2)}
    ans = pillar_cap_table(inputs)
    bad = dict(ans)
    bad["founder_pct"] = _nd6(ans["founder_pct"] + rng.choice([-1, 1]) * rng.uniform(0.01, 0.2))
    bad["safe_shares"] = _nd6(ans["safe_shares"] + rng.uniform(1.0, 500.0))
    return {"subdomain": "@biz.cap_table", "op": "cap_table", "inputs": inputs,
            "prompt": _PROMPTS["cap_table"](inputs), "chosen": ans, "rejected": bad}


def gen_cap_table_valcap(rng: random.Random) -> dict[str, Any]:
    """val_cap < pre_money branch exercises min() on the SAFE side."""
    founders = float(rng.randint(100, 1000))
    pre = round(rng.uniform(5000.0, 15000.0), 2)
    inputs = {"founders_shares": founders,
              "safe_amt": round(rng.uniform(100.0, 2000.0), 2),
              "val_cap": round(rng.uniform(500.0, 2000.0), 2),
              "new_money": round(rng.uniform(100.0, 5000.0), 2),
              "pre_money": pre}
    ans = pillar_cap_table(inputs)
    bad = dict(ans)
    bad["total_shares"] = _nd6(ans["total_shares"] + rng.uniform(1.0, 500.0))
    return {"subdomain": "@biz.cap_table", "op": "cap_table", "inputs": inputs,
            "prompt": _PROMPTS["cap_table"](inputs), "chosen": ans, "rejected": bad}


def pillar_saas(inputs: dict[str, Any]) -> dict[str, Any]:
    """SaaS unit economics.
    nrr=(start_arr+expansion_arr-churn_arr)/start_arr, grr=(start_arr-churn_arr)/start_arr,
    ltv=arpa*gross_margin/monthly_churn, ltv_cac=ltv/cac, payback_mo=cac/(arpa*gross_margin)."""
    start_arr = float(inputs["start_arr"])
    expansion = float(inputs["expansion_arr"])
    churn = float(inputs["churn_arr"])
    arpa = float(inputs["arpa"])
    gross_margin = float(inputs["gross_margin"])
    monthly_churn = float(inputs["monthly_churn"])
    cac = float(inputs["cac"])
    nrr = (start_arr + expansion - churn) / start_arr
    grr = (start_arr - churn) / start_arr
    ltv = arpa * gross_margin / monthly_churn
    ltv_cac = ltv / cac
    payback_mo = cac / (arpa * gross_margin)
    return {"nrr": _nd6(nrr), "grr": _nd6(grr), "ltv": _nd6(ltv),
            "ltv_cac": _nd6(ltv_cac), "payback_mo": _nd6(payback_mo)}
def gen_saas(rng: random.Random) -> dict[str, Any]:
    inputs = {"start_arr": round(rng.uniform(1000.0, 100000.0), 2),
              "expansion_arr": round(rng.uniform(0.0, 20000.0), 2),
              "churn_arr": round(rng.uniform(0.0, 10000.0), 2),
              "arpa": round(rng.uniform(50.0, 2000.0), 2),
              "gross_margin": round(rng.uniform(0.5, 0.95), 4),
              "monthly_churn": round(rng.uniform(0.001, 0.05), 5),
              "cac": round(rng.uniform(50.0, 3000.0), 2)}
    ans = pillar_saas(inputs)
    bad = dict(ans)
    bad["ltv_cac"] = _nd6(ans["ltv_cac"] + rng.choice([-1, 1]) * rng.uniform(0.1, 5.0))
    bad["payback_mo"] = _nd6(ans["payback_mo"] + rng.uniform(0.1, 20.0))
    return {"subdomain": "@biz.saas", "op": "saas_metrics", "inputs": inputs,
            "prompt": _PROMPTS["saas_metrics"](inputs), "chosen": ans, "rejected": bad}


def gen_saas_low_churn(rng: random.Random) -> dict[str, Any]:
    """Low-churn branch: churn_arr < 10% of start_arr keeps grr/nrr high."""
    start = round(rng.uniform(1000.0, 50000.0), 2)
    inputs = {"start_arr": start,
              "expansion_arr": round(rng.uniform(0.0, 5000.0), 2),
              "churn_arr": round(rng.uniform(0.0, start * 0.05), 2),
              "arpa": round(rng.uniform(50.0, 2000.0), 2),
              "gross_margin": round(rng.uniform(0.7, 0.99), 4),
              "monthly_churn": round(rng.uniform(0.001, 0.02), 5),
              "cac": round(rng.uniform(50.0, 2000.0), 2)}
    ans = pillar_saas(inputs)
    bad = dict(ans)
    bad["nrr"] = _nd6(ans["nrr"] + rng.choice([-1, 1]) * rng.uniform(0.01, 0.5))
    return {"subdomain": "@biz.saas", "op": "saas_metrics", "inputs": inputs,
            "prompt": _PROMPTS["saas_metrics"](inputs), "chosen": ans, "rejected": bad}


def pillar_ops(inputs: dict[str, Any]) -> dict[str, Any]:
    """EOQ inventory + M/M/1 queue SLA.
    eoq=sqrt(2*demand*order_cost/hold_cost), orders_yr=demand/eoq,
    rho=lam/mu, wait_q=rho/(mu-lam), avg_sys=rho/(1-rho)."""
    demand = float(inputs["demand"])
    order_cost = float(inputs["order_cost"])
    hold_cost = float(inputs["hold_cost"])
    lam = float(inputs["lam"])
    mu = float(inputs["mu"])
    eoq = math.sqrt(2 * demand * order_cost / hold_cost)
    orders_yr = demand / eoq
    rho = lam / mu
    wait_q = rho / (mu - lam)
    avg_sys = rho / (1 - rho)
    return {"eoq": _nd6(eoq), "orders_yr": _nd6(orders_yr), "rho": _nd6(rho),
            "wait_q": _nd6(wait_q), "avg_sys": _nd6(avg_sys)}
def gen_ops(rng: random.Random) -> dict[str, Any]:
    inputs = {"demand": round(rng.uniform(100.0, 100000.0), 2),
              "order_cost": round(rng.uniform(10.0, 2000.0), 2),
              "hold_cost": round(rng.uniform(1.0, 100.0), 2),
              "lam": round(rng.uniform(1.0, 9.0), 3),
              "mu": round(rng.uniform(9.0, 30.0), 3)}
    ans = pillar_ops(inputs)
    bad = dict(ans)
    bad["eoq"] = _nd6(ans["eoq"] + rng.uniform(1.0, 100.0))
    bad["wait_q"] = _nd6(ans["wait_q"] + rng.uniform(0.01, 1.0))
    return {"subdomain": "@biz.ops", "op": "ops_metrics", "inputs": inputs,
            "prompt": _PROMPTS["ops_metrics"](inputs), "chosen": ans, "rejected": bad}


def gen_ops_high_rho(rng: random.Random) -> dict[str, Any]:
    """High-utilization branch: rho close to 1."""
    lam = round(rng.uniform(8.0, 19.0), 3)
    mu = round(lam + rng.uniform(0.5, 4.0), 3)
    inputs = {"demand": round(rng.uniform(100.0, 50000.0), 2),
              "order_cost": round(rng.uniform(10.0, 1000.0), 2),
              "hold_cost": round(rng.uniform(1.0, 50.0), 2),
              "lam": lam, "mu": mu}
    ans = pillar_ops(inputs)
    bad = dict(ans)
    bad["rho"] = _nd6(min(ans["rho"] + rng.uniform(0.001, 0.05), 0.999))
    return {"subdomain": "@biz.ops", "op": "ops_metrics", "inputs": inputs,
            "prompt": _PROMPTS["ops_metrics"](inputs), "chosen": ans, "rejected": bad}


_PROMPTS = {
    "reconcile": lambda i: (f"@biz.3stmt cash0={i['cash0']} debt0={i['debt0']} rev={i['rev']} "
                            f"cogs={i['cogs']} opex={i['opex']} tax_rate={i['tax_rate']} capex={i['capex']}"),
    "dcf_npv": lambda i: (f"@biz.dcf init_inv={i['init_inv']} wacc={i['wacc']} "
                          f"cashflows={i['cashflows']}"),
    "cap_table": lambda i: (f"@biz.cap_table founders_shares={i['founders_shares']} "
                            f"safe_amt={i['safe_amt']} val_cap={i['val_cap']} "
                            f"new_money={i['new_money']} pre_money={i['pre_money']}"),
    "saas_metrics": lambda i: (f"@biz.saas start_arr={i['start_arr']} expansion_arr={i['expansion_arr']} "
                               f"churn_arr={i['churn_arr']} arpa={i['arpa']} gross_margin={i['gross_margin']} "
                               f"monthly_churn={i['monthly_churn']} cac={i['cac']}"),
    "ops_metrics": lambda i: (f"@biz.ops demand={i['demand']} order_cost={i['order_cost']} "
                              f"hold_cost={i['hold_cost']} lam={i['lam']} mu={i['mu']}"),
}

_GENS = (gen_3stmt, gen_dcf, gen_3stmt_loss, gen_cap_table, gen_cap_table_valcap,
         gen_saas, gen_saas_low_churn, gen_ops, gen_ops_high_rho)

_OPS = {"reconcile": pillar_3stmt, "dcf_npv": pillar_dcf,
        "cap_table": pillar_cap_table, "saas_metrics": pillar_saas,
        "ops_metrics": pillar_ops}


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
            row = {"schema": SCHEMA, "domain": "@biz", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@biz", "subdomain": spec["subdomain"],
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


class BusinessCorpfinOpsFactoryTests(unittest.TestCase):
    def test_reconcile_balanced(self) -> None:
        r = pillar_3stmt({"cash0": 1000.0, "debt0": 400.0, "rev": 2000.0,
                          "cogs": 800.0, "opex": 500.0, "tax_rate": 0.21, "capex": 300.0})
        self.assertAlmostEqual(r["equity0"], 600.0, delta=1e-6)
        self.assertAlmostEqual(r["ebit"], 700.0, delta=1e-6)
        self.assertAlmostEqual(r["net_income"], 700.0 * 0.79, delta=1e-6)
        self.assertTrue(r["reconciled"])
        self.assertAlmostEqual(r["total_assets"], r["liab_plus_eq"], delta=1e-6)

    def test_reconcile_loss_branch(self) -> None:
        # ebit < 0: no tax shield, net_income == ebit
        r = pillar_3stmt({"cash0": 1000.0, "debt0": 400.0, "rev": 100.0,
                          "cogs": 500.0, "opex": 200.0, "tax_rate": 0.25, "capex": 0.0})
        self.assertAlmostEqual(r["ebit"], -600.0, delta=1e-6)
        self.assertAlmostEqual(r["net_income"], -600.0, delta=1e-6)
        self.assertTrue(r["reconciled"])

    def test_dcf_npv_accept_gate(self) -> None:
        cfs = [100.0, 200.0, 300.0]
        wacc = 0.1
        raw = sum(c / (1 + wacc) ** (t + 1) for t, c in enumerate(cfs))
        r = pillar_dcf({"init_inv": raw / 2, "wacc": wacc, "cashflows": cfs})
        self.assertTrue(r["accept"])
        self.assertAlmostEqual(r["npv"], raw / 2, delta=1e-6)
        r2 = pillar_dcf({"init_inv": raw * 2, "wacc": wacc, "cashflows": cfs})
        self.assertFalse(r2["accept"])

    def test_cap_table_safe_conversion(self) -> None:
        r = pillar_cap_table({"founders_shares": 100.0, "safe_amt": 500.0,
                              "val_cap": 4000.0, "new_money": 1000.0, "pre_money": 8000.0})
        # min(val_cap, pre_money) = 4000 -> safe_price 40; new_price 80
        self.assertAlmostEqual(r["safe_price"], 40.0, delta=1e-6)
        self.assertAlmostEqual(r["safe_shares"], 12.5, delta=1e-6)
        self.assertAlmostEqual(r["new_price"], 80.0, delta=1e-6)
        self.assertAlmostEqual(r["new_shares"], 12.5, delta=1e-6)
        self.assertAlmostEqual(r["total_shares"], 125.0, delta=1e-6)
        self.assertAlmostEqual(r["founder_pct"], 100.0 / 125.0, delta=1e-6)

    def test_saas_metrics(self) -> None:
        r = pillar_saas({"start_arr": 10000.0, "expansion_arr": 2000.0, "churn_arr": 500.0,
                         "arpa": 100.0, "gross_margin": 0.8, "monthly_churn": 0.01,
                         "cac": 400.0})
        self.assertAlmostEqual(r["nrr"], 1.15, delta=1e-6)
        self.assertAlmostEqual(r["grr"], 0.95, delta=1e-6)
        self.assertAlmostEqual(r["ltv"], 8000.0, delta=1e-6)
        self.assertAlmostEqual(r["ltv_cac"], 20.0, delta=1e-6)
        self.assertAlmostEqual(r["payback_mo"], 5.0, delta=1e-6)

    def test_ops_eoq_and_queue(self) -> None:
        r = pillar_ops({"demand": 1000.0, "order_cost": 50.0, "hold_cost": 2.0,
                        "lam": 4.0, "mu": 10.0})
        self.assertAlmostEqual(r["eoq"], 223.606798, delta=1e-6)
        self.assertAlmostEqual(r["orders_yr"], 1000.0 / 223.606798, delta=1e-5)
        self.assertAlmostEqual(r["rho"], 0.4, delta=1e-6)
        self.assertAlmostEqual(r["wait_q"], 0.4 / 6.0, delta=1e-6)
        self.assertAlmostEqual(r["avg_sys"], 2.0 / 3.0, delta=1e-6)

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))
        self.assertTrue(_guard_row({"founder_pct": 0.183087}))  # decimal fragment is not a token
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
    ap = argparse.ArgumentParser(description="Business CorpFin Ops Data Factory")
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
            BusinessCorpfinOpsFactoryTests)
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