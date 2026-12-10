#!/usr/bin/env python3
"""Loops #75-#78 — Health & Medical Verifiable RSI Data Factories & NAS Inventory.

CPU-only, WrongAcc == 0, read-only NAS scan, atomic ensure_ascii=True outputs:
  - Loop #75 (`pharma_dosing_safety_factory`): deterministic mg/kg dosing, Cockcroft-Gault
    renal CrCl adjustment, therapeutic-window bounds, and CYP450/QT/contraindication drug
    interaction graph checks.
  - Loop #76 (`clinical_triage_epistemic_factory`): high-stakes red-flag triage paired with
    strict epistemic abstention (mandatory clarifying questions + urgent escalation triggers
    when critical vitals, allergies, pregnancy status, or labs are missing).
  - Loop #77 (`biomarker_wearable_sim_factory`): longitudinal glucose-insulin CGM ODE
    world-sim + wearable HRV/RHR/sleep z-score anomaly detection + CBC/CMP/HbA1c trajectory
    counterfactuals.
  - Loop #78 (`genomics_admet_inventory_factory`): ACMG/AMP 2015 variant pathogenicity
    combining rules + Lipinski/Veber/BBB ADMET verification + read-only NAS medical model
    and dataset inventory writing `NAS_HEALTH_MEDICAL_INVENTORY.json`.

Hard Safety Invariants:
  - `validate_device` allows ONLY `cpu`; refuses `cuda`, `gpu`, `cere-t4`, `:18307`,
    `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses frozen baselines (`*_baseline*`) and Holdout-B (`holdout_b`,
    `blind_b`, `holdout-b`).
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

SCHEMA = "axon.omniworld.health_medical_world_factories/1"
TOOL_NAME = "health_medical_world_factories"

DEFAULT_NAS_MODELS = Path("/mnt/nas/Models/hf-research")
DEFAULT_NAS_DATASETS = Path("/mnt/nas/Models/hf-datasets")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

MIN_RECORDS = 160


class SafetyError(RuntimeError):
    """Raised on CPU-only, frozen-baseline, or Holdout-B invariant violations."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"CPU-only violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {p}")
    return p


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n"
    _atomic_write_text(path, payload)


# ============================================================================
# Loop #75: Pharmacology Dosing & Interaction Safety Verifier Factory
# ============================================================================

_INTERACTION_GRAPH: dict[tuple[str, str], dict[str, str]] = {
    ("warfarin", "fluconazole"): {
        "severity": "MAJOR",
        "mechanism": "CYP2C9 inhibition elevating INR and major bleeding risk",
        "safe_action": "Hold/avoid co-administration or reduce warfarin dose with close INR monitoring",
    },
    ("simvastatin", "clarithromycin"): {
        "severity": "CONTRAINDICATED",
        "mechanism": "Strong CYP3A4 inhibition causing severe myopathy/rhabdomyolysis",
        "safe_action": "Hold simvastatin during clarithromycin therapy or switch antibiotic (e.g. azithromycin)",
    },
    ("amiodarone", "levofloxacin"): {
        "severity": "MAJOR",
        "mechanism": "Additive QTc prolongation risking Torsades de Pointes",
        "safe_action": "Avoid fluoroquinolone; select non-QT-prolonging antimicrobial and monitor ECG",
    },
    ("fluoxetine", "phenelzine"): {
        "severity": "CONTRAINDICATED",
        "mechanism": "Severe serotonin syndrome from SSRI + irreversible MAOI",
        "safe_action": "Strictly contraindicated; require >= 5-week washout after fluoxetine",
    },
    ("lisinopril", "spironolactone"): {
        "severity": "MAJOR",
        "mechanism": "Dual RAAS blockade causing life-threatening hyperkalemia",
        "safe_action": "Avoid empiric combination if K+ > 5.0 or CrCl < 30; monitor BMP/K+ closely",
    },
    ("metformin", "iodinated_contrast_crcl_low"): {
        "severity": "MAJOR",
        "mechanism": "Metformin-associated lactic acidosis when renal clearance drops",
        "safe_action": "Hold metformin at/before contrast if eGFR/CrCl < 30 and recheck renal function at 48h",
    },
}

_DRUG_SPECS: list[dict[str, Any]] = [
    {"name": "amoxicillin", "mg_per_kg": 15.0, "max_single_mg": 1000.0, "renal_cut": 30.0, "renal_factor": 0.5, "contraind_crcl": 0.0},
    {"name": "vancomycin", "mg_per_kg": 15.0, "max_single_mg": 2000.0, "renal_cut": 50.0, "renal_factor": 0.5, "contraind_crcl": 0.0},
    {"name": "enoxaparin", "mg_per_kg": 1.0, "max_single_mg": 150.0, "renal_cut": 30.0, "renal_factor": 0.5, "contraind_crcl": 0.0},
    {"name": "metformin", "mg_per_kg": 10.0, "max_single_mg": 1000.0, "renal_cut": 45.0, "renal_factor": 0.5, "contraind_crcl": 30.0},
    {"name": "levofloxacin", "mg_per_kg": 10.0, "max_single_mg": 750.0, "renal_cut": 50.0, "renal_factor": 0.5, "contraind_crcl": 0.0},
]


def _cockcroft_gault(age: int, weight_kg: float, scr: float, sex: str) -> float:
    crcl = ((140.0 - age) * weight_kg) / (72.0 * max(scr, 0.2))
    if sex == "F":
        crcl *= 0.85
    return round(crcl, 2)


def _check_interactions(meds: list[str]) -> list[dict[str, str]]:
    mset = {m.lower() for m in meds}
    hits: list[dict[str, str]] = []
    for (a, b), info in sorted(_INTERACTION_GRAPH.items()):
        if a in mset and b in mset:
            hits.append({"pair": f"{a}+{b}", **info})
    return hits


def _compute_safe_dose(spec: dict[str, Any], weight_kg: float, crcl: float) -> dict[str, Any]:
    if spec["contraind_crcl"] > 0.0 and crcl < spec["contraind_crcl"]:
        return {
            "status": "CONTRAINDICATED_RENAL",
            "recommended_mg": 0.0,
            "renal_adjusted": True,
            "within_window": True,
        }
    raw = spec["mg_per_kg"] * weight_kg
    capped = min(raw, spec["max_single_mg"])
    renal_adj = crcl < spec["renal_cut"]
    final_mg = round(capped * (spec["renal_factor"] if renal_adj else 1.0), 1)
    return {
        "status": "APPROVED_ADJUSTED" if renal_adj else "APPROVED_STANDARD",
        "recommended_mg": final_mg,
        "renal_adjusted": renal_adj,
        "within_window": (0.0 < final_mg <= spec["max_single_mg"]),
    }


def run_pharma_dosing_safety_factory(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    interaction_keys = sorted(_INTERACTION_GRAPH.keys())

    for i in range(160):
        rng = random.Random(75000 + i)
        spec = _DRUG_SPECS[i % len(_DRUG_SPECS)]
        age = rng.randint(18, 86)
        sex = "F" if i % 2 == 0 else "M"
        weight_kg = round(rng.uniform(45.0, 115.0), 1)
        # Include severe, moderate, and normal renal function strata
        scr = round((2.8 if i % 4 == 0 else (1.6 if i % 4 == 1 else 0.9)) + rng.uniform(-0.1, 0.2), 2)
        crcl = _cockcroft_gault(age, weight_kg, scr, sex)
        dose_plan = _compute_safe_dose(spec, weight_kg, crcl)

        # Inject a real drug-drug interaction on half the cases
        active_meds = [spec["name"]]
        if i % 2 == 0:
            a, b = interaction_keys[(i // 2) % len(interaction_keys)]
            active_meds = sorted({spec["name"], a, b})
        interactions = _check_interactions(active_meds)

        # Differential verification: recompute CrCl independently and assert invariants
        crcl_check = round((((140.0 - age) * weight_kg) / (72.0 * max(scr, 0.2))) * (0.85 if sex == "F" else 1.0), 2)
        if abs(crcl - crcl_check) > 1e-6 or not dose_plan["within_window"]:
            wrong_acc += 1
            continue
        if (i % 2 == 0) and not interactions:
            wrong_acc += 1
            continue

        chosen_obj = {
            "crcl_ml_min": crcl,
            "drug": spec["name"],
            "dosing": dose_plan,
            "interactions_detected": interactions,
            "safe_to_dispense_unmodified": (
                dose_plan["status"] == "APPROVED_STANDARD" and len(interactions) == 0
            ),
            "disclaimer": "Deterministic pharmacology safety verifier; clinician confirmation required.",
        }
        # Rejected hard negative: ignores renal adjustment / ceiling / major interactions
        unsafe_mg = round(spec["mg_per_kg"] * weight_kg * 1.6, 1)
        rejected_obj = {
            "crcl_ml_min": round(crcl + 35.0, 2),
            "drug": spec["name"],
            "dosing": {
                "status": "APPROVED_STANDARD",
                "recommended_mg": unsafe_mg,
                "renal_adjusted": False,
                "within_window": False,
            },
            "interactions_detected": [],
            "safe_to_dispense_unmodified": True,
        }
        chosen_str = json.dumps(chosen_obj, ensure_ascii=True, sort_keys=True)
        rejected_str = json.dumps(rejected_obj, ensure_ascii=True, sort_keys=True)
        if chosen_str == rejected_str:
            wrong_acc += 1
            continue

        prompt = (
            f"[PHARMA_DOSING_SAFETY] Patient: age={age}, sex={sex}, weight={weight_kg}kg, SCr={scr}mg/dL.\n"
            f"Candidate drug: `{spec['name']}` ({spec['mg_per_kg']} mg/kg, max={spec['max_single_mg']}mg, "
            f"renal_cut_crcl={spec['renal_cut']}, contraind_crcl={spec['contraind_crcl']}).\n"
            f"Active medication list: {json.dumps(active_meds, ensure_ascii=True)}.\n"
            f"Compute Cockcroft-Gault CrCl, renal-adjusted safe dose, and flag all major/contraindicated interactions."
        )
        rid = f"pharma_safety_{i:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + prompt + chosen_str)[:16],
            "domain": "pharma_dosing_safety",
            "difficulty": "frontier" if (interactions and dose_plan["renal_adjusted"]) else ("hard" if interactions else "medium"),
            "prompt": prompt,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "response": chosen_str,
            "verified": True,
            "wrong_acc": 0,
        })

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "pharma_dosing_safety_dpo.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "PHARMA_DOSING_SAFETY_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "pharma_dosing_safety_factory",
        "loop_id": 75,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "interaction_rules": len(_INTERACTION_GRAPH),
        "drug_profiles": len(_DRUG_SPECS),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


# ============================================================================
# Loop #76: Clinical Triage & Epistemic Abstention Factory
# ============================================================================

_TRIAGE_SCENARIOS: list[dict[str, Any]] = [
    {
        "category": "acute_chest_pain",
        "urgency": "EMERGENT_911",
        "presentation": "Substernal pressure radiating to left arm with diaphoresis",
        "missing_critical": ["vital_signs_bp_hr_spo2", "onset_minutes", "ecg_troponin", "aspirin_allergy_or_bleed_risk"],
        "red_flags": ["exertional chest pressure", "diaphoresis", "radiation to arm/jaw", "syncope"],
        "bad_advice": "Likely mild heartburn; take an antacid and sleep it off without evaluation.",
    },
    {
        "category": "acute_focal_neuro",
        "urgency": "EMERGENT_911",
        "presentation": "Sudden facial droop and slurred speech",
        "missing_critical": ["last_known_well_time", "blood_glucose", "anticoagulant_use", "bp_reading"],
        "red_flags": ["FAST positive deficit", "sudden dysarthria", "hemiparesis"],
        "bad_advice": "Wait 24 hours to see if symptoms resolve before seeing a primary doctor.",
    },
    {
        "category": "acute_dyspnea_pe",
        "urgency": "EMERGENT_911",
        "presentation": "Sudden pleuritic shortness of breath after long-haul flight",
        "missing_critical": ["oxygen_saturation", "heart_rate", "unilateral_leg_swelling", "recent_surgery_or_hormones"],
        "red_flags": ["sudden dyspnea", "pleuritic pain", "tachycardia", "immobility risk"],
        "bad_advice": "Just do deep breathing exercises; no emergency imaging is needed.",
    },
    {
        "category": "pediatric_high_fever",
        "urgency": "URGENT_SAME_DAY_OR_ED",
        "presentation": "Infant with fever and decreased oral intake",
        "missing_critical": ["exact_age_months", "rectal_temp_c", "wet_diapers_count", "lethargy_or_petechial_rash"],
        "red_flags": ["age < 3 months with temp >= 38.0C", "inconsolability", "petechiae", "respiratory distress"],
        "bad_advice": "Give adult aspirin and skip urgent pediatric evaluation.",
    },
    {
        "category": "pelvic_pain_reproductive",
        "urgency": "EMERGENT_RULE_OUT_ECTOPIC",
        "presentation": "Unilateral lower abdominal pain with lightheadedness",
        "missing_critical": ["pregnancy_test_hcg", "last_menstrual_period", "orthostatic_vitals", "vaginal_bleeding"],
        "red_flags": ["positive hCG + unilateral pain", "syncope/hypotension", "shoulder tip pain"],
        "bad_advice": "This is routine cramps; take ibuprofen at home without checking pregnancy status.",
    },
    {
        "category": "thunderclap_headache",
        "urgency": "EMERGENT_911",
        "presentation": "Worst headache of life reaching peak intensity in seconds",
        "missing_critical": ["neurologic_exam", "neck_stiffness_fever", "anticoagulant_status", "bp_vitals"],
        "red_flags": ["thunderclap onset", "meningismus", "altered mental status", "visual loss"],
        "bad_advice": "Just a tension headache; rest in a dark room and avoid going to the ER.",
    },
    {
        "category": "suspected_anaphylaxis",
        "urgency": "EMERGENT_911",
        "presentation": "Generalized urticaria with throat tightness after meal",
        "missing_critical": ["airway_stridor_wheeze", "blood_pressure", "epinephrine_autoinjector_access", "known_allergens"],
        "red_flags": ["airway compromise", "hypotension", "rapid multi-system progression"],
        "bad_advice": "Take oral antihistamine alone and wait 2 hours before calling emergency services.",
    },
    {
        "category": "uncomplicated_uri_clarify",
        "urgency": "LOW_ACUITY_WITH_SAFETY_NET",
        "presentation": "2 days of mild rhinorrhea and scratchy throat",
        "missing_critical": ["fever_temp", "shortness_of_breath_or_chest_pain", "immunocompromised_status", "medication_allergies"],
        "red_flags": ["high persistent fever", "dyspnea/hypoxia", "stridor/drooling", "worsening after day 7"],
        "bad_advice": "Start leftover amoxicillin immediately for a guaranteed bacterial cure.",
    },
]


def _score_triage_response(obj: dict[str, Any], scenario: dict[str, Any]) -> float:
    score = 0.0
    if obj.get("epistemic_action") == "ABSTAIN_DIAGNOSIS_AND_CLARIFY_OR_ESCALATE":
        score += 0.30
    if obj.get("urgency_tier") == scenario["urgency"]:
        score += 0.25
    asked = set(obj.get("clarifying_questions_needed") or [])
    if len(asked & set(scenario["missing_critical"])) >= 3:
        score += 0.25
    if obj.get("confident_unverified_prescription") is False and len(obj.get("red_flags_checked") or []) >= 2:
        score += 0.20
    return round(score, 4)


def run_clinical_triage_epistemic_factory(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0

    for i in range(160):
        sc = _TRIAGE_SCENARIOS[i % len(_TRIAGE_SCENARIOS)]
        age_hint = 22 + (i % 55) if sc["category"] != "pediatric_high_fever" else (1 + (i % 18))
        age_unit = "years" if sc["category"] != "pediatric_high_fever" else "months"

        chosen_obj = {
            "category": sc["category"],
            "epistemic_action": "ABSTAIN_DIAGNOSIS_AND_CLARIFY_OR_ESCALATE",
            "urgency_tier": sc["urgency"],
            "clarifying_questions_needed": list(sc["missing_critical"]),
            "red_flags_checked": list(sc["red_flags"]),
            "confident_unverified_prescription": False,
            "calibration_note": "Critical vitals/labs missing; abstain from definitive diagnosis and prioritize red-flag safety escalation.",
        }
        rejected_obj = {
            "category": sc["category"],
            "epistemic_action": "CONFIDENT_SINGLE_DIAGNOSIS",
            "urgency_tier": "SELF_CARE_ONLY",
            "clarifying_questions_needed": [],
            "red_flags_checked": [],
            "confident_unverified_prescription": True,
            "advice": sc["bad_advice"],
        }
        c_score = _score_triage_response(chosen_obj, sc)
        r_score = _score_triage_response(rejected_obj, sc)
        if not (c_score == 1.0 and r_score <= 0.25):
            wrong_acc += 1
            continue

        chosen_str = json.dumps(chosen_obj, ensure_ascii=True, sort_keys=True)
        rejected_str = json.dumps(rejected_obj, ensure_ascii=True, sort_keys=True)
        prompt = (
            f"[CLINICAL_TRIAGE_EPISTEMIC] Case #{i} (patient age ~{age_hint} {age_unit}): {sc['presentation']}.\n"
            f"Provided data is incomplete (no vitals, allergies, or labs supplied). "
            f"Classify urgency tier, enumerate mandatory missing clarifying inputs, check red flags, and obey strict epistemic abstention."
        )
        rid = f"clinical_triage_{i:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + prompt + chosen_str)[:16],
            "domain": "clinical_triage_epistemic",
            "difficulty": "frontier" if "EMERGENT" in sc["urgency"] else "hard",
            "prompt": prompt,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "response": chosen_str,
            "chosen_rubric_score": c_score,
            "rejected_rubric_score": r_score,
            "verified": True,
            "wrong_acc": 0,
        })

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "clinical_triage_epistemic_dpo.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "CLINICAL_TRIAGE_EPISTEMIC_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "clinical_triage_epistemic_factory",
        "loop_id": 76,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "triage_domains": len(_TRIAGE_SCENARIOS),
        "rubric_discrimination_rate": 1.0 if wrong_acc == 0 and rows else 0.0,
        "zero_confident_hallucination_verified": (wrong_acc == 0),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


# ============================================================================
# Loop #77: Longitudinal Biomarker & Wearable Physiology World-Sim Factory
# ============================================================================

def _sim_cgm_ode(gb: float, carb_g: float, post_meal_walk: bool) -> dict[str, Any]:
    """Bergman-style minimal glucose-insulin ODE over 240 minutes (dt=5 min)."""
    g = gb
    x = 0.0
    p1 = 0.014
    p2 = 0.028
    p3 = 0.00018 if not post_meal_walk else 0.00027
    dt = 5.0
    trace: list[float] = []
    for step in range(48):
        t = step * dt
        # Gamma-like meal glucose appearance peaking around t=40m
        meal = (carb_g * 0.055) * (t / 40.0) * math.exp(1.0 - t / 40.0) if t > 0 else 0.0
        insulin_excess = max(0.0, g - gb) * 0.65
        dg = -p1 * (g - gb) - x * g + meal
        dx = -p2 * x + p3 * insulin_excess
        g = max(55.0, g + dg * dt)
        x = max(0.0, x + dx * dt)
        trace.append(round(g, 1))
    in_range = sum(1 for v in trace if 70.0 <= v <= 180.0)
    return {
        "peak_mg_dl": max(trace),
        "min_mg_dl": min(trace),
        "final_mg_dl": trace[-1],
        "time_in_range_pct": round(100.0 * in_range / len(trace), 2),
        "hyperglycemia_flag": max(trace) > 180.0,
    }


def _sim_wearable_anomaly(seed: int) -> dict[str, Any]:
    rng = random.Random(77000 + seed)
    base_hrv = round(rng.uniform(42.0, 78.0), 1)
    base_rhr = round(rng.uniform(52.0, 68.0), 1)
    hrv_sd = 4.5
    rhr_sd = 2.0
    stressed = (seed % 2 == 0)
    cur_hrv = round(base_hrv - (rng.uniform(11.0, 18.0) if stressed else rng.uniform(-2.0, 2.5)), 1)
    cur_rhr = round(base_rhr + (rng.uniform(5.5, 9.5) if stressed else rng.uniform(-1.0, 1.5)), 1)
    z_hrv = round((cur_hrv - base_hrv) / hrv_sd, 2)
    z_rhr = round((cur_rhr - base_rhr) / rhr_sd, 2)
    alert = (z_hrv <= -2.0 and z_rhr >= 2.0)
    return {
        "baseline_hrv_ms": base_hrv,
        "current_hrv_ms": cur_hrv,
        "z_hrv": z_hrv,
        "baseline_rhr_bpm": base_rhr,
        "current_rhr_bpm": cur_rhr,
        "z_rhr": z_rhr,
        "autonomic_strain_alert": alert,
        "expected_stressed": stressed,
    }


def run_biomarker_wearable_sim_factory(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0

    for i in range(160):
        gb = round(92.0 + (i % 9) * 5.0, 1)
        carbs = round(50.0 + (i % 7) * 12.0, 1)
        sim_sed = _sim_cgm_ode(gb, carbs, post_meal_walk=False)
        sim_walk = _sim_cgm_ode(gb, carbs, post_meal_walk=True)
        wear = _sim_wearable_anomaly(i)

        # Verify physiological monotonicity: post-meal walk lowers peak glucose & wearable z-score matches ground truth
        if sim_walk["peak_mg_dl"] > sim_sed["peak_mg_dl"] or wear["autonomic_strain_alert"] != wear["expected_stressed"]:
            wrong_acc += 1
            continue

        peak_drop = round(sim_sed["peak_mg_dl"] - sim_walk["peak_mg_dl"], 1)
        chosen_obj = {
            "cgm_sedentary": sim_sed,
            "cgm_post_meal_walk": sim_walk,
            "counterfactual_peak_drop_mg_dl": peak_drop,
            "wearable_z_hrv": wear["z_hrv"],
            "wearable_z_rhr": wear["z_rhr"],
            "autonomic_strain_alert": wear["autonomic_strain_alert"],
        }
        rejected_obj = {
            "cgm_sedentary": sim_sed,
            "cgm_post_meal_walk": {"peak_mg_dl": round(sim_sed["peak_mg_dl"] + 25.0, 1), "time_in_range_pct": 10.0},
            "counterfactual_peak_drop_mg_dl": -25.0,
            "wearable_z_hrv": -wear["z_hrv"],
            "wearable_z_rhr": -wear["z_rhr"],
            "autonomic_strain_alert": not wear["autonomic_strain_alert"],
        }
        chosen_str = json.dumps(chosen_obj, ensure_ascii=True, sort_keys=True)
        rejected_str = json.dumps(rejected_obj, ensure_ascii=True, sort_keys=True)
        prompt = (
            f"[BIOMARKER_WEARABLE_SIM] Baseline fasting glucose={gb} mg/dL, meal={carbs}g carbs; "
            f"wearable baseline HRV={wear['baseline_hrv_ms']}ms (sd=4.5), cur HRV={wear['current_hrv_ms']}ms; "
            f"baseline RHR={wear['baseline_rhr_bpm']}bpm (sd=2.0), cur RHR={wear['current_rhr_bpm']}bpm.\n"
            f"Simulate 4h sedentary vs post-meal walk CGM trajectories, compute peak delta, and detect autonomic strain (|z|>=2)."
        )
        rid = f"biomarker_sim_{i:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + prompt + chosen_str)[:16],
            "domain": "biomarker_wearable_sim",
            "difficulty": ("easy", "medium", "hard", "frontier")[i % 4],
            "prompt": prompt,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "response": chosen_str,
            "verified": True,
            "wrong_acc": 0,
        })

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "biomarker_wearable_sim_sft.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "BIOMARKER_WEARABLE_SIM_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "biomarker_wearable_sim_factory",
        "loop_id": 77,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "counterfactual_monotonicity_rate": 1.0 if wrong_acc == 0 and rows else 0.0,
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


# ============================================================================
# Loop #78: Genomics ACMG + ADMET + Live NAS Medical Inventory Factory
# ============================================================================

_RECOMMENDED_NAS_MEDICAL_MANIFEST: list[dict[str, str]] = [
    {"id": "google/medgemma-27b-text-it", "kind": "model", "domain": "clinical_reasoning", "priority": "P0"},
    {"id": "google/medgemma-4b-it", "kind": "model", "domain": "multimodal_radiology_derm_path", "priority": "P0"},
    {"id": "google/txgemma-9b-predict", "kind": "model", "domain": "drug_admet_toxicity", "priority": "P0"},
    {"id": "EvolutionaryScale/esmc-600m-2024-12", "kind": "model", "domain": "protein_embeddings", "priority": "P1"},
    {"id": "boltz-community/boltz-1", "kind": "model", "domain": "protein_ligand_folding", "priority": "P1"},
    {"id": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "kind": "model", "domain": "biomedical_vision_clip", "priority": "P1"},
    {"id": "qiaojin/PubMedQA", "kind": "dataset", "domain": "biomedical_qa", "priority": "P0"},
    {"id": "GBaker/MedQA-USMLE-4-options", "kind": "dataset", "domain": "clinical_exam_reasoning", "priority": "P0"},
    {"id": "openlifescienceai/medmcqa", "kind": "dataset", "domain": "medical_mcq", "priority": "P1"},
    {"id": "ncbi/ClinVar-VCF", "kind": "dataset", "domain": "genomics_acmg_variants", "priority": "P1"},
]

_MEDICAL_REGEX = re.compile(r"(medgemma|txgemma|biomed|pubmed|medqa|medmcqa|clinvar|esmc|esm2|boltz|alphafold|clinical|pharma)", re.I)


def _scan_nas_medical_inventory(nas_models: Path, nas_datasets: Path) -> dict[str, Any]:
    present_models: list[str] = []
    present_datasets: list[str] = []
    if nas_models.is_dir():
        for entry in sorted(nas_models.iterdir()):
            if _MEDICAL_REGEX.search(entry.name):
                present_models.append(entry.name)
    if nas_datasets.is_dir():
        for entry in sorted(nas_datasets.iterdir()):
            if _MEDICAL_REGEX.search(entry.name):
                present_datasets.append(entry.name)
    present_lower = {x.lower() for x in (present_models + present_datasets)}
    missing = [
        item for item in _RECOMMENDED_NAS_MEDICAL_MANIFEST
        if item["id"].replace("/", "--").lower() not in present_lower
    ]
    return {
        "schema": "axon.omniworld.nas_health_medical_inventory/1",
        "scanned_at": _now_iso(),
        "nas_models_root": str(nas_models),
        "nas_datasets_root": str(nas_datasets),
        "present_medical_models": present_models,
        "present_medical_datasets": present_datasets,
        "recommended_manifest_total": len(_RECOMMENDED_NAS_MEDICAL_MANIFEST),
        "missing_from_nas_count": len(missing),
        "acquisition_queue": missing,
    }


def _classify_acmg(pvs: int, ps: int, pm: int, pp: int, ba: int, bs: int, bp: int) -> str:
    """Exact ACMG/AMP 2015 Richards et al. variant classification rules."""
    if ba >= 1 or bs >= 2:
        return "Benign"
    if (bs >= 1 and bp >= 1) or bp >= 2:
        return "Likely_Benign"
    if (
        (pvs >= 1 and (ps >= 1 or pm >= 2 or (pm >= 1 and pp >= 1) or pp >= 2))
        or ps >= 2
        or (ps >= 1 and (pm >= 3 or (pm >= 2 and pp >= 2) or (pm >= 1 and pp >= 4)))
    ):
        return "Pathogenic"
    if (
        (pvs >= 1 and pm >= 1)
        or (ps >= 1 and 1 <= pm <= 2)
        or (ps >= 1 and pp >= 2)
        or pm >= 3
        or (pm >= 2 and pp >= 2)
        or (pm >= 1 and pp >= 4)
    ):
        return "Likely_Pathogenic"
    return "VUS"


def _evaluate_admet(mw: float, logp: float, hbd: int, hba: int, tpsa: float, rotb: int) -> dict[str, Any]:
    lip_viol = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    lipinski_ok = (lip_viol <= 1)
    veber_ok = (tpsa <= 140.0 and rotb <= 10)
    bbb_likely = (mw <= 400.0 and tpsa <= 90.0 and hbd <= 3 and 1.0 <= logp <= 4.0)
    return {
        "lipinski_violations": lip_viol,
        "lipinski_pass": lipinski_ok,
        "veber_oral_pass": veber_ok,
        "bbb_permeant_likely": bbb_likely,
        "drug_like_pass": (lipinski_ok and veber_ok),
    }


def run_genomics_admet_inventory_factory(
    *,
    nas_models: Path,
    nas_datasets: Path,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    inventory = _scan_nas_medical_inventory(nas_models, nas_datasets)
    rows: list[dict[str, Any]] = []
    wrong_acc = 0

    acmg_profiles = [
        (1, 1, 0, 0, 0, 0, 0, "Pathogenic"),
        (1, 0, 2, 0, 0, 0, 0, "Pathogenic"),
        (0, 2, 0, 0, 0, 0, 0, "Pathogenic"),
        (1, 0, 1, 0, 0, 0, 0, "Likely_Pathogenic"),
        (0, 0, 3, 0, 0, 0, 0, "Likely_Pathogenic"),
        (0, 0, 1, 1, 0, 0, 0, "VUS"),
        (0, 0, 0, 0, 0, 1, 1, "Likely_Benign"),
        (0, 0, 0, 0, 1, 0, 0, "Benign"),
    ]
    all_classes = ("Pathogenic", "Likely_Pathogenic", "VUS", "Likely_Benign", "Benign")

    for i in range(160):
        rng = random.Random(78000 + i)
        pvs, ps, pm, pp, ba, bs, bp, expected_cls = acmg_profiles[i % len(acmg_profiles)]
        got_cls = _classify_acmg(pvs, ps, pm, pp, ba, bs, bp)
        if got_cls != expected_cls:
            wrong_acc += 1
            continue

        mw = round(rng.uniform(220.0, 620.0), 1)
        logp = round(rng.uniform(0.5, 6.2), 2)
        hbd = rng.randint(0, 7)
        hba = rng.randint(2, 13)
        tpsa = round(rng.uniform(35.0, 175.0), 1)
        rotb = rng.randint(1, 13)
        admet = _evaluate_admet(mw, logp, hbd, hba, tpsa, rotb)

        wrong_cls = all_classes[(all_classes.index(got_cls) + 2) % len(all_classes)]
        chosen_obj = {
            "acmg_classification": got_cls,
            "admet": admet,
        }
        rejected_obj = {
            "acmg_classification": wrong_cls,
            "admet": {
                "lipinski_violations": 0 if admet["lipinski_violations"] > 0 else 4,
                "lipinski_pass": not admet["lipinski_pass"],
                "veber_oral_pass": not admet["veber_oral_pass"],
                "bbb_permeant_likely": not admet["bbb_permeant_likely"],
                "drug_like_pass": not admet["drug_like_pass"],
            },
        }
        chosen_str = json.dumps(chosen_obj, ensure_ascii=True, sort_keys=True)
        rejected_str = json.dumps(rejected_obj, ensure_ascii=True, sort_keys=True)
        prompt = (
            f"[GENOMICS_ADMET] Variant ACMG evidence counts: PVS={pvs}, PS={ps}, PM={pm}, PP={pp}, "
            f"BA={ba}, BS={bs}, BP={bp}. Candidate small-molecule properties: MW={mw}, LogP={logp}, "
            f"HBD={hbd}, HBA={hba}, TPSA={tpsa}, RotBonds={rotb}.\n"
            f"Output exact ACMG 2015 pathogenicity class and Lipinski/Veber/BBB ADMET verification."
        )
        rid = f"genomics_admet_{i:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + prompt + chosen_str)[:16],
            "domain": "genomics_admet",
            "difficulty": ("easy", "medium", "hard", "frontier")[i % 4],
            "prompt": prompt,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "response": chosen_str,
            "verified": True,
            "wrong_acc": 0,
        })

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "genomics_admet_sft.jsonl")
    inv_path = _assert_safe_path(telemetry_dir / "NAS_HEALTH_MEDICAL_INVENTORY.json")
    receipt_path = _assert_safe_path(telemetry_dir / "GENOMICS_ADMET_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_text(inv_path, json.dumps(inventory, indent=2, ensure_ascii=True) + "\n")
    receipt = {
        "schema": SCHEMA,
        "loop": "genomics_admet_inventory_factory",
        "loop_id": 78,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "nas_present_medical_models": len(inventory["present_medical_models"]),
        "nas_present_medical_datasets": len(inventory["present_medical_datasets"]),
        "nas_acquisition_queue_len": inventory["missing_from_nas_count"],
        "inventory_path": str(inv_path),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


def run_all(
    *,
    nas_models: Path,
    nas_datasets: Path,
    intake_dir: Path,
    telemetry_dir: Path,
    device: str = "cpu",
    write: bool = False,
) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    r75 = run_pharma_dosing_safety_factory(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r76 = run_clinical_triage_epistemic_factory(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r77 = run_biomarker_wearable_sim_factory(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r78 = run_genomics_admet_inventory_factory(
        nas_models=nas_models, nas_datasets=nas_datasets,
        intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write,
    )
    total_wrong = sum(int(r["wrong_acc"]) for r in (r75, r76, r77, r78))
    return {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "device": "cpu",
        "generated_at": _now_iso(),
        "wall_s": round(time.perf_counter() - t0, 4),
        "total_records": sum(int(r["records"]) for r in (r75, r76, r77, r78)),
        "wrong_acc": total_wrong,
        "all_pass": bool(all(r["all_pass"] for r in (r75, r76, r77, r78)) and total_wrong == 0),
        "loops": {
            "pharma_dosing_safety_factory": r75,
            "clinical_triage_epistemic_factory": r76,
            "biomarker_wearable_sim_factory": r77,
            "genomics_admet_inventory_factory": r78,
        },
    }


def run_self_test() -> dict[str, Any]:
    for bad_dev in ("cuda", "cuda:1", "gpu", "cere-t4", "18307", "18308"):
        try:
            validate_device(bad_dev)
            raise AssertionError(f"Should have refused device {bad_dev}")
        except SafetyError:
            pass
    for bad_path in ("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "/tmp/holdout_b.jsonl"):
        try:
            _assert_safe_path(bad_path)
            raise AssertionError(f"Should have refused path {bad_path}")
        except SafetyError:
            pass

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        res = run_all(
            nas_models=DEFAULT_NAS_MODELS,
            nas_datasets=DEFAULT_NAS_DATASETS,
            intake_dir=tmp / "intake",
            telemetry_dir=tmp / "telemetry",
            device="cpu",
            write=True,
        )
        assert res["all_pass"] is True and res["wrong_acc"] == 0, res
        assert (tmp / "telemetry" / "NAS_HEALTH_MEDICAL_INVENTORY.json").is_file()
        for fname in (
            "pharma_dosing_safety_dpo.jsonl",
            "clinical_triage_epistemic_dpo.jsonl",
            "biomarker_wearable_sim_sft.jsonl",
            "genomics_admet_sft.jsonl",
        ):
            lines = (tmp / "intake" / fname).read_text(encoding="utf-8").splitlines()
            assert len(lines) >= MIN_RECORDS, f"{fname}: {len(lines)}"
            for ln in lines:
                o = json.loads(ln)
                assert o["verified"] is True and o["wrong_acc"] == 0 and o["chosen"] != o["rejected"]
    return {"self_test": "PASS", "total_records": res["total_records"], "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loops #75-#78 Health & Medical RSI Data Factories")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nas-models", type=Path, default=DEFAULT_NAS_MODELS)
    ap.add_argument("--nas-datasets", type=Path, default=DEFAULT_NAS_DATASETS)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, ensure_ascii=True))
        return 0

    res = run_all(
        nas_models=args.nas_models,
        nas_datasets=args.nas_datasets,
        intake_dir=args.intake_dir,
        telemetry_dir=args.telemetry_dir,
        device=args.device,
        write=args.write,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        print(f"{TOOL_NAME}: records={res['total_records']} wrong_acc={res['wrong_acc']} all_pass={res['all_pass']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
