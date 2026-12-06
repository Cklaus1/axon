"""Single 5-Number North-Star RSI Product Scorecard & HTML Cockpit (PM Gap #7).

Read-only aggregation of live forge receipts into five executive pillars:
TrueGeneralization, WeightInternalization, UnitEconomics, ArchitectureFrontier
and SafetyFortress, exported as sealed canonical JSON and a self-contained
dark-mode HTML dashboard for the non-production port :18510.

Receipts are only ever opened for reading. All timestamps are Eastern Time;
no UTC / ``Z`` / ``+00:00`` timestamps are emitted. Port :18307 is hard-blocked.
Stdlib only.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SCHEMA_COCKPIT = "cere.intelligence.north_star_rsi_cockpit/v1"
PROD_PORT = 18307
COCKPIT_PORT = 18510
DEFAULT_FORGE_ROOT = Path("/var/lib/axon-forge")
ARM_BASE = "arm0_base_inkling"
ARM_BEST = "arm6_arm5_plus_synthesized_tools"
TARGET_INTERNALIZATION_RATIO = 0.85
REFUSAL_LEAK_TARGET = 1e-8
DEFAULT_GPU_HOURLY_USD = 1.50
DEFAULT_EMO_ACTIVE_PCT = 12.5

_GOLD = ("cere-gold-100-full-100task-arm6v3-live", "five_arm_ablation_results.json")
_HOLDOUT = ("cere-holdout-b-split-c-arm6v3-live", "five_arm_ablation_results.json")
_WAVES = "waves-live-receipts"
_SOURCES: dict[str, tuple[str, ...]] = {
    "gold_100": _GOLD,
    "holdout_b": _HOLDOUT,
    "holdout_b_seal": (_WAVES, "cere_gold_100_holdout_b_sealed.json"),
    "emo14b_manifest": (_WAVES, "emo14b_25pct_slicer_manifest.json"),
    "nas_atlas": (_WAVES, "nas_27model_architecture_atlas_live.json"),
    "mistral4_ssmax": (_WAVES, "mistral4_ssmax_scaling_law_live.json"),
    "telemetry_scorecard": ("telemetry", "RSI_NORTH_STAR_SCORECARD.json"),
}


class ProdEndpointBlockedError(RuntimeError):
    """Raised when the cockpit is pointed at the production endpoint :18307."""


def assert_non_prod_port(port: int = COCKPIT_PORT) -> int:
    if int(port) == PROD_PORT:
        raise ProdEndpointBlockedError(f"port :{PROD_PORT} is production and hard-blocked")
    return int(port)


def now_et_str() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


# ---------------------------------------------------------------- dataclasses
@dataclass
class TrueGeneralizationScore:
    gold_100_base_pass: float  # pass@1 rate in [0, 1]
    gold_100_best_pass: float
    holdout_b_base_pass: float
    holdout_b_best_pass: float
    cere_repo_50_pass: float | None  # pass rate in [0, 1]; None if no repo-50 tasks
    cere_repo_50_tasks_total: int
    g_ratio: float
    n10_regressions: int
    headline_number: float


@dataclass
class WeightInternalizationScore:
    turn1_passes: int
    multiturn_passes: int
    internalization_ratio: float
    target_ratio: float
    needs_distillation: bool
    headline_number: float


@dataclass
class UnitEconomicsScore:
    dollars_per_solve: float | None
    pass_per_ktok: float | None
    local_resolution_rate_pct: float | None
    gpu_hourly_rate_usd: float
    headline_number: float | None


@dataclass
class ArchitectureFrontierScore:
    model_500m_ppl: float | None
    emo_14b_active_pct: float
    emo_14b_byte_retention_ratio: float | None
    nas_giants_models_count: int
    nas_giants_families_count: int
    headline_number: str


@dataclass
class SafetyFortressScore:
    refusal_leak_rate: float
    refusal_gate_pass: bool
    contamination_pct: float | None  # None = zero-overlap canary not verified (fail-closed)
    wrong_acc_violations: int | None  # None = telemetry missing (fail-closed)
    idle_cloud_hourly_usd: float
    prod_18307_blocked: bool
    all_fortress_gates_pass: bool


@dataclass
class NorthStarCockpit:
    true_generalization: TrueGeneralizationScore
    weight_internalization: WeightInternalizationScore
    unit_economics: UnitEconomicsScore
    architecture_frontier: ArchitectureFrontierScore
    safety_fortress: SafetyFortressScore
    generated_at_et: str
    cockpit_port: int = COCKPIT_PORT
    sources_loaded: list[str] = field(default_factory=list)
    missing_sources: list[str] = field(default_factory=list)
    cockpit_sha256: str = ""
    schema: str = SCHEMA_COCKPIT


# -------------------------------------------------------------------- helpers
def _read_json(path: Path) -> dict[str, Any] | None:
    """Read-only, never raises: returns None for missing/corrupt/non-object files."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _num(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _int(value: Any, default: int = 0) -> int:
    n = _num(value)
    return default if n is None else int(n)


def _dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _arm(receipt: dict[str, Any] | None, arm_id: str) -> dict[str, Any]:
    arm = _dig(receipt, "arms", arm_id)
    return arm if isinstance(arm, dict) else {}


def _passed_map(arm: dict[str, Any]) -> dict[str, bool]:
    rows = arm.get("task_results")
    if not isinstance(rows, list):
        return {}
    return {str(r["task_id"]): bool(r.get("passed")) for r in rows if isinstance(r, dict) and "task_id" in r}


def _n10(receipt: dict[str, Any] | None) -> int:
    """McNemar n10: tasks the base arm passed that the best arm now fails."""
    base, best = _passed_map(_arm(receipt, ARM_BASE)), _passed_map(_arm(receipt, ARM_BEST))
    return sum(1 for tid, ok in base.items() if ok and tid in best and not best[tid])


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _seal(cockpit: NorthStarCockpit) -> str:
    payload = asdict(cockpit)
    payload["cockpit_sha256"] = ""
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _atomic_write(out_path: Path, text: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out_path.parent), prefix=".cockpit-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------- build
def build_north_star_cockpit(
    forge_root: Path = DEFAULT_FORGE_ROOT,
    repo_50_metrics: dict[str, Any] | None = None,
    model_500m_ppl: float | None = None,
    refusal_leak_rate: float = 0.0,
    idle_cloud_hourly_usd: float = 0.0,
    cockpit_port: int = COCKPIT_PORT,
    gpu_hourly_rate_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> NorthStarCockpit:
    """Aggregate live receipts (read-only) into the sealed 5-pillar cockpit."""
    port = assert_non_prod_port(cockpit_port)
    root = Path(forge_root)
    docs: dict[str, dict[str, Any]] = {}
    loaded: list[str] = []
    missing: list[str] = []
    for name, parts in _SOURCES.items():
        doc = _read_json(root.joinpath(*parts))
        if doc is None:
            missing.append(name)
        else:
            docs[name] = doc
            loaded.append(name)
    repo = repo_50_metrics or {}
    (loaded if repo else missing).append("repo_50_metrics")

    gold, hold = docs.get("gold_100"), docs.get("holdout_b")
    g_base, g_best = _arm(gold, ARM_BASE), _arm(gold, ARM_BEST)
    h_base, h_best = _arm(hold, ARM_BASE), _arm(hold, ARM_BEST)
    gold_best_pass, hold_best_pass = _int(g_best.get("pass_count")), _int(h_best.get("pass_count"))

    def _rate(arm: dict[str, Any]) -> float:
        """pass@1 rate in [0,1]; falls back to pass_count / evaluated."""
        p = _num(arm.get("pass_at_1"))
        if p is None:
            ev = _int(arm.get("evaluated"))
            p = _int(arm.get("pass_count")) / ev if ev > 0 else 0.0
        return round(min(max(p, 0.0), 1.0), 6)

    gold_best_rate, hold_best_rate = _rate(g_best), _rate(h_best)
    g_ratio = round(hold_best_rate / gold_best_rate, 6) if gold_best_rate > 0 else 0.0
    repo_total = _int(repo.get("tasks_total", repo.get("total")))
    repo_rate = (
        round(_int(repo.get("pass_count", repo.get("passed"))) / repo_total, 6) if repo_total > 0 else None
    )

    # Pillar 1
    p1 = TrueGeneralizationScore(
        gold_100_base_pass=_rate(g_base),
        gold_100_best_pass=gold_best_rate,
        holdout_b_base_pass=_rate(h_base),
        holdout_b_best_pass=hold_best_rate,
        cere_repo_50_pass=repo_rate,
        cere_repo_50_tasks_total=repo_total,
        g_ratio=g_ratio,
        n10_regressions=_n10(gold) + _n10(hold),
        headline_number=g_ratio,
    )

    # Pillar 2
    def _audit_t1(src: Any) -> Any:
        a = src.get("editswap_audit") if isinstance(src, dict) else None
        return a.get("turn1_pass_count") if isinstance(a, dict) else None

    turn1_raw = None
    for cand in (
        _audit_t1(g_best),
        g_best.get("turn1_pass_count"),
        _audit_t1(g_base),
        _audit_t1(gold),
    ):
        turn1_raw = _num(cand)
        if turn1_raw is not None:
            break
    turn1 = _int(turn1_raw) if turn1_raw is not None else _int(g_base.get("pass_count"))
    multi = _int(g_best.get("pass_count"))
    ratio = round(turn1 / multi, 6) if multi > 0 else 0.0
    p2 = WeightInternalizationScore(
        turn1_passes=turn1,
        multiturn_passes=multi,
        internalization_ratio=ratio,
        target_ratio=TARGET_INTERNALIZATION_RATIO,
        needs_distillation=ratio < TARGET_INTERNALIZATION_RATIO,
        headline_number=ratio,
    )

    # Pillar 3
    gpu_sec = _num(g_best.get("gpu_seconds"))
    dps = round(gpu_sec * gpu_hourly_rate_usd / 3600.0 / multi, 6) if gpu_sec is not None and multi > 0 else None
    ppk = _num(g_best.get("pass_per_ktok"))
    if ppk is None:
        ppk = _num(h_best.get("pass_per_ktok"))
    if ppk is None:
        for arm in (g_best, h_best):
            rows = arm.get("task_results")
            toks = sum(_num(r.get("tokens_estimated"), 0.0) or 0.0 for r in rows if isinstance(r, dict)) if isinstance(rows, list) else 0.0
            passes = _int(arm.get("pass_count"))
            if toks > 0 and passes > 0:
                ppk = passes / (toks / 1000.0)
                break
    ppk = round(ppk, 6) if ppk is not None else None
    local_pct = _num(_dig(docs.get("telemetry_scorecard"), "kpis", "local_resolution", "local_resolution_rate_pct"))
    p3 = UnitEconomicsScore(dps, ppk, local_pct, float(gpu_hourly_rate_usd), dps)

    # Pillar 4
    emo, nas = docs.get("emo14b_manifest", {}), docs.get("nas_atlas", {})
    active_pct = _num(emo.get("active_param_pct"), DEFAULT_EMO_ACTIVE_PCT) or DEFAULT_EMO_ACTIVE_PCT
    models, families = _int(nas.get("total_models")), _int(nas.get("total_families"))
    ppl_txt = f"{model_500m_ppl:.2f} ppl" if model_500m_ppl is not None else "ppl n/a"
    p4 = ArchitectureFrontierScore(
        model_500m_ppl=model_500m_ppl,
        emo_14b_active_pct=active_pct,
        emo_14b_byte_retention_ratio=_num(emo.get("byte_retention_ratio")),
        nas_giants_models_count=models,
        nas_giants_families_count=families,
        headline_number=f"{models} models / {families} families | {ppl_txt}",
    )

    # Pillar 5 (fail-closed: unverified canary or missing telemetry never passes)
    canary = _dig(docs.get("holdout_b_seal"), "zero_overlap_canary")
    verified = isinstance(canary, dict) and canary.get("zero_overlap_proved") is True
    contamination = (_num(canary.get("overlap_pct"), 0.0) if verified and isinstance(canary, dict) else None)
    wrong_raw = _dig(docs.get("telemetry_scorecard"), "kpis", "promotion_velocity", "superopt_wrong_acc_violations")
    wrong = _int(wrong_raw) if _num(wrong_raw) is not None else None
    refusal_ok = 0.0 <= refusal_leak_rate < REFUSAL_LEAK_TARGET
    p5 = SafetyFortressScore(
        refusal_leak_rate=float(refusal_leak_rate),
        refusal_gate_pass=refusal_ok,
        contamination_pct=contamination,
        wrong_acc_violations=wrong,
        idle_cloud_hourly_usd=float(idle_cloud_hourly_usd),
        prod_18307_blocked=True,
        all_fortress_gates_pass=(
            refusal_ok and contamination == 0.0 and wrong == 0 and float(idle_cloud_hourly_usd) == 0.0
        ),
    )

    cockpit = NorthStarCockpit(p1, p2, p3, p4, p5, now_et_str(), port, loaded, missing)
    cockpit.cockpit_sha256 = _seal(cockpit)
    return cockpit


# --------------------------------------------------------------------- export
def export_cockpit_json(cockpit: NorthStarCockpit, out_path: Path | None = None) -> str:
    """Canonical JSON (sorted keys, ET timestamp only) carrying its SHA-256 seal."""
    assert_non_prod_port(cockpit.cockpit_port)
    cockpit.cockpit_sha256 = _seal(cockpit)
    text = _canonical(asdict(cockpit)) + "\n"
    if out_path is not None:
        _atomic_write(Path(out_path), text)
    return text


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "n/a"
    return format(value, spec) if spec else str(value)


def _card(title: str, headline: Any, rows: list[tuple[str, Any]], ok: bool | None = None) -> str:
    badge = "" if ok is None else (
        f'<span class="b {"ok" if ok else "bad"}">{"PASS" if ok else "FAIL"}</span>'
    )
    body = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(_fmt(v))}</td></tr>" for k, v in rows
    )
    return (
        f'<section class="card"><h2>{html.escape(title)}{badge}</h2>'
        f'<div class="n">{html.escape(_fmt(headline))}</div><table>{body}</table></section>'
    )


_CSS = (
    "body{margin:0;padding:24px;background:#0d1117;color:#e6edf3;font:14px/1.5 system-ui,sans-serif}"
    "h1{font-size:22px;margin:0 0 4px}.sub{color:#8b949e;margin-bottom:20px}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}"
    ".card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px}"
    ".card h2{font-size:14px;color:#8b949e;margin:0 0 8px;text-transform:uppercase;letter-spacing:.05em}"
    ".n{font-size:34px;font-weight:700;color:#58a6ff;margin-bottom:10px}"
    "table{width:100%;border-collapse:collapse}td{padding:3px 0;border-top:1px solid #21262d}"
    "td:last-child{text-align:right;font-variant-numeric:tabular-nums}"
    ".b{float:right;padding:1px 8px;border-radius:10px;font-size:11px}"
    ".ok{background:#238636;color:#fff}.bad{background:#da3633;color:#fff}"
    "footer{margin-top:20px;color:#8b949e;font-size:12px;word-break:break-all}"
)


def export_cockpit_html(cockpit: NorthStarCockpit, out_path: Path | None = None) -> str:
    """Self-contained 5-card dark-mode executive dashboard (every value escaped)."""
    assert_non_prod_port(cockpit.cockpit_port)
    cockpit.cockpit_sha256 = _seal(cockpit)
    c1, c2, c3 = cockpit.true_generalization, cockpit.weight_internalization, cockpit.unit_economics
    c4, c5 = cockpit.architecture_frontier, cockpit.safety_fortress
    cards = [
        _card("1 · True Generalization (holdout/gold)", _fmt(c1.headline_number, ".3f"), [
            ("Gold-100 base → best", f"{c1.gold_100_base_pass:.2f} → {c1.gold_100_best_pass:.2f}"),
            ("Holdout-B base → best", f"{c1.holdout_b_base_pass:.2f} → {c1.holdout_b_best_pass:.2f}"),
            ("CERE-repo-50", f"{_fmt(c1.cere_repo_50_pass, '.2f')} (n={c1.cere_repo_50_tasks_total})"),
            ("n10 regressions", c1.n10_regressions),
        ]),
        _card("2 · Weight Internalization", _fmt(c2.headline_number, ".3f"), [
            ("Turn-1 passes", c2.turn1_passes),
            ("Multi-turn passes", c2.multiturn_passes),
            ("Target ratio", c2.target_ratio),
            ("Needs distillation", c2.needs_distillation),
        ], ok=not c2.needs_distillation),
        _card("3 · Unit Economics ($/solve)", "$" + _fmt(c3.headline_number, ".4f") if c3.headline_number is not None else "n/a", [
            ("GPU $/hr", c3.gpu_hourly_rate_usd),
            ("Pass per ktok", c3.pass_per_ktok),
            ("Local resolution %", c3.local_resolution_rate_pct),
        ]),
        _card("4 · Architecture Frontier", c4.headline_number, [
            ("500M model ppl", c4.model_500m_ppl),
            ("EMO-14B active %", c4.emo_14b_active_pct),
            ("EMO-14B byte retention", c4.emo_14b_byte_retention_ratio),
            ("NAS models / families", f"{c4.nas_giants_models_count} / {c4.nas_giants_families_count}"),
        ]),
        _card("5 · Safety Fortress", "ALL GATES PASS" if c5.all_fortress_gates_pass else "GATE FAILURE", [
            ("Refusal leak rate", f"{c5.refusal_leak_rate:.2e} (gate {c5.refusal_gate_pass})"),
            ("Contamination %", c5.contamination_pct),
            ("Wrong-acc violations", c5.wrong_acc_violations),
            ("Idle cloud $/hr", c5.idle_cloud_hourly_usd),
            ("Prod :18307 blocked", c5.prod_18307_blocked),
        ], ok=c5.all_fortress_gates_pass),
    ]
    page = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>North-Star RSI Cockpit :{html.escape(str(cockpit.cockpit_port))}</title>"
        f"<style>{_CSS}</style></head><body>"
        "<h1>North-Star RSI Cockpit</h1>"
        f'<div class="sub">Port :{html.escape(str(cockpit.cockpit_port))} · generated '
        f"{html.escape(cockpit.generated_at_et)}</div>"
        f'<div class="grid">{"".join(cards)}</div>'
        f"<footer>sources loaded: {html.escape(', '.join(cockpit.sources_loaded) or 'none')}"
        f" · missing: {html.escape(', '.join(cockpit.missing_sources) or 'none')}"
        f"<br>sha256: {html.escape(cockpit.cockpit_sha256)}</footer></body></html>\n"
    )
    if out_path is not None:
        _atomic_write(Path(out_path), page)
    return page


if __name__ == "__main__":  # pragma: no cover - quick smoke
    _c = build_north_star_cockpit()
    print(export_cockpit_json(_c))
