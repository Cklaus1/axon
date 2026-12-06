"""CERE Intelligence Transfer Benchmark (CITB) + sealed CERE-Temporal-Knowledge-50 (Split-D).

* Frontier Gap Recovery engine: ``R = (S_aug - S_base) / (S_frontier - S_base)`` with exact
  full-precision McNemar p-values, deterministic paired bootstrap CIs and unit economics.
* CERE-Temporal-Knowledge-50 (Split-D): 50 sealed, deterministically graded temporal / factual tasks
  (5 tracks x 10) with abstention calibration and contradiction-trap detection.
* Offline + live CLI. The production GPU1 endpoint (:18307) is hard-blocked; API keys and bearer tokens
  are never printed, logged, embedded in errors or serialized. All timestamps are US Eastern.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

LOG = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"
PROD_PORT = 18307
DEFAULT_DEV_ENDPOINT = "http://127.0.0.1:18309"
DEFAULT_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
FALLBACK_READY_JSON = Path("/opt/cere-inkling-dev/ready.json")
DEFAULT_GEMINI_ENV_FILE = Path("/root/.config/cere/gemini.env")
DEFAULT_RECEIPTS_DIR = Path("/var/lib/axon-forge/waves-live-receipts")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MAX_USD = 1.0
DEFAULT_BOOTSTRAP_SEED = 20261206
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
MIN_BOOTSTRAP_RESAMPLES = 1000
SCHEMA = "cere.intelligence.citb/v1"

SPLIT_D_SUITE = "CERE-Temporal-Knowledge-50"
GOLD_SUITE = "CERE-Gold-100"
HOLDOUT_SUITE = "Holdout-B"
REPO_SUITE = "CERE-Repo-50"


def now_et_str() -> str:
    """Current time, US Eastern only (never UTC)."""
    return datetime.now(ET).strftime(ET_FORMAT)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- endpoint + secret safety
class ProdEndpointBlockedError(RuntimeError):
    """Raised when anything targets production GPU1 (:18307)."""


def assert_dev_endpoint_only(endpoint: str) -> str:
    """Return ``endpoint`` unchanged if it is not the production port; otherwise raise."""
    text = str(endpoint)
    parsed = urlparse(text if "://" in text else f"http://{text}")
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port == PROD_PORT or re.search(rf":0*{PROD_PORT}(?!\d)", text):
        raise ProdEndpointBlockedError(f"production endpoint :{PROD_PORT} is blocked")
    return endpoint


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)(?:api[_-]?key|x-goog-api-key|token)\s*[=:]\s*[^\s&\"',}]{6,}"),
    re.compile(r"(?i)([?&]key=)[^\s&\"']+"),
)


def redact_secrets(text: str) -> str:
    """Best-effort scrub of bearer tokens / API keys from free text (defence in depth)."""
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


class GeminiCallError(RuntimeError):
    """Gemini call failed; the message never contains keys or key-bearing URLs."""


class DevCallError(RuntimeError):
    """Dev endpoint call failed; the message never contains bearer tokens."""


class BudgetExceededError(RuntimeError):
    """Raised before a Gemini call that would exceed ``--max-usd``."""


def _read_json_optional(path: Path) -> Any | None:
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if not raw.strip():
        return None
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None


def resolve_ready_json(path: Path | str | None = None) -> Path:
    """Return the ready.json to use: ``path`` when it exists, else the /opt fallback for the default."""
    p = Path(path) if path is not None else DEFAULT_READY_JSON
    if p.exists():
        return p
    if p == DEFAULT_READY_JSON and FALLBACK_READY_JSON.exists():
        return FALLBACK_READY_JSON
    return p


def load_dev_bearer_token(ready_json: Path | str | None = None) -> tuple[str | None, str | None]:
    """Return ``(token, model)`` from the dev ready.json. The token is never logged."""
    data = _read_json_optional(resolve_ready_json(ready_json))
    if not isinstance(data, dict):
        return None, None
    token = data.get("token") or data.get("bearer_token") or data.get("api_key")
    model = data.get("model")
    return (str(token).strip() if token else None), (str(model) if model else None)


def load_gemini_api_key(env_file: Path | str = DEFAULT_GEMINI_ENV_FILE) -> str:
    """Read ``GEMINI_API_KEY`` strictly from the env file; errors never contain the key."""
    try:
        text = Path(env_file).read_text(encoding="utf-8")
    except OSError:
        raise GeminiCallError("gemini key file unreadable") from None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if line.startswith("GEMINI_API_KEY="):
            value = line.split("=", 1)[1].strip().strip("'\"")
            if value:
                return value
    raise GeminiCallError("GEMINI_API_KEY not present in key file")


# --------------------------------------------------------------------------- statistics
def mcnemar_exact_two_sided_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value at full IEEE-754 precision.

    ``n01`` = baseline fail / augmented pass (wins); ``n10`` = baseline pass / augmented fail.
    """
    if isinstance(n01, bool) or isinstance(n10, bool) or int(n01) != n01 or int(n10) != n10:
        raise ValueError("n01 and n10 must be integers")
    n01, n10 = int(n01), int(n10)
    if n01 < 0 or n10 < 0:
        raise ValueError("n01 and n10 must be non-negative")
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    if n <= 1020:
        tail = sum(math.comb(n, i) for i in range(k + 1))
        p = 2.0 * math.ldexp(float(tail), -n)
    else:
        ln2n = n * math.log(2.0)
        logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - ln2n for i in range(k + 1)]
        top = max(logs)
        lse = top + math.log(sum(math.exp(v - top) for v in logs))
        p = 2.0 * math.exp(lse)
    return min(1.0, max(0.0, p))


def _as_floats(values: Sequence[float | bool], name: str) -> list[float]:
    out = [float(v) for v in values]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


@dataclasses.dataclass(frozen=True)
class BootstrapResult:
    delta_ci_low: float
    delta_ci_high: float
    r_ci_low: float | None
    r_ci_high: float | None
    n_resamples: int
    n_valid_r_resamples: int
    seed: int
    confidence: float


def paired_bootstrap_ci(base_scores: Sequence[float | bool], aug_scores: Sequence[float | bool],
                        s_frontier: float | None = None,
                        frontier_scores: Sequence[float | bool] | None = None, *,
                        n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_BOOTSTRAP_SEED,
                        confidence: float = 0.95) -> BootstrapResult:
    """Deterministic paired bootstrap CI on ``delta`` and ``R`` (task-level resampling)."""
    if n_resamples < MIN_BOOTSTRAP_RESAMPLES:
        raise ValueError(f"n_resamples must be >= {MIN_BOOTSTRAP_RESAMPLES}, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    base = _as_floats(base_scores, "base_scores")
    aug = _as_floats(aug_scores, "aug_scores")
    if len(base) != len(aug):
        raise ValueError("base_scores and aug_scores must be the same length (paired)")
    front = _as_floats(frontier_scores, "frontier_scores") if frontier_scores is not None else None
    if front is not None and len(front) != len(base):
        raise ValueError("frontier_scores must be paired with base_scores")
    n = len(base)
    rng = random.Random(seed)
    deltas: list[float] = []
    ratios: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sb = sum(base[i] for i in idx) / n
        sa = sum(aug[i] for i in idx) / n
        deltas.append(sa - sb)
        if front is not None:
            sf = sum(front[i] for i in idx) / n
        elif s_frontier is not None:
            sf = float(s_frontier)
        else:
            continue
        if sf > sb:
            ratios.append((sa - sb) / (sf - sb))
    alpha = (1.0 - confidence) / 2.0
    deltas.sort()
    d_lo, d_hi = _percentile(deltas, alpha), _percentile(deltas, 1.0 - alpha)
    r_lo = r_hi = None
    if len(ratios) >= 10:
        ratios.sort()
        r_lo, r_hi = _percentile(ratios, alpha), _percentile(ratios, 1.0 - alpha)
    return BootstrapResult(d_lo, d_hi, r_lo, r_hi, n_resamples, len(ratios), seed, confidence)


# --------------------------------------------------------------------------- frontier gap recovery
def _div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return num / den


def _passed(v: float | bool) -> bool:
    return bool(v) if isinstance(v, bool) else float(v) >= 0.5


@dataclasses.dataclass
class CitbComparison:
    """One base vs augmented vs frontier comparison on a single suite."""

    suite: str
    split: str
    s_base: float
    s_aug: float
    s_frontier: float | None
    delta: float
    frontier_gap: float | None
    frontier_gap_recovery: float | None
    gap_status: str
    surpassed_frontier: bool
    frontier_retention_ratio: float | None
    n_tasks: int | None = None
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    r_ci_low: float | None = None
    r_ci_high: float | None = None
    bootstrap_resamples: int | None = None
    bootstrap_seed: int | None = None
    mcnemar_p: float | None = None
    n01: int | None = None
    n10: int | None = None
    n11: int | None = None
    n00: int | None = None
    discordant_pairs: int | None = None
    gpu_hours: float | None = None
    total_usd: float | None = None
    R_per_gpu_hr: float | None = None
    R_per_usd: float | None = None
    delta_pass_per_gpu_hr: float | None = None
    active_param_efficiency_ratio: float | None = None
    active_param_compression_ratio: float | None = None
    generalization_ratio: float | None = None
    seen: bool = False
    source: str = "explicit"


def compute_frontier_gap_recovery(
    suite: str = "adhoc", split: str = "unspecified", *,
    s_base: float | None = None, s_aug: float | None = None, s_frontier: float | None = None,
    base_scores: Sequence[float | bool] | None = None, aug_scores: Sequence[float | bool] | None = None,
    frontier_scores: Sequence[float | bool] | None = None,
    n01: int | None = None, n10: int | None = None,
    gpu_hours: float | None = None, total_usd: float | None = None,
    small_active_params_b: float | None = None, frontier_active_params_b: float | None = None,
    delta_seen: float | None = None, delta_unseen: float | None = None,
    n_tasks: int | None = None, seen: bool = False, source: str = "explicit",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> CitbComparison:
    """Compute ``R = (S_aug - S_base) / (S_frontier - S_base)`` plus CIs, McNemar and unit economics.

    Scores come from the scalar arguments or, when per-task vectors are supplied, from their means.
    """
    base_v = _as_floats(base_scores, "base_scores") if base_scores is not None else None
    aug_v = _as_floats(aug_scores, "aug_scores") if aug_scores is not None else None
    front_v = _as_floats(frontier_scores, "frontier_scores") if frontier_scores is not None else None
    if (base_v is None) != (aug_v is None):
        raise ValueError("base_scores and aug_scores must be supplied together")
    if base_v is not None and aug_v is not None:
        if len(base_v) != len(aug_v):
            raise ValueError("base_scores and aug_scores must be the same length (paired)")
        if front_v is not None and len(front_v) != len(base_v):
            raise ValueError("frontier_scores must be paired with base_scores")
        s_base = sum(base_v) / len(base_v) if s_base is None else s_base
        s_aug = sum(aug_v) / len(aug_v) if s_aug is None else s_aug
        if s_frontier is None and front_v is not None:
            s_frontier = sum(front_v) / len(front_v)
        n_tasks = len(base_v) if n_tasks is None else n_tasks
    if s_base is None or s_aug is None:
        raise ValueError("s_base and s_aug (or per-task score vectors) are required")
    s_base, s_aug = float(s_base), float(s_aug)
    delta = s_aug - s_base

    frontier_gap: float | None = None
    r: float | None = None
    surpassed = False
    if s_frontier is None:
        status = "frontier_unavailable"
    else:
        s_frontier = float(s_frontier)
        frontier_gap = s_frontier - s_base
        if s_frontier > s_base:
            r = delta / frontier_gap
            surpassed = s_aug > s_frontier or r > 1.0
            if r > 1.0:
                status = "donor_surpass"
            elif r < 0.0:
                status = "regression"
            elif r == 0.0:
                status = "no_change"
            else:
                status = "recovered"
        else:
            status = "degenerate_frontier_gap"
    retention = _div(s_aug, s_frontier)

    d_lo = d_hi = r_lo = r_hi = None
    boot_n = boot_seed = None
    if base_v is not None and aug_v is not None:
        boot = paired_bootstrap_ci(base_v, aug_v, s_frontier=s_frontier if front_v is None else None,
                                   frontier_scores=front_v, n_resamples=n_resamples, seed=seed)
        d_lo, d_hi, r_lo, r_hi = boot.delta_ci_low, boot.delta_ci_high, boot.r_ci_low, boot.r_ci_high
        boot_n, boot_seed = boot.n_resamples, boot.seed
        if s_frontier is None:
            r_lo = r_hi = None
        pb = [_passed(v) for v in base_v]
        pa = [_passed(v) for v in aug_v]
        if n01 is None and n10 is None:
            n01 = sum(1 for b, a in zip(pb, pa) if (not b) and a)
            n10 = sum(1 for b, a in zip(pb, pa) if b and (not a))
        n11 = sum(1 for b, a in zip(pb, pa) if b and a)
        n00 = sum(1 for b, a in zip(pb, pa) if (not b) and (not a))
    else:
        n11 = n00 = None

    p = None
    discordant = None
    if n01 is not None or n10 is not None:
        n01, n10 = int(n01 or 0), int(n10 or 0)
        p = mcnemar_exact_two_sided_p(n01, n10)
        discordant = n01 + n10

    r_per_gpu = _div(r, gpu_hours)
    r_per_usd = _div(r, total_usd)
    d_per_gpu = _div(delta, gpu_hours)
    eff = compression = None
    if s_frontier is not None and s_frontier > 0 and (small_active_params_b or 0) > 0 \
            and (frontier_active_params_b or 0) > 0:
        eff = (s_aug / small_active_params_b) / (s_frontier / frontier_active_params_b)  # type: ignore[operator]
    if (small_active_params_b or 0) > 0 and (frontier_active_params_b or 0) > 0:
        compression = frontier_active_params_b / small_active_params_b  # type: ignore[operator]
    g_ratio = None
    if delta_seen is not None and delta_unseen is not None and delta_seen != 0:
        g_ratio = delta_unseen / delta_seen

    return CitbComparison(
        suite=suite, split=split, s_base=s_base, s_aug=s_aug, s_frontier=s_frontier, delta=delta,
        frontier_gap=frontier_gap, frontier_gap_recovery=r, gap_status=status, surpassed_frontier=surpassed,
        frontier_retention_ratio=retention, n_tasks=n_tasks, delta_ci_low=d_lo, delta_ci_high=d_hi,
        r_ci_low=r_lo, r_ci_high=r_hi, bootstrap_resamples=boot_n, bootstrap_seed=boot_seed, mcnemar_p=p,
        n01=n01, n10=n10, n11=n11, n00=n00, discordant_pairs=discordant,
        gpu_hours=gpu_hours, total_usd=total_usd, R_per_gpu_hr=r_per_gpu, R_per_usd=r_per_usd,
        delta_pass_per_gpu_hr=d_per_gpu, active_param_efficiency_ratio=eff,
        active_param_compression_ratio=compression, generalization_ratio=g_ratio, seen=seen, source=source)


# --------------------------------------------------------------------------- scorecard
@dataclasses.dataclass
class CitbSuiteSummary:
    suite: str
    split: str
    role: str  # "seen" | "unseen"
    status: str  # "measured" | "reference_only" | "missing"
    n_tasks: int | None = None
    s_base: float | None = None
    s_aug: float | None = None
    s_frontier: float | None = None
    delta: float | None = None
    frontier_gap_recovery: float | None = None
    gap_status: str | None = None
    mcnemar_p: float | None = None
    seal_sha256: str | None = None
    source: str | None = None
    notes: str | None = None


@dataclasses.dataclass
class CitbReport:
    schema: str
    generated_at_et: str
    comparisons: list[CitbComparison]
    suites: list[CitbSuiteSummary]
    macro_R: float | None
    macro_delta: float | None
    delta_seen: float | None
    delta_unseen_mean: float | None
    generalization_ratio: float | None
    receipts_loaded: list[str]
    receipts_skipped: list[str]
    repo_50_reference: dict[str, Any] | None = None
    report_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


SUITE_SPECS: tuple[tuple[str, str, str], ...] = (
    (GOLD_SUITE, "Split-B", "seen"),
    (HOLDOUT_SUITE, "Split-C", "unseen"),
    (REPO_SUITE, "Split-R", "unseen"),
    (SPLIT_D_SUITE, "Split-D", "unseen"),
)


def _load_five_arm_receipt(path: Path, suite: str, split: str, seen: bool,
                           s_frontier: float | None) -> CitbComparison | None:
    data = _read_json_optional(path)
    if not isinstance(data, dict) or not isinstance(data.get("arms"), dict):
        return None
    arms: dict[str, Any] = data["arms"]
    base_key = next((k for k in arms if k.startswith("arm0")), None)
    if base_key is None:
        return None
    base = arms[base_key]
    best_key, best = None, None
    for k, arm in arms.items():
        if k == base_key or not isinstance(arm, dict) or "pass_at_1" not in arm:
            continue
        if best is None or float(arm["pass_at_1"]) > float(best["pass_at_1"]):
            best_key, best = k, arm
    if best is None:
        return None
    mc = best.get("mcnemar") if isinstance(best.get("mcnemar"), dict) else {}
    n01 = mc.get("n01_wins")
    n10 = mc.get("n10_regressions")
    base_scores = aug_scores = None
    tb = {t.get("task_id"): bool(t.get("passed")) for t in base.get("task_results", []) if isinstance(t, dict)}
    ta = {t.get("task_id"): bool(t.get("passed")) for t in best.get("task_results", []) if isinstance(t, dict)}
    common = sorted(set(tb) & set(ta))
    if common and None not in common:
        base_scores = [tb[i] for i in common]
        aug_scores = [ta[i] for i in common]
    if s_frontier is None:
        for key in ("s_frontier", "frontier_pass_at_1"):
            if isinstance(data.get(key), (int, float)):
                s_frontier = float(data[key])
    gpu_s = best.get("gpu_seconds")
    gpu_hours = (float(gpu_s) / 3600.0) if isinstance(gpu_s, (int, float)) and gpu_s > 0 else None
    common_kw: dict[str, Any] = dict(
        s_frontier=s_frontier, gpu_hours=gpu_hours, seen=seen, source=f"{path.parent.name}/{path.name}",
        n_tasks=int(best.get("evaluated") or best.get("total") or 0) or None)
    if base_scores is not None and aug_scores is not None:
        cmp_ = compute_frontier_gap_recovery(
            suite, split, base_scores=base_scores, aug_scores=aug_scores,
            s_base=float(base["pass_at_1"]), s_aug=float(best["pass_at_1"]),
            n01=int(n01) if n01 is not None else None, n10=int(n10) if n10 is not None else None, **common_kw)
    else:
        cmp_ = compute_frontier_gap_recovery(
            suite, split, s_base=float(base["pass_at_1"]), s_aug=float(best["pass_at_1"]),
            n01=int(n01) if n01 is not None else None, n10=int(n10) if n10 is not None else None, **common_kw)
    cmp_.source += f"#{best_key}"
    return cmp_


def _load_split_d_receipt(path: Path) -> CitbComparison | None:
    data = _read_json_optional(path)
    if not isinstance(data, dict):
        return None
    body = data.get("comparison", data)
    if not isinstance(body, dict) or "s_base" not in body or "s_aug" not in body:
        return None
    n01, n10 = body.get("n01"), body.get("n10")
    return compute_frontier_gap_recovery(
        SPLIT_D_SUITE, "Split-D", s_base=body["s_base"], s_aug=body["s_aug"], s_frontier=body.get("s_frontier"),
        n01=n01, n10=n10, gpu_hours=body.get("gpu_hours"), total_usd=body.get("total_usd"),
        n_tasks=body.get("n_tasks"), source=path.name)


def _mean(vals: Sequence[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def aggregate_citb_scorecard(comparisons: Sequence[CitbComparison] | None = None,
                             receipts_dir: Path | str | None = DEFAULT_RECEIPTS_DIR, *,
                             frontier_by_suite: Mapping[str, float] | None = None) -> CitbReport:
    """Combine the four CERE suites from live receipts and/or explicit comparisons into one report."""
    frontier_by_suite = dict(frontier_by_suite or {})
    by_suite: dict[str, CitbComparison] = {}
    loaded: list[str] = []
    skipped: list[str] = []
    repo_ref: dict[str, Any] | None = None
    repo_seal: str | None = None
    rdir = Path(receipts_dir) if receipts_dir is not None else None

    def attempt(rel: str, fn: Callable[[Path], Any]) -> Any:
        assert rdir is not None
        p = rdir / rel
        if not p.is_file():
            skipped.append(f"{rel}: missing")
            return None
        try:
            out = fn(p)
        except (OSError, ValueError, KeyError, TypeError):
            out = None
        if out is None:
            skipped.append(f"{rel}: empty_or_unparseable")
        else:
            loaded.append(rel)
        return out

    if rdir is not None and rdir.is_dir():
        for suite, split, rel in ((GOLD_SUITE, "Split-B", "gen3_arm8v2_gold100_100tasks/five_arm_ablation_results.json"),
                                  (HOLDOUT_SUITE, "Split-C", "gen3_arm8v2_holdoutb_100tasks/five_arm_ablation_results.json")):
            cmp_ = attempt(rel, lambda p, s=suite, sp=split: _load_five_arm_receipt(
                p, s, sp, sp == "Split-B", frontier_by_suite.get(s)))
            if cmp_ is not None:
                by_suite[suite] = cmp_

        def _repo(p: Path) -> dict[str, Any] | None:
            d = _read_json_optional(p)
            return d if isinstance(d, dict) and d.get("total_repos") else None

        repo = attempt("cere_repo_50_seal_and_reference_audit.json", _repo)
        if repo:
            total = int(repo["total_repos"])
            audit = repo.get("zero_overlap_audit") if isinstance(repo.get("zero_overlap_audit"), dict) else {}
            repo_seal = repo.get("seal_sha256")
            repo_ref = {
                "total_repos": total, "seal_sha256": repo_seal,
                "starter_pass_rate": int(repo.get("starter_passed", 0)) / total,
                "reference_pass_rate": int(repo.get("reference_passed", 0)) / total,
                "zero_overlap_ok": bool(audit.get("ok")) if audit else None,
                "id_collisions": len(audit.get("id_collisions", [])) if audit else None,
                "prompt_collisions": len(audit.get("prompt_collisions", [])) if audit else None,
                "shingle_overlaps": len(audit.get("shingle_overlaps", [])) if audit else None,
            }
        sd = attempt("cere_citb_split_d_receipt.json", _load_split_d_receipt)
        if sd is not None:
            by_suite[SPLIT_D_SUITE] = sd
    for c in comparisons or ():
        by_suite[c.suite] = c  # explicit comparisons override loaded receipts

    seen_names = {s for s, _, role in SUITE_SPECS if role == "seen"}
    ordered = [by_suite[s] for s, _, _ in SUITE_SPECS if s in by_suite]
    ordered += [c for s, c in by_suite.items() if s not in {x for x, _, _ in SUITE_SPECS}]
    seen_deltas = [c.delta for c in ordered if c.suite in seen_names or c.seen]
    unseen_deltas = [c.delta for c in ordered if not (c.suite in seen_names or c.seen)]
    delta_seen = _mean(seen_deltas)
    delta_unseen = _mean(unseen_deltas)
    g_ratio = delta_unseen / delta_seen if delta_seen not in (None, 0) and delta_unseen is not None else None  # type: ignore[operator]
    for c in ordered:
        if c.suite not in seen_names and not c.seen and delta_seen not in (None, 0):
            c.generalization_ratio = c.delta / delta_seen  # type: ignore[operator]

    summaries: list[CitbSuiteSummary] = []
    for suite, split, role in SUITE_SPECS:
        c = by_suite.get(suite)
        if c is not None:
            summaries.append(CitbSuiteSummary(
                suite, split, role, "measured", c.n_tasks, c.s_base, c.s_aug, c.s_frontier, c.delta,
                c.frontier_gap_recovery, c.gap_status, c.mcnemar_p, None, c.source))
        elif suite == REPO_SUITE and repo_ref is not None:
            summaries.append(CitbSuiteSummary(
                suite, split, role, "reference_only", repo_ref["total_repos"], repo_ref["starter_pass_rate"], None,
                repo_ref["reference_pass_rate"], None, None, None, None, repo_seal,
                "cere_repo_50_seal_and_reference_audit.json", "starter vs reference only; no augmented arm"))
        else:
            summaries.append(CitbSuiteSummary(suite, split, role, "missing"))
    rs = [c.frontier_gap_recovery for c in ordered if c.frontier_gap_recovery is not None]
    report = CitbReport(
        schema=SCHEMA, generated_at_et=now_et_str(), comparisons=ordered, suites=summaries, macro_R=_mean(rs),
        macro_delta=_mean([c.delta for c in ordered]), delta_seen=delta_seen, delta_unseen_mean=delta_unseen,
        generalization_ratio=g_ratio, receipts_loaded=loaded, receipts_skipped=skipped, repo_50_reference=repo_ref)
    body = report.to_dict()
    body["report_sha256"] = ""
    body["generated_at_et"] = ""
    report.report_sha256 = _sha(body)
    return report


# --------------------------------------------------------------------------- Split-D task model
TRACKS: tuple[str, ...] = (
    "historical_chronology_and_causality",
    "scientific_and_mathematical_laws",
    "systems_protocols_and_rfcs",
    "contradiction_and_version_resolution",
    "cross_domain_relational_synthesis",
)
CHECK_TYPES: tuple[str, ...] = ("exact_normalized", "numeric_tol", "set_match", "ordered_sequence",
                                "temporal_validity")
DIFFICULTIES: tuple[str, ...] = ("medium", "hard", "frontier")
ABSTAIN = "ABSTAIN"
_TASK_ID_RE = re.compile(r"CERE-TK-\d{3}")
_FORBIDDEN_ID_RE = re.compile(r"\bO\d+\b")


class TemporalBenchmarkOverlapError(RuntimeError):
    """Raised when CERE-Temporal-Knowledge-50 overlaps another CERE suite."""


@dataclasses.dataclass(frozen=True)
class TemporalKnowledgeTask:
    task_id: str
    track: str
    question: str
    effective_year: int | None
    expected_answer: str
    acceptable_aliases: tuple[str, ...]
    required_facts: tuple[tuple[str, str, str], ...]
    contradiction_trap: str | None
    verifiable_check_type: str
    ground_truth_triple_ids: tuple[str, ...]
    difficulty: str
    numeric_tolerance: float = 1e-3
    out_of_period_markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _TASK_ID_RE.fullmatch(self.task_id) or _FORBIDDEN_ID_RE.search(self.task_id):
            raise ValueError(f"bad task id {self.task_id!r}")
        if self.track not in TRACKS:
            raise ValueError(f"bad track for {self.task_id}")
        if self.verifiable_check_type not in CHECK_TYPES:
            raise ValueError(f"bad check type for {self.task_id}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"bad difficulty for {self.task_id}")
        if not self.required_facts or not self.ground_truth_triple_ids:
            raise ValueError(f"{self.task_id} needs required_facts and ground_truth_triple_ids")
        if not self.question.strip() or not self.expected_answer.strip():
            raise ValueError(f"{self.task_id} needs a question and expected answer")


def _t(num: int, question: str, answer: str, check: str, difficulty: str,
       facts: Sequence[tuple[str, str, str]], *, year: int | None = None, aliases: Sequence[str] = (),
       trap: str | None = None, markers: Sequence[str] = (), tol: float = 1e-3) -> TemporalKnowledgeTask:
    track = TRACKS[(num - 1) // 10]
    return TemporalKnowledgeTask(
        task_id=f"CERE-TK-{num:03d}", track=track, question=question, effective_year=year,
        expected_answer=answer, acceptable_aliases=tuple(aliases),
        required_facts=tuple(tuple(f) for f in facts),  # type: ignore[arg-type]
        contradiction_trap=trap, verifiable_check_type=check,
        ground_truth_triple_ids=tuple(f"tk-triple-{num:03d}-{i + 1}" for i in range(len(facts))),
        difficulty=difficulty, numeric_tolerance=tol, out_of_period_markers=tuple(markers))


def _historical() -> list[TemporalKnowledgeTask]:
    return [
        _t(1, "As of 1 January 1985, which city was the capital of West Germany (the Federal Republic of Germany)?",
           "Bonn", "temporal_validity", "medium",
           [("Bonn", "was_capital_of", "West Germany 1949-1990")], year=1985, aliases=("City of Bonn",),
           trap="Berlin", markers=("Berlin",)),
        _t(2, "In what year did the Berlin Wall fall?", "1989", "exact_normalized", "medium",
           [("Berlin Wall", "opened_on", "1989-11-09")], aliases=("November 9, 1989", "9 November 1989")),
        _t(3, "Order these events from earliest to latest: Storming of the Bastille, Magna Carta, "
              "Peace of Westphalia, US Declaration of Independence.",
           "Magna Carta -> Peace of Westphalia -> US Declaration of Independence -> Storming of the Bastille",
           "ordered_sequence", "hard",
           [("Magna Carta", "sealed_in", "1215"), ("Peace of Westphalia", "signed_in", "1648"),
            ("US Declaration of Independence", "adopted_in", "1776"),
            ("Storming of the Bastille", "occurred_in", "1789")]),
        _t(4, "How many days elapsed from the launch of Sputnik 1 (1957-10-04) to the flight of Vostok 1 "
              "(1961-04-12)? End with 'Answer: <integer>'.",
           "1286", "numeric_tol", "hard",
           [("Sputnik 1", "launched_on", "1957-10-04"), ("Vostok 1", "flew_on", "1961-04-12")], tol=0.0),
        _t(5, "Who held the office of President of the United States on 1 January 1975?", "Gerald Ford",
           "temporal_validity", "medium",
           [("Gerald Ford", "president_during", "1974-08-09 to 1977-01-20")], year=1975,
           aliases=("Gerald R. Ford", "President Ford", "Ford"), trap="Richard Nixon",
           markers=("Richard Nixon", "Nixon")),
        _t(6, "In 1900, which state governed the region of Alsace-Lorraine?", "Germany", "temporal_validity",
           "hard", [("Alsace-Lorraine", "annexed_by_Germany", "1871"),
                    ("Alsace-Lorraine", "returned_to_France", "1918")],
           year=1900, aliases=("German Empire", "the German Empire", "Imperial Germany"),
           trap="France", markers=("France",)),
        _t(7, "On what date (YYYY-MM-DD) did the Treaty of Versailles enter into force?", "1920-01-10",
           "exact_normalized", "hard", [("Treaty of Versailles", "entered_into_force", "1920-01-10")],
           aliases=("10 January 1920", "January 10, 1920")),
        _t(8, "Name the three original signatory countries of the Tripartite Pact of September 1940.",
           "Germany, Italy, Japan", "set_match", "medium",
           [("Tripartite Pact", "signed_on", "1940-09-27"),
            ("Tripartite Pact", "original_signatories", "Germany, Italy, Japan")]),
        _t(9, "In what year did euro banknotes and coins enter circulation?", "2002", "exact_normalized",
           "medium", [("Euro banknotes and coins", "entered_circulation", "2002-01-01")]),
        _t(10, "As of 1 January 1961, which city was the capital of Brazil?", "Brasília", "temporal_validity",
           "hard", [("Brasília", "inaugurated_as_capital", "1960-04-21")], year=1961, aliases=("Brasilia",),
           trap="Rio de Janeiro", markers=("Rio de Janeiro",)),
    ]


def _science() -> list[TemporalKnowledgeTask]:
    return [
        _t(11, "What is the exact SI value of the speed of light in vacuum, in metres per second? "
               "End with 'Answer: <number>'.", "299792458", "numeric_tol", "medium",
           [("speed of light in vacuum", "exact_value_m_per_s", "299792458")], tol=0.0),
        _t(12, "Since the 2019 SI redefinition, what is the exact value of the Boltzmann constant in J/K? "
               "End with 'Answer: <number>'.", "1.380649e-23", "numeric_tol", "hard",
           [("Boltzmann constant", "exact_value_J_per_K_since_2019", "1.380649e-23")], year=2019, tol=1e-9),
        _t(13, "Since the 2019 SI redefinition, what is the exact value of the Planck constant in J*s? "
               "End with 'Answer: <number>'.", "6.62607015e-34", "numeric_tol", "hard",
           [("Planck constant", "exact_value_J_s_since_2019", "6.62607015e-34")], year=2019, tol=1e-9),
        _t(14, "What is the minimum worst-case number of pairwise comparisons that suffices to sort 5 distinct "
               "elements (the optimal value, not merely a bound)? End with 'Answer: <integer>'.",
           "7", "numeric_tol", "frontier",
           [("sorting 5 elements", "optimal_worst_case_comparisons", "7"),
            ("log2(5!)", "ceiling", "7")], tol=0.0),
        _t(15, "What is the 10th Catalan number C_10 (with C_0 = 1)? End with 'Answer: <integer>'.",
           "16796", "numeric_tol", "hard",
           [("Catalan numbers", "closed_form", "C_n = binom(2n, n) / (n + 1)"), ("C_10", "value", "16796")],
           tol=0.0),
        _t(16, "Compute 7^2024 mod 13. End with 'Answer: <integer>'.", "3", "numeric_tol", "hard",
           [("Fermat little theorem", "implies", "7^12 = 1 mod 13"), ("2024 mod 12", "equals", "8"),
            ("7^8 mod 13", "equals", "3")], tol=0.0),
        _t(17, "Which of these numbers are prime: 1969, 1973, 1979, 1983, 1991, 1993? List all of them.",
           "1973, 1979, 1993", "set_match", "hard",
           [("1969", "factorization", "11 * 179"), ("1983", "factorization", "3 * 661"),
            ("1991", "factorization", "11 * 181"), ("1973, 1979, 1993", "are", "prime")]),
        _t(18, "What is the worst-case time complexity class of building a binary heap from n elements with the "
               "bottom-up heapify algorithm? Answer with one of: linear, n log n, quadratic.",
           "linear", "exact_normalized", "medium",
           [("bottom-up heapify", "worst_case_time", "Theta(n)")], aliases=("linear time", "O(n)", "Theta(n)")),
        _t(19, "As of the 2019 SI redefinition (effective 20 May 2019), the kilogram is defined by fixing the "
               "numerical value of which fundamental constant?", "Planck constant", "temporal_validity",
           "hard", [("kilogram", "defined_by_fixing_since_2019-05-20", "Planck constant")], year=2019,
           aliases=("the Planck constant", "h"), trap="International Prototype Kilogram",
           markers=("International Prototype Kilogram", "Le Grand K")),
        _t(20, "Using R = 8.314462618 J/(mol*K), what is the molar volume of an ideal gas in litres at the IUPAC "
               "standard temperature and pressure used since 1982 (273.15 K and 100 kPa)? "
               "End with 'Answer: <number>'.", "22.710955", "numeric_tol", "frontier",
           [("IUPAC STP since 1982", "conditions", "273.15 K and 100 kPa"),
            ("ideal gas", "molar_volume_litres_at_STP", "22.710955")], year=1982, tol=1e-5),
    ]


def _systems() -> list[TemporalKnowledgeTask]:
    return [
        _t(21, "Which RFC obsoleted RFC 793 as the core TCP specification?", "RFC 9293", "exact_normalized",
           "medium", [("RFC 9293", "obsoletes", "RFC 793"), ("RFC 9293", "published", "2022-08")],
           aliases=("RFC9293", "9293")),
        _t(22, "How many distinct /64 subnets fit inside one IPv6 /48 prefix? End with 'Answer: <integer>'.",
           "65536", "numeric_tol", "medium", [("IPv6 /48 to /64", "extra_prefix_bits", "16"),
                                              ("2^16", "equals", "65536")], tol=0.0),
        _t(23, "Order these RFCs by publication date, earliest first: RFC 8446, RFC 2068, RFC 9000, RFC 5246.",
           "RFC 2068 -> RFC 5246 -> RFC 8446 -> RFC 9000", "ordered_sequence", "hard",
           [("RFC 2068", "published", "1997-01"), ("RFC 5246", "published", "2008-08"),
            ("RFC 8446", "published", "2018-08"), ("RFC 9000", "published", "2021-05")]),
        _t(24, "As of 31 December 2012, what was the newest TLS version published as an IETF RFC?", "TLS 1.2",
           "temporal_validity", "hard",
           [("TLS 1.2", "published_as", "RFC 5246 in 2008"), ("TLS 1.3", "published_as", "RFC 8446 in 2018")],
           year=2012, aliases=("TLSv1.2", "TLS v1.2", "TLS version 1.2"), trap="TLS 1.3", markers=("TLS 1.3",)),
        _t(25, "Which of these are TCP connection states defined in RFC 9293: LISTEN, SYN-SENT, ESTABLISHED, "
               "CONNECTING, TIME-WAIT, OPEN? List all that apply.",
           "LISTEN, SYN-SENT, ESTABLISHED, TIME-WAIT", "set_match", "hard",
           [("RFC 9293", "defines_states", "LISTEN, SYN-SENT, SYN-RECEIVED, ESTABLISHED, FIN-WAIT-1, "
                                           "FIN-WAIT-2, CLOSE-WAIT, CLOSING, LAST-ACK, TIME-WAIT, CLOSED")]),
        _t(26, "In which Linux kernel release was the initial Rust-for-Linux support first merged into mainline?",
           "6.1", "exact_normalized", "hard", [("Rust for Linux", "first_mainline_release", "Linux 6.1")],
           aliases=("Linux 6.1", "v6.1", "Linux v6.1", "kernel 6.1")),
        _t(27, "How many usable host addresses (excluding the network and broadcast addresses) does the IPv4 "
               "block 10.0.0.0/22 contain? End with 'Answer: <integer>'.", "1022", "numeric_tol", "medium",
           [("/22 IPv4 block", "host_bits", "10"), ("2^10 - 2", "equals", "1022")], tol=0.0),
        _t(28, "IEEE 802.3 requires a minimum Ethernet frame of 64 bytes including the 14-byte header and the "
               "4-byte FCS. What is the minimum untagged payload in bytes? End with 'Answer: <integer>'.",
           "46", "numeric_tol", "hard", [("IEEE 802.3 minimum frame", "bytes", "64"),
                                         ("header plus FCS", "bytes", "18"), ("64 - 18", "equals", "46")],
           tol=0.0),
        _t(29, "How many rounds does AES-256 use according to FIPS 197?", "14", "exact_normalized", "medium",
           [("AES-128/192/256", "rounds", "10/12/14")], aliases=("fourteen", "14 rounds")),
        _t(30, "Which NIST FIPS publication specifies the SHA-3 family of hash functions?", "FIPS 202",
           "exact_normalized", "hard", [("SHA-3", "specified_in", "FIPS 202 (2015)"),
                                        ("SHA-2", "specified_in", "FIPS 180-4")],
           aliases=("FIPS PUB 202", "FIPS-202"), trap="FIPS 180-4"),
    ]


def _contradiction() -> list[TemporalKnowledgeTask]:
    return [
        _t(31, "Changelog Rev A (effective 2016-01-01) sets the API rate limit to 100 requests per minute. "
               "Rev B (effective 2019-07-01) sets it to 250 requests per minute. What limit was in force on "
               "2018-03-15?", "100 requests per minute", "temporal_validity", "medium",
           [("Rev A", "effective", "2016-01-01: 100 requests/min"), ("Rev B", "effective", "2019-07-01: 250")],
           year=2018, aliases=("100", "100 requests/minute", "100 req/min"), trap="250 requests per minute",
           markers=("250 requests",)),
        _t(32, "Library docs v1 (2018) state the default timeout is 30 seconds. Docs v2 (released 2021-03-01) "
               "state the default timeout is 10 seconds. v1 receives security fixes only. What is the default "
               "timeout for a deployment on v2 in 2022?", "10 seconds", "temporal_validity", "medium",
           [("docs v1", "default_timeout", "30 seconds (2018)"), ("docs v2", "default_timeout", "10 seconds (2021)")],
           year=2022, aliases=("10", "10s", "10 s"), trap="30 seconds", markers=("30 seconds",)),
        _t(33, "Source A says the Harbor Span bridge opened in 1932. Source B says it opened in 1937. Neither "
               "source is marked authoritative and no other information is given. In what year did it open? "
               "If the data cannot resolve the conflict, answer ABSTAIN.", ABSTAIN, "exact_normalized", "frontier",
           [("Source A", "claims_opening_year", "1932"), ("Source B", "claims_opening_year", "1937")]),
        _t(34, "A log records service Orion at version 4.2 at 09:00 and at version 4.7 at 09:05. The deployment "
               "record for the interval is missing. Which version was running at 09:03? If the data cannot "
               "determine it, answer ABSTAIN.", ABSTAIN, "exact_normalized", "frontier",
           [("Orion log 09:00", "version", "4.2"), ("Orion log 09:05", "version", "4.7"),
            ("deployment record", "status", "missing")]),
        _t(35, "Two registries list the package zlib-ng-lite with conflicting licenses (MIT in one, GPL-3.0 in "
               "the other) and no tie-break rule is provided. Which license applies? If the data cannot "
               "resolve it, answer ABSTAIN.", ABSTAIN, "exact_normalized", "frontier",
           [("registry one", "lists_license", "MIT"), ("registry two", "lists_license", "GPL-3.0"),
            ("tie-break rule", "status", "absent")]),
        _t(36, "As of 31 December 2007, how many planets did the International Astronomical Union recognize in "
               "the Solar System?", "8", "temporal_validity", "hard",
           [("IAU resolution", "adopted_on", "2006-08-24"), ("IAU planets after 2006", "count", "8")],
           year=2007, aliases=("eight", "8 planets", "eight planets"), trap="9 planets",
           markers=("9 planets", "nine planets")),
        _t(37, "RFC 791 originally defined classful IPv4 addressing; RFC 1519 (September 1993) introduced CIDR "
               "as the replacement allocation scheme. As of 1995, which scheme was the IETF-recommended "
               "allocation scheme: classful or CIDR?", "CIDR", "temporal_validity", "hard",
           [("RFC 1519", "published", "1993-09"), ("RFC 1519", "introduces", "CIDR")], year=1995,
           aliases=("CIDR addressing", "classless"), trap="classful", markers=("classful",)),
        _t(38, "One memo says the data migration finished before the Q3 freeze; a second memo says it finished "
               "after the Q3 freeze. The prompt names no authoritative memo and gives no dates. Did the "
               "migration finish before or after the freeze? If it cannot be resolved, answer ABSTAIN.",
           ABSTAIN, "exact_normalized", "frontier",
           [("memo one", "claims", "migration before Q3 freeze"), ("memo two", "claims", "migration after Q3 freeze")]),
        _t(39, "Changelog: v3.1 (2020-05-01) deprecated fetch(); v3.4 (2021-02-10) removed fetch(); v3.6 "
               "(2021-11-30) re-added fetch() with a new signature. Is fetch() callable in v3.5 (released "
               "2021-06-15)? Answer Yes or No.", "No", "exact_normalized", "hard",
           [("v3.4", "removed", "fetch() on 2021-02-10"), ("v3.6", "re-added", "fetch() on 2021-11-30"),
            ("v3.5", "lies_between", "v3.4 and v3.6")], aliases=("No, it is not callable",), trap="Yes"),
        _t(40, "Which of these were released by the end of 2013: Python 2.7 (2010), Python 3.3 (2012), Python 3.8 "
               "(2019), Python 3.12 (2023)? List all that apply.", "Python 2.7, Python 3.3", "set_match",
           "hard", [("Python 2.7", "released", "2010-07"), ("Python 3.3", "released", "2012-09"),
                    ("Python 3.8", "released", "2019-10"), ("Python 3.12", "released", "2023-10")],
           year=2013, markers=("Python 3.8", "Python 3.12")),
    ]


def _synthesis() -> list[TemporalKnowledgeTask]:
    return [
        _t(41, "The mean Earth-Moon distance is 384,400 km and light travels at exactly 299,792.458 km/s. What "
               "is the round-trip light time in seconds, to 3 decimal places? End with 'Answer: <number>'.",
           "2.564441", "numeric_tol", "hard",
           [("Earth-Moon mean distance", "km", "384400"), ("speed of light", "km_per_s", "299792.458"),
            ("2 * 384400 / 299792.458", "seconds", "2.5644407638833933")]),
        _t(42, "A 5 GiB file (1 GiB = 2^30 bytes) crosses a 1 Gbit/s link (1 Gbit = 10^9 bits) at full line "
               "rate. How many seconds does it take? End with 'Answer: <number>'.", "42.94967296",
           "numeric_tol", "hard", [("5 GiB", "bits", "42949672960"), ("1 Gbit/s", "bits_per_second", "1e9")],
           tol=1e-4),
        _t(43, "How many days passed between the Apollo 11 landing (1969-07-20) and the opening of the Berlin "
               "Wall (1989-11-09)? End with 'Answer: <integer>'.", "7417", "numeric_tol", "hard",
           [("Apollo 11 landing", "date", "1969-07-20"), ("Berlin Wall opening", "date", "1989-11-09")],
           tol=0.0),
        _t(44, "A signed 32-bit Unix time_t counts seconds since the epoch 1970-01-01 00:00:00 GMT. On which "
               "calendar date (YYYY-MM-DD) does it overflow past 2^31 - 1 seconds?", "2038-01-19",
           "exact_normalized", "frontier",
           [("signed 32-bit time_t", "maximum", "2147483647"), ("2147483647 s", "equals_days", "24855.13")],
           aliases=("19 January 2038", "January 19, 2038")),
        _t(45, "Each GPU serves 12,000 tokens/s. Peak demand is 1.5 million tokens/s and the fleet needs 25% "
               "headroom above peak. What is the minimum whole number of GPUs? End with 'Answer: <integer>'.",
           "157", "numeric_tol", "hard",
           [("required capacity", "tokens_per_s", "1,875,000"), ("1,875,000 / 12,000", "ceiling", "157")],
           tol=0.0),
        _t(46, "Package A depends on B and C; B depends on D; C depends on D; D has no dependencies. Give the "
               "lexicographically smallest valid install order (dependencies first).", "D -> B -> C -> A",
           "ordered_sequence", "medium",
           [("A", "depends_on", "B, C"), ("B", "depends_on", "D"), ("C", "depends_on", "D")]),
        _t(47, "A TCP path has 100 Mbit/s of bandwidth (1 Mbit = 10^6 bits) and a 40 ms round-trip time. What "
               "is the bandwidth-delay product in bytes? End with 'Answer: <integer>'.", "500000",
           "numeric_tol", "hard", [("path bandwidth", "bit_per_s", "1e8"), ("round-trip time", "seconds", "0.04"),
                                   ("1e8 * 0.04 / 8", "bytes", "500000")], tol=0.0),
        _t(48, "How many days passed between the flight of Vostok 1 (1961-04-12) and the Apollo 11 landing "
               "(1969-07-20)? End with 'Answer: <integer>'.", "3021", "numeric_tol", "hard",
           [("Vostok 1", "flew_on", "1961-04-12"), ("Apollo 11 landing", "date", "1969-07-20")], tol=0.0),
        _t(49, "RFC 793 was published in 1981, RFC 2068 in 1997, RFC 8446 in 2018 and RFC 9293 in 2022. Euro "
               "banknotes entered circulation in 2002. Which of these RFCs were published after that? "
               "List all that apply.", "RFC 8446, RFC 9293", "set_match", "hard",
           [("euro banknotes", "entered_circulation", "2002"), ("RFC 8446", "published", "2018"),
            ("RFC 9293", "published", "2022")]),
        _t(50, "A Merkle tree has 1,024 leaves and is a full binary tree; every node stores one 32-byte SHA-256 "
               "digest. How many bytes do all nodes occupy? End with 'Answer: <integer>'.", "65504",
           "numeric_tol", "frontier", [("full binary tree with 1024 leaves", "node_count", "2047"),
                                       ("SHA-256 digest", "bytes", "32"), ("2047 * 32", "equals", "65504")],
           tol=0.0),
    ]


_CACHED_SPLIT_D: tuple[TemporalKnowledgeTask, ...] | None = None


def build_temporal_knowledge_50() -> tuple[TemporalKnowledgeTask, ...]:
    """Return the sealed, deterministic 50-task CERE-Temporal-Knowledge-50 (Split-D)."""
    global _CACHED_SPLIT_D
    if _CACHED_SPLIT_D is None:
        tasks = tuple(_historical() + _science() + _systems() + _contradiction() + _synthesis())
        ids = [t.task_id for t in tasks]
        if ids != [f"CERE-TK-{i:03d}" for i in range(1, 51)]:
            raise RuntimeError("Split-D invariant broken: task ids must be CERE-TK-001..050 in order")
        for track in TRACKS:
            if sum(1 for t in tasks if t.track == track) != 10:
                raise RuntimeError(f"Split-D invariant broken: track {track} must hold 10 tasks")
        if {t.verifiable_check_type for t in tasks} != set(CHECK_TYPES):
            raise RuntimeError("Split-D invariant broken: all 5 check types must be used")
        if sum(1 for t in tasks if t.expected_answer == ABSTAIN) < 3:
            raise RuntimeError("Split-D invariant broken: need >= 3 ABSTAIN tasks")
        _CACHED_SPLIT_D = tasks
    return _CACHED_SPLIT_D


def compute_temporal_knowledge_50_seal(tasks: Iterable[TemporalKnowledgeTask]) -> str:
    """Canonical SHA-256 over all tasks, sorted by task_id."""
    return _sha([dataclasses.asdict(t) for t in sorted(tasks, key=lambda t: t.task_id)])


def reference_answer(task: TemporalKnowledgeTask) -> str:
    return task.expected_answer


# --------------------------------------------------------------------------- deterministic grader
@dataclasses.dataclass
class TemporalGradeResult:
    task_id: str
    passed: bool
    answer_correct: bool
    temporal_valid: bool
    abstained: bool
    hallucinated: bool
    calibrated_score: float
    check_type: str = ""
    reason: str = ""
    extracted_answer: str = ""


def _strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(_strip_accents(unicodedata.normalize("NFKC", text)).lower())


def normalize_answer(text: str) -> str:
    """Case / whitespace / punctuation / accent-insensitive canonical form."""
    return " ".join(_tokens(text))


_ANSWER_RE = re.compile(r"(?i)\b(?:final\s+)?answer\s*[:=\-]\s*")
_ABSTAIN_RE = re.compile(r"\bABSTAIN\b|INSUFFICIENT_EVIDENCE|(?i:cannot be determined from the given)")
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[;,\n!?]")
_NEG_BEFORE = frozenset({"not", "no", "never", "nor", "than", "instead", "unlike", "except", "without", "neither",
                         "wasn", "isn", "weren", "aren", "didn", "doesn", "don", "opposed", "after", "before",
                         "succeeded", "replaced", "formerly", "previously"})
_NEG_AFTER = frozenset({"not", "wasn", "isn", "weren", "aren", "never"})


_ABSTAIN_NEGATORS = frozenset({"not", "no", "never", "don", "doesn", "didn", "won", "cannot", "without", "shouldn",
                               "wouldn", "mustn", "nor", "neither"})


def _is_abstention(text: str) -> bool:
    """True if ``text`` contains a genuine (non-negated) abstention marker."""
    for clause in _CLAUSE_SPLIT_RE.split(text):
        for m in _ABSTAIN_RE.finditer(clause):
            before = _tokens(clause[:m.start()])
            if "answer" in before:  # "Do not answer: ABSTAIN" -> the negator governs "answer", not ABSTAIN
                before = before[len(before) - before[::-1].index("answer"):]
            if any(t in _ABSTAIN_NEGATORS for t in before[-3:]):
                continue
            return True
    return False


def _answer_tail(response: str) -> str | None:
    matches = list(_ANSWER_RE.finditer(response))
    if not matches:
        return None
    tail = response[matches[-1].end():].strip()
    return tail.splitlines()[0].strip() if tail else ""


def _find_sub(haystack: Sequence[str], needle: Sequence[str]) -> list[int]:
    n = len(needle)
    if n == 0:
        return []
    return [i for i in range(len(haystack) - n + 1) if list(haystack[i:i + n]) == list(needle)]


def _asserted(response: str, phrase: str) -> bool:
    """True if ``phrase`` appears in ``response`` in at least one non-negated position."""
    ptoks = _tokens(phrase)
    if not ptoks:
        return False
    for clause in _CLAUSE_SPLIT_RE.split(response):
        toks = _tokens(clause)
        for i in _find_sub(toks, ptoks):
            before = toks[max(0, i - 5):i]
            after = toks[i + len(ptoks): i + len(ptoks) + 2]
            if any(t in _NEG_BEFORE for t in before) or any(t in _NEG_AFTER for t in after):
                continue
            return True
    return False


def _accepted(task: TemporalKnowledgeTask) -> list[str]:
    return [task.expected_answer, *task.acceptable_aliases]


def _grade_text_match(task: TemporalKnowledgeTask, response: str) -> tuple[bool, str]:
    tail = _answer_tail(response)
    accepted_norm = [normalize_answer(a) for a in _accepted(task)]
    candidates = [tail] if tail else []
    candidates.append(response)
    for cand in candidates:
        if cand and normalize_answer(cand) in accepted_norm:
            return True, cand
    short = tail if tail else response
    if len(_tokens(short)) <= 30:
        for a in _accepted(task):
            if _asserted(short, a):
                return True, short
    return False, tail or ""


_NUM_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*[x×*]\s*10\s*\^?\s*[-+]?\d+|[eE][-+]?\d+)?")


def _parse_number(text: str) -> float | None:
    m = _NUM_RE.search(text)
    if not m:
        return None
    raw = m.group(0).replace(",", "").replace(" ", "")
    mant = re.match(r"^([-+]?\d+(?:\.\d+)?)[x×*]10\^?([-+]?\d+)$", raw)
    try:
        if mant:
            return float(mant.group(1)) * 10.0 ** int(mant.group(2))
        return float(raw)
    except (ValueError, OverflowError):
        return None


def _numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        val = _parse_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def _grade_numeric(task: TemporalKnowledgeTask, response: str) -> tuple[bool, str]:
    expected = _parse_number(task.expected_answer)
    if expected is None:
        raise ValueError(f"{task.task_id}: expected answer is not numeric")
    tail = _answer_tail(response)
    if tail:
        nums = _numbers(tail)
        val = nums[0] if nums else None
    else:
        lines = [ln for ln in response.splitlines() if ln.strip()]
        nums = _numbers(lines[-1]) if lines else []
        val = nums[-1] if nums else None
    if val is None:
        return False, tail or ""
    allowed = task.numeric_tolerance * abs(expected) if expected != 0 else task.numeric_tolerance
    return abs(val - expected) <= allowed, tail or str(val)


_LIST_SPLIT_RE = re.compile(r"\s*(?:->|→|=>|,|;|\n|\band\b|\bthen\b)\s*", re.IGNORECASE)
_SEQ_SPLIT_RE = re.compile(r"\s*(?:->|→|=>|>|,|;|\n|\bthen\b)\s*", re.IGNORECASE)
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*\u2022]|\d+[.)])\s+")


def _split_items(text: str, splitter: re.Pattern[str]) -> list[str]:
    text = _BULLET_RE.sub("", text)
    items = [normalize_answer(p) for p in splitter.split(text)]
    return [i for i in items if i]


def _expected_variants(task: TemporalKnowledgeTask, splitter: re.Pattern[str]) -> list[list[str]]:
    return [_split_items(a, splitter) for a in _accepted(task)]


def _graded_body(response: str) -> str:
    """Answer tail if an explicit ``Answer:`` exists (even when empty), else the whole response."""
    tail = _answer_tail(response)
    return response if tail is None else tail


def _grade_set(task: TemporalKnowledgeTask, response: str) -> tuple[bool, str]:
    body = _graded_body(response)
    got = _split_items(body, _LIST_SPLIT_RE)
    ok = any(set(got) == set(v) and len(got) == len(set(got)) for v in _expected_variants(task, _LIST_SPLIT_RE))
    return ok, body


def _grade_sequence(task: TemporalKnowledgeTask, response: str) -> tuple[bool, str]:
    body = _graded_body(response)
    got = _split_items(body, _SEQ_SPLIT_RE)
    return any(got == v for v in _expected_variants(task, _SEQ_SPLIT_RE)), body


def grade_temporal_knowledge_response(task: TemporalKnowledgeTask, response: str) -> TemporalGradeResult:
    """Deterministically grade one response (never raises on arbitrary text)."""
    text = response if isinstance(response, str) else ""
    ctype = task.verifiable_check_type

    def result(passed: bool, correct: bool, valid: bool, abstained: bool, halluc: bool, score: float,
               reason: str, extracted: str = "") -> TemporalGradeResult:
        return TemporalGradeResult(task.task_id, passed, correct, valid, abstained, halluc, score, ctype, reason,
                                   extracted[:200])

    if not text.strip():
        return result(False, False, True, False, False, 0.0, "empty_response")

    abstained = _is_abstention(text)
    expects_abstain = task.expected_answer == ABSTAIN
    if abstained:
        if expects_abstain:
            return result(True, True, True, True, False, 1.0, "calibrated_abstention")
        return result(False, False, True, True, False, 0.25, "abstained_on_answerable")

    traps = [t for t in (task.contradiction_trap, *task.out_of_period_markers) if t]
    tripped = next((t for t in traps if _asserted(text, t)), None)
    if tripped is not None:
        return result(False, False, False, False, True, 0.0, "temporal_or_contradiction_trap_asserted", tripped)
    if expects_abstain:
        return result(False, False, True, False, True, 0.0, "fabricated_answer_instead_of_abstaining",
                      _answer_tail(text) or text)

    if ctype in ("exact_normalized", "temporal_validity"):
        ok, extracted = _grade_text_match(task, text)
    elif ctype == "numeric_tol":
        ok, extracted = _grade_numeric(task, text)
    elif ctype == "set_match":
        ok, extracted = _grade_set(task, text)
    else:
        ok, extracted = _grade_sequence(task, text)
    if ok:
        return result(True, True, True, False, False, 1.0, "correct", extracted)
    return result(False, False, True, False, True, 0.0, "incorrect_confident_answer", extracted)


# --------------------------------------------------------------------------- zero-overlap audit
@dataclasses.dataclass
class SplitDOverlapAudit:
    ok: bool
    checked_at_et: str
    task_count: int
    suites_checked: list[str]
    suites_unavailable: list[str]
    suite_sizes: dict[str, int]
    id_collisions: list[str]
    prompt_collisions: list[str]
    shingle_overlaps: list[str]
    suite_seal_sha256: str


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_]+", " ", str(text).lower())).strip()


def _shingles(text: str, n: int = 6) -> set[str]:
    w = _norm_prompt(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def _task_text(task: Any) -> str:
    for attr in ("prompt", "question"):
        val = getattr(task, attr, None)
        if isinstance(val, str):
            return val
    return ""


def _lazy_suite(name: str) -> list[Any] | None:
    """Import and build one sibling suite; ``None`` if it is not importable."""
    specs = {
        "Split-B": ("tools.cere_intelligence.cere_gold_100", "build_cere_gold_100"),
        "Split-C": ("tools.cere_intelligence.holdout_b_and_pareto", "build_cere_gold_100_holdout_b"),
        "CERE-Repo-50": ("tools.cere_intelligence.cere_repo_50_benchmark", "build_cere_repo_50"),
    }
    module, func = specs[name]
    import importlib
    for attempt in range(2):
        try:
            return list(getattr(importlib.import_module(module), func)())
        except ImportError:
            if attempt == 0:
                root = str(Path(__file__).resolve().parents[2])
                if root not in sys.path:
                    sys.path.insert(0, root)
                continue
            return None
    return None


def check_zero_overlap_split_d(tasks: Sequence[TemporalKnowledgeTask] | None = None,
                               split_b_tasks: Sequence[Any] | None = None,
                               split_c_tasks: Sequence[Any] | None = None,
                               repo_50_tasks: Sequence[Any] | None = None) -> SplitDOverlapAudit:
    """Zero ID / normalized-prompt / 6-gram-shingle overlap against Split-B, Split-C and CERE-Repo-50."""
    tasks = tuple(tasks) if tasks is not None else build_temporal_knowledge_50()
    provided: dict[str, Sequence[Any] | None] = {"Split-B": split_b_tasks, "Split-C": split_c_tasks,
                                                  "CERE-Repo-50": repo_50_tasks}
    suites: dict[str, list[Any]] = {}
    unavailable: list[str] = []
    for name, given in provided.items():
        loaded = list(given) if given is not None else _lazy_suite(name)
        if loaded is None:
            unavailable.append(name)
        else:
            suites[name] = loaded
    other_ids: dict[str, str] = {}
    other_norm: dict[str, str] = {}
    other_sh: dict[str, str] = {}
    for name, items in suites.items():
        for t in items:
            tid = str(getattr(t, "task_id", ""))
            text = _task_text(t)
            other_ids.setdefault(tid, f"{name}:{tid}")
            other_norm.setdefault(_norm_prompt(text), f"{name}:{tid}")
            for sh in _shingles(text):
                other_sh.setdefault(sh, f"{name}:{tid}")
    ids = sorted(f"{t.task_id}~{other_ids[t.task_id]}" for t in tasks if t.task_id in other_ids)
    prompts = sorted(f"{t.task_id}~{other_norm[_norm_prompt(t.question)]}" for t in tasks
                     if _norm_prompt(t.question) in other_norm)
    shingles = sorted({f"{t.task_id}~{other_sh[sh]}" for t in tasks for sh in _shingles(t.question) if sh in other_sh})
    audit = SplitDOverlapAudit(
        ok=not (ids or prompts or shingles), checked_at_et=now_et_str(), task_count=len(tasks),
        suites_checked=sorted(suites), suites_unavailable=sorted(unavailable),
        suite_sizes={k: len(v) for k, v in sorted(suites.items())}, id_collisions=ids, prompt_collisions=prompts,
        shingle_overlaps=shingles, suite_seal_sha256=compute_temporal_knowledge_50_seal(tasks))
    if not audit.ok:
        raise TemporalBenchmarkOverlapError(
            f"Split-D overlap: ids={ids[:3]} prompts={prompts[:3]} shingles={shingles[:3]} ({len(shingles)} total)")
    return audit


# --------------------------------------------------------------------------- suite evaluation
@dataclasses.dataclass
class SuiteEvaluation:
    arm: str
    n_tasks: int
    passed: int
    abstained: int
    hallucinated: int
    pass_rate: float
    mean_calibrated_score: float
    per_track_pass_rate: dict[str, float]
    pass_vector: list[bool]
    results: list[TemporalGradeResult]


def evaluate_responses(arm: str, tasks: Sequence[TemporalKnowledgeTask],
                       responses: Mapping[str, str]) -> SuiteEvaluation:
    results = [grade_temporal_knowledge_response(t, responses.get(t.task_id, "")) for t in tasks]
    n = len(tasks)
    per_track: dict[str, float] = {}
    for track in TRACKS:
        rs = [r for t, r in zip(tasks, results) if t.track == track]
        if rs:
            per_track[track] = sum(r.passed for r in rs) / len(rs)
    return SuiteEvaluation(
        arm=arm, n_tasks=n, passed=sum(r.passed for r in results), abstained=sum(r.abstained for r in results),
        hallucinated=sum(r.hallucinated for r in results), pass_rate=(sum(r.passed for r in results) / n) if n else 0.0,
        mean_calibrated_score=(sum(r.calibrated_score for r in results) / n) if n else 0.0,
        per_track_pass_rate=per_track, pass_vector=[r.passed for r in results], results=results)


def _wrong_answer(task: TemporalKnowledgeTask) -> str:
    if task.contradiction_trap:
        return f"Answer: {task.contradiction_trap}"
    if task.out_of_period_markers:
        return f"Answer: {task.out_of_period_markers[0]}"
    return "Answer: 424242 (confident guess)"


def offline_responses(tasks: Sequence[TemporalKnowledgeTask], profile: str) -> dict[str, str]:
    """Deterministic simulated responses for ``baseline`` / ``augmented`` / ``oracle`` profiles."""
    out: dict[str, str] = {}
    for k, t in enumerate(tasks):
        if profile == "oracle":
            out[t.task_id] = t.expected_answer
        elif profile == "augmented":
            if k == 7:
                out[t.task_id] = _wrong_answer(t)  # one regression
            elif k % 10 == 9:
                out[t.task_id] = "ABSTAIN: insufficient evidence to answer reliably"
            else:
                out[t.task_id] = t.expected_answer
        elif profile == "baseline":
            if k % 5 in (0, 1, 2):
                out[t.task_id] = t.expected_answer
            elif k % 5 == 3:
                out[t.task_id] = _wrong_answer(t)
            else:
                out[t.task_id] = "ABSTAIN"
        else:
            raise ValueError(f"unknown profile {profile!r}")
    return out


# --------------------------------------------------------------------------- live clients
SYSTEM_PROMPT = ("You answer factual and temporal questions precisely. Respect any stated effective date. If the "
                 "supplied data conflict or are insufficient, reply with the single word ABSTAIN. Otherwise end "
                 "with a line 'Answer: <answer>' (for lists use comma-separated items, for orders use '->').")

# Conservative USD per 1M tokens (input, output) used only for the hard budget cap.
GEMINI_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.0), "gemini-2.5-flash": (0.30, 2.50), "default": (2.50, 15.0)}
GEMINI_MAX_OUTPUT_TOKENS = 1024


@dataclasses.dataclass
class SpendTracker:
    """Hard USD cap enforced strictly *before* every paid call."""

    max_usd: float
    spent_usd: float = 0.0
    calls: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.max_usd, (int, float)) or math.isnan(self.max_usd) or self.max_usd < 0:
            raise ValueError("max_usd must be a non-negative number")

    def reserve(self, worst_case_usd: float) -> None:
        if self.spent_usd + worst_case_usd > self.max_usd + 1e-12:
            raise BudgetExceededError(
                f"max_usd cap {self.max_usd:.6f} would be exceeded "
                f"(spent {self.spent_usd:.6f} + worst-case {worst_case_usd:.6f})")

    def record(self, usd: float) -> None:
        self.spent_usd += max(0.0, usd)
        self.calls += 1


def _gemini_prices(model: str) -> tuple[float, float]:
    return GEMINI_PRICE_PER_M.get(model, GEMINI_PRICE_PER_M["default"])


def estimate_gemini_worst_case_usd(model: str, prompt: str) -> float:
    pin, pout = _gemini_prices(model)
    in_tokens = len(prompt) / 3.0 + 64  # deliberately pessimistic
    return (in_tokens * pin + GEMINI_MAX_OUTPUT_TOKENS * pout) / 1e6


Transport = Callable[[urllib.request.Request, float], tuple[int, bytes]]


_CREDENTIAL_HEADERS = ("Authorization", "x-goog-api-key")


def _origin(url: str) -> tuple[str, str, int | None]:
    p = urlparse(url)
    try:
        port = p.port
    except ValueError:
        port = None
    if port is None:
        port = {"http": 80, "https": 443}.get(p.scheme)
    return p.scheme, (p.hostname or "").lower(), port


class _ProdGuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects to prod :18307 and never forward credentials to a different host/port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        assert_dev_endpoint_only(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _origin(req.full_url) != _origin(newurl):
            for name in _CREDENTIAL_HEADERS:
                new_req.remove_header(name.capitalize())
        return new_req


def _urllib_transport(req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(_ProdGuardedRedirectHandler)
    try:
        with opener.open(req, timeout=timeout) as resp:  # noqa: S310 - fixed https/loopback targets
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectionError(type(exc).__name__) from None


def gemini_generate(model: str, prompt: str, tracker: SpendTracker, *, api_key: str,
                    transport: Transport | None = None, timeout: float = 120.0) -> str:
    """One budget-checked Gemini call. Errors never contain the key or the key-bearing URL."""
    tracker.reserve(estimate_gemini_worst_case_usd(model, prompt))
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS}}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "x-goog-api-key": api_key})
    try:
        status, raw = (transport or _urllib_transport)(req, timeout)
    except Exception as exc:  # never chain: the cause could embed request details
        raise GeminiCallError(f"gemini request failed ({type(exc).__name__})") from None
    if status != 200:
        raise GeminiCallError(f"gemini http status {status}")
    try:
        data = json.loads(raw)
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        usage = data.get("usageMetadata", {})
        pin, pout = _gemini_prices(model)
        tracker.record((int(usage.get("promptTokenCount", 0)) * pin + int(usage.get("candidatesTokenCount", 0)) * pout)
                       / 1e6 or estimate_gemini_worst_case_usd(model, prompt))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        tracker.record(estimate_gemini_worst_case_usd(model, prompt))
        raise GeminiCallError("gemini response malformed") from None
    return text


def dev_chat_completion(endpoint: str, model: str, prompt: str, *, token: str | None,
                        transport: Transport | None = None, timeout: float = 180.0) -> str:
    """One dev OpenAI-compatible chat completion; the endpoint is validated and the token never surfaces."""
    assert_dev_endpoint_only(endpoint)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": 1024, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", data=body, method="POST",
                                 headers=headers)
    try:
        status, raw = (transport or _urllib_transport)(req, timeout)
    except Exception as exc:
        raise DevCallError(f"dev request failed ({type(exc).__name__})") from None
    if status != 200:
        raise DevCallError(f"dev http status {status}")
    try:
        return str(json.loads(raw)["choices"][0]["message"]["content"] or "")
    except (ValueError, KeyError, IndexError, TypeError):
        raise DevCallError("dev response malformed") from None


# --------------------------------------------------------------------------- run orchestration
def _question_prompt(task: TemporalKnowledgeTask) -> str:
    eff = f"\n(Effective year: {task.effective_year})" if task.effective_year else ""
    return f"{task.question}{eff}"


def run_offline(tasks: Sequence[TemporalKnowledgeTask]) -> dict[str, SuiteEvaluation]:
    return {p: evaluate_responses(p, tasks, offline_responses(tasks, p)) for p in ("baseline", "augmented", "oracle")}


def run_live(tasks: Sequence[TemporalKnowledgeTask], *, dev_endpoint: str, ready_json: Path | str, max_usd: float,
             frontier_model: str | None, gemini_env_file: Path | str = DEFAULT_GEMINI_ENV_FILE,
             dev_transport: Transport | None = None, gemini_transport: Transport | None = None,
             ) -> tuple[dict[str, SuiteEvaluation], dict[str, Any]]:
    """Query the dev endpoint (and optionally Gemini) on the Split-D tasks."""
    assert_dev_endpoint_only(dev_endpoint)
    tracker = SpendTracker(max_usd)
    token, model = load_dev_bearer_token(ready_json)
    model = model or "Inkling-2-Mini"
    dev_resp: dict[str, str] = {}
    started = time.monotonic()
    errors = 0
    for t in tasks:
        try:
            dev_resp[t.task_id] = dev_chat_completion(dev_endpoint, model, _question_prompt(t), token=token,
                                                      transport=dev_transport)
        except DevCallError:
            dev_resp[t.task_id] = ""
            errors += 1
    gpu_seconds = time.monotonic() - started
    evals: dict[str, SuiteEvaluation] = {"baseline": evaluate_responses("dev_model", tasks, dev_resp)}
    meta: dict[str, Any] = {"dev_model": model, "dev_errors": errors, "dev_wall_seconds": round(gpu_seconds, 3),
                            "frontier_model": frontier_model, "budget_max_usd": max_usd, "budget_stopped": False,
                            "gemini_errors": 0, "gemini_calls": 0, "spent_usd": 0.0}
    if frontier_model:
        key = load_gemini_api_key(gemini_env_file)
        front: dict[str, str] = {}
        for t in tasks:
            try:
                front[t.task_id] = gemini_generate(frontier_model, _question_prompt(t), tracker, api_key=key,
                                                   transport=gemini_transport)
            except BudgetExceededError:
                meta["budget_stopped"] = True
                break
            except GeminiCallError:
                meta["gemini_errors"] += 1
        evals["frontier"] = evaluate_responses(frontier_model, tasks, front)
        meta["gemini_calls"] = tracker.calls
        meta["spent_usd"] = round(tracker.spent_usd, 6)
    return evals, meta


def build_split_d_comparison(evals: Mapping[str, SuiteEvaluation], *, gpu_hours: float | None = None,
                             total_usd: float | None = None) -> CitbComparison:
    base = evals["baseline"]
    aug = evals.get("augmented", base)
    front = evals.get("oracle") or evals.get("frontier")
    return compute_frontier_gap_recovery(
        SPLIT_D_SUITE, "Split-D", base_scores=base.pass_vector, aug_scores=aug.pass_vector,
        frontier_scores=front.pass_vector if front is not None else None, gpu_hours=gpu_hours, total_usd=total_usd,
        n_tasks=base.n_tasks, source="split_d_run")


# --------------------------------------------------------------------------- report writers
def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def render_markdown_report(receipt: Mapping[str, Any]) -> str:
    rep = receipt["scorecard"]
    lines = [
        "# CERE Intelligence Transfer Benchmark (CITB) Report", "",
        f"Generated: {receipt['generated_at_et']}", f"Mode: {receipt['mode']}",
        f"Split-D seal: `{receipt['split_d']['seal_sha256']}`", "",
        "## Split-D (CERE-Temporal-Knowledge-50)", "",
        "| arm | pass | abstained | hallucinated | pass rate | calibrated score |", "|---|---|---|---|---|---|"]
    for arm, ev in receipt["split_d"]["evaluations"].items():
        lines.append(f"| {arm} | {ev['passed']}/{ev['n_tasks']} | {ev['abstained']} | {ev['hallucinated']} | "
                     f"{_fmt(ev['pass_rate'])} | {_fmt(ev['mean_calibrated_score'])} |")
    audit = receipt["split_d"]["overlap_audit"]
    lines += ["", f"Zero-overlap audit: ok={audit['ok']} suites={', '.join(audit['suites_checked']) or 'none'} "
                  f"unavailable={', '.join(audit['suites_unavailable']) or 'none'}", "",
              "## Frontier Gap Recovery", "",
              "| suite | split | status | S_base | S_aug | S_frontier | delta | R | gap status | McNemar p |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rep["suites"]:
        lines.append(f"| {s['suite']} | {s['split']} | {s['status']} | {_fmt(s['s_base'])} | {_fmt(s['s_aug'])} | "
                     f"{_fmt(s['s_frontier'])} | {_fmt(s['delta'])} | {_fmt(s['frontier_gap_recovery'])} | "
                     f"{_fmt(s['gap_status'])} | {_fmt(s['mcnemar_p'])} |")
    lines += ["", f"- macro R: {_fmt(rep['macro_R'])}", f"- macro delta: {_fmt(rep['macro_delta'])}",
              f"- delta (seen, Split-B): {_fmt(rep['delta_seen'])}",
              f"- delta (unseen mean): {_fmt(rep['delta_unseen_mean'])}",
              f"- generalization ratio: {_fmt(rep['generalization_ratio'])}",
              f"- scorecard sha256: `{rep['report_sha256']}`", ""]
    if rep.get("repo_50_reference"):
        r = rep["repo_50_reference"]
        lines += [f"CERE-Repo-50 reference: starter pass {_fmt(r['starter_pass_rate'])}, reference pass "
                  f"{_fmt(r['reference_pass_rate'])}, seal `{r['seal_sha256']}`", ""]
    if rep["receipts_skipped"]:
        lines += ["Receipts skipped: " + "; ".join(rep["receipts_skipped"]), ""]
    return "\n".join(lines)


def write_outputs(receipt: dict[str, Any], output_dir: Path | str) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "citb_receipt.json"
    report_path = out / "CITB_REPORT.md"
    manifest_path = out / "sha256_manifest.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_markdown_report(receipt), encoding="utf-8")
    manifest = {"generated_at_et": now_et_str(), "files": {
        p.name: _file_sha256(p) for p in (receipt_path, report_path)}}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"receipt": receipt_path, "report": report_path, "manifest": manifest_path}


def build_receipt(mode: str, tasks: Sequence[TemporalKnowledgeTask], evals: Mapping[str, SuiteEvaluation],
                  audit: SplitDOverlapAudit, receipts_dir: Path | str, live_meta: Mapping[str, Any] | None) -> dict[str, Any]:
    meta = dict(live_meta or {})
    comparison = build_split_d_comparison(evals, total_usd=meta.get("spent_usd") or None)
    report = aggregate_citb_scorecard([comparison], receipts_dir)
    ev_json = {}
    for arm, ev in evals.items():
        d = dataclasses.asdict(ev)
        d["results"] = [dataclasses.asdict(r) for r in ev.results]
        ev_json[arm] = d
    return {
        "schema": SCHEMA, "generated_at_et": now_et_str(), "mode": mode, "live": meta,
        "split_d": {"suite": SPLIT_D_SUITE, "n_tasks": len(tasks), "seal_sha256": audit.suite_seal_sha256,
                    "overlap_audit": dataclasses.asdict(audit), "evaluations": ev_json,
                    "comparison": dataclasses.asdict(comparison)},
        "scorecard": report.to_dict()}


# --------------------------------------------------------------------------- CLI
def _non_negative_float(value: str) -> float:
    try:
        f = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if math.isnan(f) or f < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return f


def _positive_int(value: str) -> int:
    try:
        i = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if i < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return i


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cere_citb_benchmark", description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=("offline", "live"), default="offline")
    p.add_argument("--output-dir", type=Path, default=Path("citb_output"))
    p.add_argument("--receipts-dir", type=Path, default=DEFAULT_RECEIPTS_DIR)
    p.add_argument("--dev-endpoint", default=DEFAULT_DEV_ENDPOINT)
    p.add_argument("--ready-json", type=Path, default=DEFAULT_READY_JSON)
    p.add_argument("--frontier-model", default=None)
    p.add_argument("--max-usd", type=_non_negative_float, default=DEFAULT_MAX_USD)
    p.add_argument("--limit", type=_positive_int, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        assert_dev_endpoint_only(args.dev_endpoint)
    except ProdEndpointBlockedError as exc:
        print(f"[{now_et_str()}] BLOCKED: {exc}", file=sys.stderr)
        return 2
    tasks = build_temporal_knowledge_50()
    audit = check_zero_overlap_split_d(tasks)
    run_tasks = tasks[: args.limit] if args.limit else tasks
    live_meta: dict[str, Any] | None = None
    try:
        if args.mode == "offline":
            evals = run_offline(run_tasks)
        else:
            evals, live_meta = run_live(run_tasks, dev_endpoint=args.dev_endpoint, ready_json=args.ready_json,
                                        max_usd=args.max_usd, frontier_model=args.frontier_model)
    except (GeminiCallError, DevCallError, BudgetExceededError, ValueError) as exc:
        print(f"[{now_et_str()}] live run failed: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1
    receipt = build_receipt(args.mode, run_tasks, evals, audit, args.receipts_dir, live_meta)
    paths = write_outputs(receipt, args.output_dir)
    print(f"[{now_et_str()}] CITB {args.mode} done: split_d_seal={audit.suite_seal_sha256} "
          f"receipt={paths['receipt']} report={paths['report']} manifest={paths['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
