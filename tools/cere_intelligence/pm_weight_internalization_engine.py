"""PM Product Gap #1 - Weight Internalization Engine.

Measures how much of the multi-turn scaffold's pass rate the base weights already deliver
on Turn 1 (the *Internalization Ratio*), and when it falls below threshold, automatically
turns verified Turn-2+ recoveries into an r=32 Q/K/V/O+MLP LoRA distillation job that is
shadow-A/B'd on dev ``:18309`` via EditSwap hot-mount.

Safety invariants:
  * Production ``:18307`` is hard-blocked in every network-facing path.
  * All emitted timestamps are Eastern Time (``%Y-%m-%d %H:%M:%S %Z``); never UTC / ``Z``.
  * EditSwap is ALWAYS reset in ``finally`` after a shadow A/B, even if ``eval_fn`` raises.

Python stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

PROD_PORT = 18307
DEV_PORT = 18309
DEFAULT_DEV_BASE_URL = f"http://127.0.0.1:{DEV_PORT}"
ET = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"

REQUIRED_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

VERDICT_PROMOTE = "PROMOTE_TO_DEV_DEFAULT"
VERDICT_HOLD = "HOLD_INSUFFICIENT_UPLIFT"
VERDICT_REJECT = "REJECT_REGRESSION"

HttpPost = Callable[[str, dict[str, Any]], dict[str, Any]]
HttpGet = Callable[[str], dict[str, Any]]
EvalFn = Callable[[Mapping[str, Any], bool], Mapping[str, Any]]


# --------------------------------------------------------------------------- guards / time

class ProdEndpointBlockedError(RuntimeError):
    """Raised when any code path attempts to touch production :18307."""


_RAW_PROD_PORT_RE = re.compile(rf":0*{PROD_PORT}(?!\d)")


def _port_of(text: str) -> int | None:
    """Best-effort port extraction; handles scheme-less ``host:port`` and ``[::1]:port``."""
    for candidate in (text, f"//{text}"):
        try:
            port = urllib.parse.urlparse(candidate).port
        except ValueError:
            continue
        if port is not None:
            return port
    return None


def assert_dev_endpoint_only(endpoint_or_port: str | int) -> None:
    """Raise :class:`ProdEndpointBlockedError` for any endpoint resolving to port 18307."""
    if isinstance(endpoint_or_port, bool):
        raise TypeError("endpoint_or_port must be str or int, not bool")
    if isinstance(endpoint_or_port, int):
        if endpoint_or_port == PROD_PORT:
            raise ProdEndpointBlockedError(f"port {PROD_PORT} (prod) is blocked; use dev {DEV_PORT}")
        return
    if not isinstance(endpoint_or_port, str):
        raise TypeError("endpoint_or_port must be str or int")
    text = endpoint_or_port.strip()
    if _RAW_PROD_PORT_RE.search(text) or _port_of(text) == PROD_PORT:
        raise ProdEndpointBlockedError(
            f"endpoint {endpoint_or_port!r} targets prod :{PROD_PORT}; use dev :{DEV_PORT}"
        )


def now_et_str() -> str:
    """Current time in America/New_York, e.g. ``2025-01-31 09:15:00 EST``."""
    return datetime.now(ET).strftime(ET_FORMAT)


def _sha256_canonical(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- KPI

@dataclass(frozen=True)
class InternalizationMetrics:
    turn1_passes: int
    multiturn_passes: int
    total_tasks: int
    turn1_pass_rate: float
    multiturn_pass_rate: float
    internalization_ratio: float
    scaffold_gap: float
    threshold: float
    needs_distillation: bool
    computed_at_et: str


def compute_internalization_ratio(
    turn1_passes: int, multiturn_passes: int, total_tasks: int, threshold: float = 0.85,
) -> InternalizationMetrics:
    """Internalization ratio = Turn-1 passes / Multi-Turn passes (1.0 = fully internalized)."""
    for name, val in (("turn1_passes", turn1_passes), ("multiturn_passes", multiturn_passes),
                      ("total_tasks", total_tasks)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name} must be an int, got {type(val).__name__}")
        if val < 0:
            raise ValueError(f"{name} must be non-negative, got {val}")
    if turn1_passes > total_tasks or multiturn_passes > total_tasks:
        raise ValueError("pass counts must be <= total_tasks")
    if multiturn_passes == 0:
        if turn1_passes != 0:
            raise ValueError("multiturn_passes == 0 with turn1_passes > 0 is undefined")
        ratio = 1.0
    else:
        ratio = turn1_passes / multiturn_passes
    t1_rate = turn1_passes / total_tasks if total_tasks else 0.0
    mt_rate = multiturn_passes / total_tasks if total_tasks else 0.0
    return InternalizationMetrics(
        turn1_passes=turn1_passes,
        multiturn_passes=multiturn_passes,
        total_tasks=total_tasks,
        turn1_pass_rate=round(t1_rate, 6),
        multiturn_pass_rate=round(mt_rate, 6),
        internalization_ratio=round(ratio, 6),
        scaffold_gap=round(mt_rate - t1_rate, 6),
        threshold=threshold,
        needs_distillation=ratio < threshold,
        computed_at_et=now_et_str(),
    )


def compute_internalization_from_ablation_receipt(
    receipt: dict[str, Any],
    baseline_arm: str = "arm0_base_inkling",
    multiturn_arm: str = "arm6_arm5_plus_synthesized_tools",
    threshold: float = 0.85,
) -> InternalizationMetrics:
    """Derive the KPI from a five-arm ablation receipt (``receipt['arms'][arm_id]``)."""
    arms = receipt.get("arms")
    if not isinstance(arms, Mapping):
        raise ValueError("receipt has no 'arms' mapping")
    base = arms.get(baseline_arm)
    multi = arms.get(multiturn_arm)
    if not isinstance(base, Mapping):
        raise ValueError(f"baseline arm {baseline_arm!r} missing from receipt")
    if not isinstance(multi, Mapping):
        raise ValueError(f"multiturn arm {multiturn_arm!r} missing from receipt")
    audit = base.get("editswap_audit") or receipt.get("editswap_audit") or {}
    turn1 = audit.get("turn1_pass_count") if isinstance(audit, Mapping) else None
    if turn1 is None:
        turn1 = base.get("turn1_pass_count")
    if turn1 is None:
        turn1 = base.get("pass_count")
    if turn1 is None or multi.get("pass_count") is None:
        raise ValueError("receipt lacks Turn-1 or Multi-Turn pass_count")
    total = (multi.get("total_tasks") or multi.get("total") or base.get("total_tasks")
             or base.get("total") or max(int(turn1), int(multi["pass_count"])))
    return compute_internalization_ratio(int(turn1), int(multi["pass_count"]), int(total), threshold)


# --------------------------------------------------------------------------- LoRA config

@dataclass(frozen=True)
class LoRADistillationConfig:
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: tuple[str, ...] = REQUIRED_LORA_TARGET_MODULES
    learning_rate: float = 1e-4
    epochs: int = 3
    max_seq_len: int = 8192
    adapter_name: str = ""
    dataset_path: str = ""
    base_model: str = "Inkling-2-Mini"
    created_at_et: str = ""
    config_sha256: str = ""


def generate_lora_distillation_config(
    adapter_name: str,
    dataset_path: str,
    rank: int = 32,
    alpha: int | None = None,
    dropout: float = 0.05,
    target_modules: Sequence[str] = REQUIRED_LORA_TARGET_MODULES,
    learning_rate: float = 1e-4,
    epochs: int = 3,
    max_seq_len: int = 8192,
    base_model: str = "Inkling-2-Mini",
) -> LoRADistillationConfig:
    """Build a validated, deterministically hashed Q/K/V/O+MLP LoRA config (alpha defaults 2*rank)."""
    if not adapter_name or not dataset_path:
        raise ValueError("adapter_name and dataset_path are required")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 4:
        raise ValueError(f"rank must be an int >= 4, got {rank!r}")
    missing = [m for m in REQUIRED_LORA_TARGET_MODULES if m not in target_modules]
    if missing:
        raise ValueError(f"target_modules missing required Q/K/V/O+MLP modules: {missing}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if epochs < 1 or max_seq_len < 1 or learning_rate <= 0:
        raise ValueError("epochs, max_seq_len and learning_rate must be positive")
    modules = tuple(dict.fromkeys(target_modules))  # dedupe, keep order
    cfg = LoRADistillationConfig(
        rank=rank, alpha=alpha if alpha is not None else rank * 2, dropout=dropout,
        target_modules=modules, learning_rate=learning_rate, epochs=epochs,
        max_seq_len=max_seq_len, adapter_name=adapter_name, dataset_path=dataset_path,
        base_model=base_model, created_at_et=now_et_str(),
    )
    # Hash excludes the wall-clock stamp and the hash itself so it is reproducible.
    body = {k: v for k, v in asdict(cfg).items() if k not in ("config_sha256", "created_at_et")}
    return LoRADistillationConfig(**{**asdict(cfg), "target_modules": modules,
                                     "config_sha256": _sha256_canonical(body)})


# --------------------------------------------------------------------------- shadow A/B

@dataclass(frozen=True)
class ShadowABResult:
    adapter_name: str
    n_tasks: int
    control_turn1_pass_rate: float
    candidate_turn1_pass_rate: float
    n10_regressions: int
    n01_improvements: int
    control_mean_latency_ms: float
    candidate_mean_latency_ms: float
    internalization_uplift: float
    min_turn1_uplift: float
    verdict: str
    editswap_reset_clean: bool
    completed_at_et: str


class EditSwapShadowABController:
    """Hot-mounts adapters on dev :18309 only and shadow-A/B's them against a clean control."""

    def __init__(self, dev_base_url: str = DEFAULT_DEV_BASE_URL,
                 http_post: HttpPost | None = None, http_get: HttpGet | None = None) -> None:
        assert_dev_endpoint_only(dev_base_url)
        self.dev_base_url = dev_base_url.rstrip("/")
        self._post: HttpPost = http_post or self._urllib_post
        self._get: HttpGet = http_get or self._urllib_get

    def _url(self, path: str) -> str:
        assert_dev_endpoint_only(self.dev_base_url)
        url = f"{self.dev_base_url}{path}"
        assert_dev_endpoint_only(url)
        return url

    @staticmethod
    def _urllib_call(req: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:  # noqa: S310 - dev URL guarded
                raw = resp.read().decode("utf-8") or "{}"
        except urllib.error.URLError as exc:
            raise RuntimeError(f"dev EditSwap request failed: {exc}") from exc
        data = json.loads(raw)
        return data if isinstance(data, dict) else {"result": data}

    def _urllib_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert_dev_endpoint_only(url)
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json"})
        return self._urllib_call(req)

    def _urllib_get(self, url: str) -> dict[str, Any]:
        assert_dev_endpoint_only(url)
        return self._urllib_call(urllib.request.Request(url, method="GET"))

    def hot_mount_adapter(self, adapter_name: str, adapter_path: str, scale: float = 1.0) -> dict[str, Any]:
        if not adapter_name or scale <= 0:
            raise ValueError("adapter_name required and scale must be > 0")
        url = self._url(f"/v1/cere/edits/{urllib.parse.quote(adapter_name, safe='')}/on")
        return self._post(url, {"adapter_path": adapter_path, "scale": scale})

    def reset_editswap(self) -> dict[str, Any]:
        return self._post(self._url("/v1/cere/edits/reset"), {"action": "weight_internalization_reset"})

    def get_editswap_status(self) -> dict[str, Any]:
        return self._get(self._url("/v1/cere/edits"))

    def _run_arm(self, tasks: Sequence[Mapping[str, Any]], eval_fn: EvalFn,
                 adapter_active: bool) -> tuple[list[bool], list[float]]:
        passes: list[bool] = []
        lats: list[float] = []
        for task in tasks:
            out = eval_fn(task, adapter_active)
            passes.append(bool(out.get("passed")))
            lats.append(float(out.get("latency_ms", 0.0)))
        return passes, lats

    def run_shadow_ab(self, tasks: Sequence[Mapping[str, Any]], adapter_name: str, adapter_path: str,
                      eval_fn: EvalFn, min_turn1_uplift: float = 0.02) -> ShadowABResult:
        """Control (clean reset) vs candidate (hot-mounted); EditSwap is always reset in ``finally``."""
        if not tasks:
            raise ValueError("tasks must be non-empty")
        reset_clean = False
        try:
            self.reset_editswap()
            control_pass, control_lat = self._run_arm(tasks, eval_fn, adapter_active=False)
            self.hot_mount_adapter(adapter_name, adapter_path)
            cand_pass, cand_lat = self._run_arm(tasks, eval_fn, adapter_active=True)
        finally:
            rst = self.reset_editswap()
            stack = rst.get("stack") if isinstance(rst, Mapping) else None
            reset_clean = stack in (None, [])
        n = len(tasks)
        n10 = sum(1 for c, k in zip(control_pass, cand_pass) if c and not k)
        n01 = sum(1 for c, k in zip(control_pass, cand_pass) if k and not c)
        c_rate, k_rate = sum(control_pass) / n, sum(cand_pass) / n
        uplift = k_rate - c_rate
        if uplift < 0 or n10 > n01:
            verdict = VERDICT_REJECT
        elif uplift >= min_turn1_uplift:
            verdict = VERDICT_PROMOTE
        else:
            verdict = VERDICT_HOLD
        return ShadowABResult(
            adapter_name=adapter_name, n_tasks=n,
            control_turn1_pass_rate=round(c_rate, 6), candidate_turn1_pass_rate=round(k_rate, 6),
            n10_regressions=n10, n01_improvements=n01,
            control_mean_latency_ms=round(sum(control_lat) / n, 3),
            candidate_mean_latency_ms=round(sum(cand_lat) / n, 3),
            internalization_uplift=round(uplift, 6), min_turn1_uplift=min_turn1_uplift,
            verdict=verdict, editswap_reset_clean=reset_clean, completed_at_et=now_et_str(),
        )


# --------------------------------------------------------------------------- trigger

@dataclass(frozen=True)
class DistillationTriggerDecision:
    triggered: bool
    reason: str
    internalization_ratio: float
    threshold: float
    verified_trajectories: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    rejected_trajectory_count: int = 0
    ready_to_train: bool = False
    lora_config: LoRADistillationConfig | None = None
    decided_at_et: str = ""
    decision_sha256: str = ""


def _is_verified_recovery(traj: Mapping[str, Any]) -> bool:
    turn = traj.get("turn")
    return (isinstance(turn, int) and not isinstance(turn, bool) and turn >= 2
            and traj.get("verified") is True and traj.get("passed") is True)


def evaluate_distillation_trigger(
    metrics: InternalizationMetrics, recovery_trajectories: list[dict[str, Any]],
    adapter_name: str, dataset_path: str, rank: int = 32,
) -> DistillationTriggerDecision:
    """Trigger when ratio < threshold; keep ONLY verified, passing Turn-2+ recoveries."""
    triggered = metrics.internalization_ratio < metrics.threshold
    kept = tuple(dict(t) for t in recovery_trajectories if _is_verified_recovery(t))
    rejected = len(recovery_trajectories) - len(kept)
    cfg = generate_lora_distillation_config(adapter_name, dataset_path, rank=rank) if triggered else None
    if not triggered:
        reason = (f"ratio {metrics.internalization_ratio:.4f} >= threshold "
                  f"{metrics.threshold:.2f}: weights already internalize the scaffold")
    elif not kept:
        reason = "ratio below threshold but no verified Turn-2+ recoveries; cannot train"
    else:
        reason = (f"ratio {metrics.internalization_ratio:.4f} < threshold {metrics.threshold:.2f}: "
                  f"distilling {len(kept)} verified recoveries ({rejected} rejected)")
    body = {
        "triggered": triggered, "reason": reason, "ratio": metrics.internalization_ratio,
        "threshold": metrics.threshold, "trajectories": list(kept),
        "config_sha256": cfg.config_sha256 if cfg else None,
    }
    decided = now_et_str()
    return DistillationTriggerDecision(
        triggered=triggered, reason=reason, internalization_ratio=metrics.internalization_ratio,
        threshold=metrics.threshold, verified_trajectories=kept, rejected_trajectory_count=rejected,
        ready_to_train=triggered and bool(kept), lora_config=cfg, decided_at_et=decided,
        decision_sha256=_sha256_canonical({**body, "decided_at_et": decided}),
    )
