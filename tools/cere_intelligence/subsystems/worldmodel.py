"""cere/worldmodel -- Predictive & Causal World-Model Engine.

A small, dependency-light engine for typed state transitions

    S_{t+1} = f(S_t, A_t)

with invariant checking, seeded stochastic rollouts, and exact counterfactual
(``do``-operator) evaluation using common random numbers (CRN): the factual and
counterfactual rollouts draw from *identical* per-step RNG streams, so any
difference in outcome is attributable to the intervention alone.

Ships a built-in 15-task suite (5 software-dependency, 5 physical-conservation,
5 resource/economic) that executes genuinely against the simulator.

Constraints: stdlib + numpy only; every timestamp is US Eastern Time
(``America/New_York``); the spine integration is lazy and optional.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np

SUBSYSTEM_NAME = "cere/worldmodel"
_ET = ZoneInfo("America/New_York")


def now_et() -> str:
    """Current wall-clock time in US Eastern, e.g. '2025-01-31 09:15:00 EST'."""
    from datetime import datetime

    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


# --------------------------------------------------------------------------- #
# Lazy spine integration (with self-contained fallback)
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - spine is optional
    from tools.cere_intelligence.subsystems import spine as _spine  # type: ignore

    SPINE_AVAILABLE = True
except ImportError:
    _spine = None
    SPINE_AVAILABLE = False


@dataclass
class SpinePayload:
    """Fallback payload shape used when the spine module is unavailable."""

    subsystem: str
    status: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    timestamp_et: str = field(default_factory=now_et)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": self.subsystem,
            "status": self.status,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "details": dict(self.details),
            "timestamp_et": self.timestamp_et,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class InvariantViolationError(RuntimeError):
    """Raised when a hard invariant fails and enforcement is requested."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if isinstance(obj, bytes):
        return obj.hex()
    return repr(obj)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _differs(a: Any, b: Any) -> bool:
    if _is_number(a) and _is_number(b):
        return abs(float(a) - float(b)) > 1e-12
    try:
        return bool(a != b)
    except Exception:  # noqa: BLE001 - ambiguous truth values (arrays)
        return repr(a) != repr(b)


def _step_seed(seed: int, index: int) -> int:
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


# --------------------------------------------------------------------------- #
# Typed model
# --------------------------------------------------------------------------- #
@dataclass
class WorldState:
    step: int
    variables: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp_et: str = field(default_factory=now_et)

    def clone(self) -> "WorldState":
        return WorldState(
            step=self.step,
            variables=copy.deepcopy(self.variables),
            metadata=copy.deepcopy(self.metadata),
            timestamp_et=self.timestamp_et,
        )

    def state_hash(self) -> str:
        """Deterministic SHA-256 over canonical JSON of (step, variables)."""
        canonical = json.dumps(
            {"step": self.step, "variables": self.variables},
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class WorldAction:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    actor: str = "agent"


@dataclass
class InvariantCheck:
    name: str
    predicate: Callable[[WorldState], bool]
    description: str = ""
    hard: bool = True


@dataclass
class TransitionRule:
    name: str
    apply_fn: Callable[[WorldState, WorldAction, random.Random], dict[str, Any]]
    description: str = ""
    stochastic: bool = False


@dataclass
class RolloutStep:
    step: int
    action: WorldAction
    state_before: WorldState
    state_after: WorldState
    invariant_results: dict[str, bool]
    violations: list[str]


@dataclass
class RolloutResult:
    initial_state: WorldState
    final_state: WorldState
    steps: list[RolloutStep]
    all_invariants_held: bool
    violations: list[str]
    seed: int
    completed_at_et: str = field(default_factory=now_et)


@dataclass
class CounterfactualIntervention:
    variable: str
    value: Any
    at_step: int = 0
    extra_overrides: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def overrides(self) -> dict[str, Any]:
        merged = {self.variable: self.value}
        merged.update(self.extra_overrides)
        return merged


@dataclass
class CounterfactualResult:
    intervention: CounterfactualIntervention
    factual: RolloutResult
    counterfactual: RolloutResult
    outcome_deltas: dict[str, Any]
    affected_nodes: list[str]
    causal_effect_magnitude: float
    first_divergence_step: int | None
    summary: str
    evaluated_at_et: str = field(default_factory=now_et)


@dataclass
class WorldModelSimulator:
    name: str
    transition_rule: TransitionRule
    invariants: list[InvariantCheck] = field(default_factory=list)
    dependency_graph: dict[str, list[str]] = field(default_factory=dict)

    # -- invariants --------------------------------------------------------- #
    def _check(self, state: WorldState) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for inv in self.invariants:
            try:
                results[inv.name] = bool(inv.predicate(state))
            except Exception:  # noqa: BLE001 - a crashing predicate is a failed one
                results[inv.name] = False
        return results

    def _record(
        self,
        results: dict[str, bool],
        label: str,
        violations: list[str],
        enforce: bool,
    ) -> list[str]:
        local: list[str] = []
        for inv in self.invariants:
            if results.get(inv.name, True):
                continue
            msg = f"{label}:{inv.name}"
            local.append(msg)
            violations.append(msg)
            if enforce and inv.hard:
                raise InvariantViolationError(
                    f"[{self.name}] hard invariant '{inv.name}' violated at {label}"
                    + (f": {inv.description}" if inv.description else "")
                )
        return local

    # -- rollout ------------------------------------------------------------ #
    def _run(
        self,
        initial_state: WorldState,
        actions: list[WorldAction],
        seed: int,
        enforce: bool,
        interventions: dict[int, dict[str, Any]] | None = None,
    ) -> RolloutResult:
        interventions = interventions or {}
        start = initial_state.clone()
        cur = initial_state.clone()
        violations: list[str] = []
        steps: list[RolloutStep] = []

        init_results = self._check(cur)
        self._record(init_results, "initial", violations, enforce)

        def intervene(state: WorldState, at: int) -> WorldState:
            nxt = state.clone()
            nxt.variables.update(copy.deepcopy(interventions[at]))
            nxt.timestamp_et = now_et()
            self._record(self._check(nxt), f"intervention@{at}", violations, enforce)
            return nxt

        for i, action in enumerate(actions):
            if i in interventions:
                cur = intervene(cur, i)
            before = cur.clone()
            rng = random.Random(_step_seed(seed, i))
            updates = self.transition_rule.apply_fn(cur.clone(), action, rng)
            if updates is None:
                updates = {}
            if not isinstance(updates, dict):
                raise TypeError(
                    f"transition rule '{self.transition_rule.name}' must return a dict, "
                    f"got {type(updates).__name__}"
                )
            after = cur.clone()
            after.variables.update(copy.deepcopy(updates))
            after.step = before.step + 1
            after.timestamp_et = now_et()
            results = self._check(after)
            step_viol = self._record(results, f"step{after.step}", violations, enforce)
            steps.append(
                RolloutStep(
                    step=i,
                    action=action,
                    state_before=before,
                    state_after=after.clone(),
                    invariant_results=results,
                    violations=step_viol,
                )
            )
            cur = after

        if len(actions) in interventions:
            cur = intervene(cur, len(actions))

        return RolloutResult(
            initial_state=start,
            final_state=cur,
            steps=steps,
            all_invariants_held=not violations,
            violations=violations,
            seed=seed,
        )

    def rollout(
        self,
        initial_state: WorldState,
        actions: list[WorldAction],
        seed: int = 42,
        enforce_hard_invariants: bool = False,
    ) -> RolloutResult:
        """Roll the model forward. The caller's ``initial_state`` is never mutated."""
        return self._run(initial_state, list(actions), seed, enforce_hard_invariants)

    # -- counterfactuals ---------------------------------------------------- #
    def _downstream(self, roots: list[str]) -> set[str]:
        seen: set[str] = set()
        queue = deque(roots)
        while queue:
            node = queue.popleft()
            for child in self.dependency_graph.get(node, []):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        return seen

    def evaluate_counterfactual(
        self,
        initial_state: WorldState,
        actions: list[WorldAction],
        intervention: CounterfactualIntervention,
        outcome_keys: list[str] | None = None,
        seed: int = 42,
    ) -> CounterfactualResult:
        actions = list(actions)
        if (
            isinstance(intervention.at_step, bool)
            or not isinstance(intervention.at_step, int)
            or not (0 <= intervention.at_step <= len(actions))
        ):
            raise ValueError(
                f"intervention.at_step must satisfy 0 <= at_step <= {len(actions)}, "
                f"got {intervention.at_step!r}"
            )
        overrides = intervention.overrides()
        factual = self._run(initial_state, actions, seed, False)
        counter = self._run(
            initial_state, actions, seed, False, interventions={intervention.at_step: overrides}
        )

        fvars, cvars = factual.final_state.variables, counter.final_state.variables
        keys = list(outcome_keys) if outcome_keys is not None else sorted(set(fvars) | set(cvars))

        deltas: dict[str, Any] = {}
        numeric_sq = 0.0
        flips = 0
        for key in keys:
            v0, v1 = fvars.get(key), cvars.get(key)
            if _is_number(v0) and _is_number(v1):
                d = round(float(v1) - float(v0), 12)
                deltas[key] = d
                numeric_sq += d * d
            else:
                changed = _differs(v0, v1)
                deltas[key] = {"factual": v0, "counterfactual": v1, "changed": changed}
                flips += int(changed)
        magnitude = round(math.sqrt(numeric_sq) + flips, 12)

        # Trajectories of states indexed by "state before action i" (+ final state).
        f_traj = [s.state_before for s in factual.steps] + [factual.final_state]
        c_traj = [s.state_before for s in counter.steps] + [counter.final_state]
        diverged: set[str] = set()
        first_div: int | None = None
        for idx, (fs, cs) in enumerate(zip(f_traj, c_traj)):
            diff = {
                k
                for k in set(fs.variables) | set(cs.variables)
                if _differs(fs.variables.get(k), cs.variables.get(k))
            }
            if diff and first_div is None:
                first_div = idx
            diverged |= diff
        # Intermediate post-step states too (captures transient divergence).
        for fstep, cstep in zip(factual.steps, counter.steps):
            for k in set(fstep.state_after.variables) | set(cstep.state_after.variables):
                if _differs(fstep.state_after.variables.get(k), cstep.state_after.variables.get(k)):
                    diverged.add(k)

        affected = set(diverged)
        if diverged:
            affected |= self._downstream(list(overrides)) - (set(overrides) - diverged)
        affected_nodes = sorted(affected)

        changed_keys = [k for k, d in deltas.items() if (d["changed"] if isinstance(d, dict) else d != 0.0)]
        summary = (
            f"do({intervention.variable}={intervention.value!r}) before step {intervention.at_step}: "
            f"{len(changed_keys)}/{len(keys)} outcome keys changed"
            + (f" ({', '.join(changed_keys[:6])}{'...' if len(changed_keys) > 6 else ''})" if changed_keys else "")
            + f"; effect magnitude {magnitude:.6g}; first divergence at "
            + ("none" if first_div is None else f"step {first_div}")
            + f"; {len(affected_nodes)} affected nodes."
        )
        return CounterfactualResult(
            intervention=intervention,
            factual=factual,
            counterfactual=counter,
            outcome_deltas=deltas,
            affected_nodes=affected_nodes,
            causal_effect_magnitude=magnitude,
            first_divergence_step=first_div,
            summary=summary,
        )


# --------------------------------------------------------------------------- #
# Suite data model
# --------------------------------------------------------------------------- #
@dataclass
class WorldModelTask:
    task_id: str
    domain: str
    description: str
    simulator: WorldModelSimulator
    initial_state: WorldState
    actions: list[WorldAction]
    intervention: CounterfactualIntervention
    outcome_keys: list[str]
    factual_check: Callable[[RolloutResult], bool]
    counterfactual_check: Callable[[CounterfactualResult], bool]


@dataclass
class WorldModelTaskOutcome:
    task_id: str
    domain: str
    passed: bool
    factual_ok: bool
    counterfactual_ok: bool
    invariants_ok: bool
    outcome_deltas: dict[str, Any]
    affected_nodes: list[str]
    evaluated_at_et: str
    error: str | None = None


@dataclass
class WorldModelSuiteReport:
    total_tasks: int
    passed_tasks: int
    domain_counts: dict[str, int]
    outcomes: list[WorldModelTaskOutcome]
    all_passed: bool
    evaluated_at_et: str


# --------------------------------------------------------------------------- #
# Task construction helpers
# --------------------------------------------------------------------------- #
SOFTWARE = "software_dependency"
PHYSICAL = "physical_conservation"
RESOURCE = "resource_economic"

_Vars = dict[str, Any]


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def _inv(name: str, fn: Callable[[_Vars], bool], desc: str = "", hard: bool = True) -> InvariantCheck:
    return InvariantCheck(name=name, predicate=lambda s, _f=fn: bool(_f(s.variables)), description=desc, hard=hard)


def _act(name: str, **params: Any) -> WorldAction:
    return WorldAction(name=name, params=params)


def _task(
    task_id: str,
    domain: str,
    description: str,
    apply_fn: Callable[[WorldState, WorldAction, random.Random], dict[str, Any]],
    invariants: list[InvariantCheck],
    graph: dict[str, list[str]],
    init: _Vars,
    actions: list[WorldAction],
    intervention: CounterfactualIntervention,
    outcome_keys: list[str],
    factual_check: Callable[[RolloutResult], bool],
    counterfactual_check: Callable[[CounterfactualResult], bool],
    stochastic: bool = False,
) -> WorldModelTask:
    rule = TransitionRule(name=f"{task_id}_rule", apply_fn=apply_fn, description=description, stochastic=stochastic)
    sim = WorldModelSimulator(name=task_id, transition_rule=rule, invariants=invariants, dependency_graph=graph)
    return WorldModelTask(
        task_id=task_id,
        domain=domain,
        description=description,
        simulator=sim,
        initial_state=WorldState(step=0, variables=copy.deepcopy(init)),
        actions=actions,
        intervention=intervention,
        outcome_keys=outcome_keys,
        factual_check=factual_check,
        counterfactual_check=counterfactual_check,
    )


def _fv(r: RolloutResult) -> _Vars:
    return r.final_state.variables


# ============================ SOFTWARE (5) ================================= #
# 1. build DAG invalidation ------------------------------------------------- #
def _dag_want(v: _Vars, node: str) -> int:
    if node == "lib":
        return v["rev_lib"] * 31 + 7
    if node == "util":
        return v["rev_util"] * 17 + 3
    if node == "core":
        return (v["art_lib"] * 13 + v["art_util"] * 7) % 100003
    if node == "app":
        return (v["art_core"] * 5 + 1) % 100003
    return (v["art_lib"] * 3 + v["art_core"] * 11) % 100003  # tests


_DAG_ORDER = ["lib", "util", "core", "app", "tests"]


def _dag_initial(rev_lib: int, rev_util: int) -> _Vars:
    v: _Vars = {"rev_lib": rev_lib, "rev_util": rev_util, "rebuilds": 0, "last_action": "init"}
    for n in _DAG_ORDER:
        v[f"art_{n}"] = _dag_want(v, n)
    return v


def _dag_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name == "edit":
        v[f"rev_{action.params['target']}"] += 1
    elif action.name == "build_all":
        for n in _DAG_ORDER:
            want = _dag_want(v, n)
            if v[f"art_{n}"] != want:
                v[f"art_{n}"] = want
                v["rebuilds"] += 1
    else:
        raise ValueError(f"unknown action {action.name}")
    v["last_action"] = action.name
    return v


def _task_build_dag() -> WorldModelTask:
    def consistent(v: _Vars) -> bool:
        if v["last_action"] != "build_all":
            return True
        w = dict(v)
        for n in _DAG_ORDER:
            if v[f"art_{n}"] != _dag_want(w, n):
                return False
        return True

    return _task(
        "build_dag_invalidation", SOFTWARE,
        "Incremental build DAG: editing lib must rebuild exactly its transitive dependents; "
        "do(rev_util=7) forces the util->core->app/tests chain to rebuild too.",
        _dag_rule,
        [_inv("no_stale_artifacts_after_build", consistent, "after build_all every artifact matches its inputs")],
        {
            "rev_lib": ["art_lib"], "rev_util": ["art_util"],
            "art_lib": ["art_core", "art_tests"], "art_util": ["art_core"],
            "art_core": ["art_app", "art_tests"],
        },
        _dag_initial(1, 1),
        [_act("edit", target="lib"), _act("build_all"), _act("build_all")],
        CounterfactualIntervention("rev_util", 7, 0, description="util source changed out-of-band"),
        ["rebuilds", "art_util", "art_core", "art_app", "art_tests", "art_lib"],
        lambda r: _fv(r)["rebuilds"] == 4 and _fv(r)["art_util"] == r.initial_state.variables["art_util"],
        lambda c: _close(c.outcome_deltas["rebuilds"], 1.0)
        and {"art_util", "art_core", "art_app", "art_tests"} <= set(c.affected_nodes)
        and "rev_lib" not in c.affected_nodes
        and c.first_divergence_step == 0,
    )


# 2. microservice circuit breaker ------------------------------------------ #
def _cb_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    u = rng.random()  # always consumed -> common random numbers
    if action.name != "request":
        raise ValueError(f"unknown action {action.name}")
    v["requests"] += 1
    if v["breaker"] == "open":
        v["rejected"] += 1
        v["cooldown_left"] -= 1
        if v["cooldown_left"] <= 0:
            v["breaker"] = "half_open"
    elif u >= v["fail_rate"]:
        v["served"] += 1
        v["consecutive_failures"] = 0
        if v["breaker"] == "half_open":
            v["breaker"] = "closed"
    else:
        v["failed"] += 1
        v["consecutive_failures"] += 1
        if v["breaker"] == "half_open" or v["consecutive_failures"] >= v["threshold"]:
            v["breaker"] = "open"
            v["opened_count"] += 1
            v["cooldown_left"] = v["cooldown"]
            v["consecutive_failures"] = 0
    return v


def _task_circuit_breaker() -> WorldModelTask:
    return _task(
        "microservice_circuit_breaker", SOFTWARE,
        "Circuit breaker over a flaky backend: failures trip it open and shed load; "
        "do(fail_rate=0) shows the breaker would never have tripped.",
        _cb_rule,
        [
            _inv("request_conservation", lambda v: v["served"] + v["failed"] + v["rejected"] == v["requests"]),
            _inv("breaker_state_valid", lambda v: v["breaker"] in ("closed", "open", "half_open")),
            _inv("open_has_cooldown", lambda v: v["breaker"] != "open" or v["cooldown_left"] > 0),
        ],
        {"fail_rate": ["consecutive_failures", "failed", "served"],
         "consecutive_failures": ["breaker"], "breaker": ["rejected", "opened_count"]},
        {"fail_rate": 0.85, "breaker": "closed", "consecutive_failures": 0, "cooldown_left": 0,
         "threshold": 3, "cooldown": 3, "opened_count": 0, "requests": 0, "served": 0,
         "failed": 0, "rejected": 0},
        [_act("request") for _ in range(24)],
        CounterfactualIntervention("fail_rate", 0.0, 0, description="backend healthy"),
        ["opened_count", "rejected", "served", "failed", "breaker"],
        lambda r: _fv(r)["opened_count"] >= 1 and _fv(r)["rejected"] > 0,
        lambda c: c.counterfactual.final_state.variables["opened_count"] == 0
        and c.counterfactual.final_state.variables["served"] == 24
        and c.outcome_deltas["rejected"] < 0 and c.outcome_deltas["served"] > 0
        and {"breaker", "failed", "rejected"} <= set(c.affected_nodes),
        stochastic=True,
    )


# 3. cache invalidation cascade -------------------------------------------- #
def _cache_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name == "write":
        v["db_version"] += 1
        if v["cascade_enabled"]:
            v["c_profile"] = v["c_feed"] = v["c_page"] = -1
    elif action.name == "read":
        v["reads"] += 1
        if v["c_page"] == v["db_version"]:
            v["hits"] += 1
        elif v["c_page"] == -1:
            v["misses"] += 1
            v["c_profile"] = v["c_feed"] = v["c_page"] = v["db_version"]
        else:
            v["stale_reads"] += 1
    else:
        raise ValueError(f"unknown action {action.name}")
    return v


def _task_cache_cascade() -> WorldModelTask:
    return _task(
        "cache_invalidation_cascade", SOFTWARE,
        "profile->feed->page cache chain: a write cascades invalidation downstream; "
        "do(cascade_enabled=False) produces stale reads.",
        _cache_rule,
        [
            _inv("reads_accounted", lambda v: v["hits"] + v["misses"] + v["stale_reads"] == v["reads"]),
            _inv("cascade_prevents_staleness", lambda v: (not v["cascade_enabled"]) or v["stale_reads"] == 0),
        ],
        {"cascade_enabled": ["c_profile", "c_feed", "c_page"], "db_version": ["c_page", "stale_reads"],
         "c_profile": ["c_feed"], "c_feed": ["c_page"], "c_page": ["stale_reads", "hits", "misses"]},
        {"db_version": 0, "cascade_enabled": True, "c_profile": 0, "c_feed": 0, "c_page": 0,
         "reads": 0, "hits": 0, "misses": 0, "stale_reads": 0},
        [_act("read"), _act("write"), _act("read"), _act("write"), _act("read")],
        CounterfactualIntervention("cascade_enabled", False, 0, description="drop invalidation cascade"),
        ["stale_reads", "misses", "hits", "c_page"],
        lambda r: _fv(r)["stale_reads"] == 0 and _fv(r)["misses"] == 2 and _fv(r)["hits"] == 1,
        lambda c: c.counterfactual.final_state.variables["stale_reads"] == 2
        and c.outcome_deltas["misses"] == -2.0 and "stale_reads" in c.affected_nodes,
    )


# 4. auth state machine ---------------------------------------------------- #
def _auth_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    st = v["auth_state"]
    tok = f"tok-{state.step}"

    def fail() -> None:
        v["failed_attempts"] += 1
        if v["failed_attempts"] >= 3:
            v["auth_state"] = "locked"

    if action.name == "login":
        if st != "anonymous":
            v["ignored_events"] += 1
        elif action.params.get("ok", False):
            if v["mfa_enabled"]:
                v["auth_state"] = "mfa_pending"
            else:
                v["auth_state"], v["session_token"] = "authenticated", tok
        else:
            fail()
    elif action.name == "submit_mfa":
        if st != "mfa_pending":
            v["ignored_events"] += 1
        elif action.params.get("ok", False):
            v["auth_state"], v["session_token"] = "authenticated", tok
        else:
            fail()
    elif action.name == "access":
        v["access_granted" if st == "authenticated" else "access_denied"] += 1
    elif action.name == "logout":
        v["auth_state"], v["session_token"] = "anonymous", None
    else:
        raise ValueError(f"unknown action {action.name}")
    return v


def _task_auth() -> WorldModelTask:
    return _task(
        "auth_state_machine", SOFTWARE,
        "Authentication FSM: do(mfa_enabled=True) inserts an mfa_pending state, denying early access "
        "and delaying the session token.",
        _auth_rule,
        [
            _inv("token_iff_authenticated",
                 lambda v: (v["session_token"] is not None) == (v["auth_state"] == "authenticated")),
            _inv("lockout_consistent",
                 lambda v: (v["auth_state"] == "locked") == (v["failed_attempts"] >= 3)),
        ],
        {"mfa_enabled": ["auth_state"], "auth_state": ["session_token", "access_granted", "access_denied"]},
        {"auth_state": "anonymous", "failed_attempts": 0, "mfa_enabled": False, "session_token": None,
         "access_granted": 0, "access_denied": 0, "ignored_events": 0},
        [_act("login", ok=True), _act("access"), _act("submit_mfa", ok=True), _act("access")],
        CounterfactualIntervention("mfa_enabled", True, 0, description="enforce MFA"),
        ["auth_state", "session_token", "access_granted", "access_denied", "ignored_events"],
        lambda r: _fv(r)["auth_state"] == "authenticated" and _fv(r)["access_granted"] == 2
        and _fv(r)["session_token"] == "tok-0",
        lambda c: c.outcome_deltas["access_granted"] == -1.0 and c.outcome_deltas["access_denied"] == 1.0
        and c.outcome_deltas["session_token"]["changed"]
        and c.counterfactual.final_state.variables["auth_state"] == "authenticated"
        and c.counterfactual.final_state.variables["session_token"] == "tok-2",
    )


# 5. canary deployment rollback -------------------------------------------- #
_LADDER = [10, 25, 50, 100]


def _canary_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name == "traffic":
        n = int(action.params.get("n", 400))
        new_n = int(round(n * v["canary_pct"] / 100.0))
        errs = 0
        for i in range(n):
            u = rng.random()  # every request draws -> common random numbers
            if i < new_n and u < v["new_error_rate"]:
                errs += 1
        v["requests_new"] += new_n
        v["errors_new"] += errs
    elif action.name == "evaluate":
        if v["status"] == "canary" and v["requests_new"] > 0:
            rate = v["errors_new"] / v["requests_new"]
            v["last_rate"] = round(rate, 6)
            if rate > v["error_threshold"]:
                v["status"], v["canary_pct"] = "rolled_back", 0
            else:
                nxt = next((p for p in _LADDER if p > v["canary_pct"]), 100)
                v["canary_pct"] = nxt
                if nxt >= 100:
                    v["status"] = "promoted"
            v["requests_new"] = v["errors_new"] = 0
    else:
        raise ValueError(f"unknown action {action.name}")
    return v


def _task_canary() -> WorldModelTask:
    seq: list[WorldAction] = []
    for _ in range(3):
        seq += [_act("traffic", n=400), _act("evaluate")]
    return _task(
        "canary_deployment_rollback", SOFTWARE,
        "Progressive canary: a buggy release (30% errors) is rolled back at the first evaluation; "
        "do(new_error_rate=0) lets the same traffic promote it to 100%.",
        _canary_rule,
        [
            _inv("pct_in_range", lambda v: 0 <= v["canary_pct"] <= 100),
            _inv("rollback_zeroes_traffic", lambda v: v["status"] != "rolled_back" or v["canary_pct"] == 0),
            _inv("promotion_is_full", lambda v: v["status"] != "promoted" or v["canary_pct"] == 100),
        ],
        {"new_error_rate": ["errors_new", "last_rate"], "errors_new": ["status"],
         "status": ["canary_pct"], "canary_pct": ["requests_new"]},
        {"canary_pct": 10, "new_error_rate": 0.30, "error_threshold": 0.05, "requests_new": 0,
         "errors_new": 0, "status": "canary", "last_rate": 0.0},
        seq,
        CounterfactualIntervention("new_error_rate", 0.0, 0, description="release has no regression"),
        ["status", "canary_pct", "last_rate"],
        lambda r: _fv(r)["status"] == "rolled_back" and _fv(r)["canary_pct"] == 0,
        lambda c: c.counterfactual.final_state.variables["status"] == "promoted"
        and c.counterfactual.final_state.variables["canary_pct"] == 100
        and c.outcome_deltas["status"]["changed"] and c.outcome_deltas["canary_pct"] == 100.0,
        stochastic=True,
    )


# ============================ PHYSICAL (5) ================================= #
# 6. thermal conduction ----------------------------------------------------- #
_T_KEYS = [f"t{i}" for i in range(5)]


def _thermal_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "diffuse":
        raise ValueError(f"unknown action {action.name}")
    k = v["k"]
    t = np.array([v[key] for key in _T_KEYS], dtype=float)
    for _ in range(int(action.params.get("steps", 1))):
        flux = k * (t[:-1] - t[1:])  # flux across each interior face (left -> right)
        new = t.copy()
        new[:-1] -= flux
        new[1:] += flux
        t = new
    for key, val in zip(_T_KEYS, t):
        v[key] = float(val)
    return v


def _task_thermal() -> WorldModelTask:
    return _task(
        "thermal_conduction_conservation", PHYSICAL,
        "1-D rod, face-flux explicit diffusion: total thermal energy is conserved and the profile flattens; "
        "do(t2=60) (+energy_ref) injects exactly 40 units of heat.",
        _thermal_rule,
        [
            _inv("energy_conserved", lambda v: abs(sum(v[k] for k in _T_KEYS) - v["energy_ref"]) < 1e-9),
            _inv("temps_non_negative", lambda v: min(v[k] for k in _T_KEYS) >= -1e-12),
            _inv("max_principle", lambda v: max(v[k] for k in _T_KEYS) <= v["t_max_ref"] + 1e-9),
        ],
        {"t2": ["t1", "t3"], "t0": ["t1"], "t1": ["t0", "t2"], "t3": ["t2", "t4"], "t4": ["t3"]},
        {"t0": 80.0, "t1": 20.0, "t2": 20.0, "t3": 20.0, "t4": 20.0, "k": 0.25,
         "energy_ref": 160.0, "t_max_ref": 80.0},
        [_act("diffuse", steps=5) for _ in range(12)],
        CounterfactualIntervention("t2", 60.0, 0, extra_overrides={"energy_ref": 200.0},
                                   description="inject 40 units of heat into the middle cell"),
        _T_KEYS + ["energy_ref"],
        lambda r: (max(_fv(r)[k] for k in _T_KEYS) - min(_fv(r)[k] for k in _T_KEYS)) < 6.0
        and _close(sum(_fv(r)[k] for k in _T_KEYS), 160.0, 1e-9),
        lambda c: _close(sum(c.counterfactual.final_state.variables[k] for k in _T_KEYS), 200.0, 1e-9)
        and _close(sum(c.outcome_deltas[k] for k in _T_KEYS), 40.0, 1e-6)
        and set(_T_KEYS) <= set(c.affected_nodes),
    )


# 7. water phase transition ------------------------------------------------- #
def _phase(h: float, m: float) -> _Vars:
    ice_h, melt_h, wat_h, vap_h = 21.0 * m, 334.0 * m, 418.6 * m, 2256.0 * m
    ice = liq = vap = 0.0
    if h <= ice_h:
        t, ice = -10.0 + h / (m * 2.1), 1.0
    elif h <= ice_h + melt_h:
        t, liq = 0.0, (h - ice_h) / melt_h
        ice = 1.0 - liq
    elif h <= ice_h + melt_h + wat_h:
        t, liq = (h - ice_h - melt_h) / (m * 4.186), 1.0
    elif h <= ice_h + melt_h + wat_h + vap_h:
        t, vap = 100.0, (h - ice_h - melt_h - wat_h) / vap_h
        liq = 1.0 - vap
    else:
        t, vap = 100.0 + (h - ice_h - melt_h - wat_h - vap_h) / (m * 2.0), 1.0
    return {"temp_c": t, "ice_frac": ice, "liquid_frac": liq, "vapor_frac": vap}


def _water_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "heat":
        raise ValueError(f"unknown action {action.name}")
    q = float(action.params["q_kj"])
    v["heat_in_kj"] += q
    v["enthalpy_kj"] += q
    v.update(_phase(v["enthalpy_kj"], v["mass_kg"]))
    return v


def _task_water() -> WorldModelTask:
    init = {"mass_kg": 1.0, "enthalpy_kj": 0.0, "heat_in_kj": 0.0}
    init.update(_phase(0.0, 1.0))
    return _task(
        "water_phase_transition", PHYSICAL,
        "Heating ice at -10C through melting, warming and partial boiling with latent heats; "
        "do(mass_kg=2) leaves the same heat budget stuck mostly in the liquid phase.",
        _water_rule,
        [
            _inv("phase_fractions_sum_to_one",
                 lambda v: _close(v["ice_frac"] + v["liquid_frac"] + v["vapor_frac"], 1.0)),
            _inv("energy_accounted", lambda v: _close(v["enthalpy_kj"], v["heat_in_kj"])),
            _inv("mass_positive", lambda v: v["mass_kg"] > 0),
        ],
        {"mass_kg": ["temp_c", "ice_frac", "liquid_frac", "vapor_frac"],
         "enthalpy_kj": ["temp_c", "ice_frac", "liquid_frac", "vapor_frac"], "heat_in_kj": ["enthalpy_kj"]},
        init,
        [_act("heat", q_kj=q) for q in (21.0, 334.0, 418.6, 1128.0)],
        CounterfactualIntervention("mass_kg", 2.0, 0, description="double the sample mass"),
        ["temp_c", "ice_frac", "liquid_frac", "vapor_frac", "enthalpy_kj"],
        lambda r: _close(_fv(r)["temp_c"], 100.0, 1e-9) and _close(_fv(r)["vapor_frac"], 0.5, 1e-9),
        lambda c: _close(c.counterfactual.final_state.variables["vapor_frac"], 354.4 / (2 * 2256.0), 1e-9)
        and c.outcome_deltas["vapor_frac"] < 0 and _close(c.outcome_deltas["enthalpy_kj"], 0.0, 1e-9)
        and "vapor_frac" in c.affected_nodes,
    )


# 8. coupled tanks ---------------------------------------------------------- #
def _tank_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "flow":
        raise ValueError(f"unknown action {action.name}")
    dt = float(action.params.get("dt", 1.0))
    f_ab = v["k_ab"] * (v["h_a"] - v["h_b"]) * dt
    f_bc = v["k_bc"] * (v["h_b"] - v["h_c"]) * dt
    v["h_a"] -= f_ab
    v["h_b"] += f_ab - f_bc
    v["h_c"] += f_bc
    return v


def _task_tanks() -> WorldModelTask:
    return _task(
        "coupled_tank_mass_conservation", PHYSICAL,
        "Three equal-area tanks coupled by head-driven valves in a closed system: volume is conserved; "
        "do(k_bc=0) closes the B-C valve so tank C never fills.",
        _tank_rule,
        [
            _inv("volume_conserved", lambda v: abs(v["h_a"] + v["h_b"] + v["h_c"] - v["total_ref"]) < 1e-9),
            _inv("levels_non_negative", lambda v: min(v["h_a"], v["h_b"], v["h_c"]) >= -1e-12),
        ],
        {"k_ab": ["h_a", "h_b"], "k_bc": ["h_b", "h_c"], "h_a": ["h_b"], "h_b": ["h_c"]},
        {"h_a": 10.0, "h_b": 4.0, "h_c": 0.0, "k_ab": 0.2, "k_bc": 0.1, "total_ref": 14.0},
        [_act("flow", dt=1.0) for _ in range(120)],
        CounterfactualIntervention("k_bc", 0.0, 0, description="B-C valve closed"),
        ["h_a", "h_b", "h_c"],
        lambda r: all(abs(_fv(r)[k] - 14.0 / 3) < 0.05 for k in ("h_a", "h_b", "h_c")),
        lambda c: c.counterfactual.final_state.variables["h_c"] == 0.0
        and abs(c.counterfactual.final_state.variables["h_b"] - 7.0) < 0.01
        and c.outcome_deltas["h_c"] < -4.0 and "h_c" in c.affected_nodes,
    )


# 9. elastic collision ------------------------------------------------------ #
def _collision_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "advance":
        raise ValueError(f"unknown action {action.name}")
    remaining = float(action.params.get("dt", 1.0))
    if v["x1"] <= v["x2"] and v["v1"] > v["v2"]:
        th = (v["x2"] - v["x1"]) / (v["v1"] - v["v2"])
        if th <= remaining:
            v["x1"] += v["v1"] * th
            v["x2"] += v["v2"] * th
            m1, m2, u1, u2 = v["m1"], v["m2"], v["v1"], v["v2"]
            v["v1"] = ((m1 - m2) * u1 + 2 * m2 * u2) / (m1 + m2)
            v["v2"] = ((m2 - m1) * u2 + 2 * m1 * u1) / (m1 + m2)
            v["collisions"] += 1
            remaining -= th
    v["x1"] += v["v1"] * remaining
    v["x2"] += v["v2"] * remaining
    return v


def _task_collision() -> WorldModelTask:
    mom = lambda v: v["m1"] * v["v1"] + v["m2"] * v["v2"]  # noqa: E731
    ke = lambda v: 0.5 * v["m1"] * v["v1"] ** 2 + 0.5 * v["m2"] * v["v2"] ** 2  # noqa: E731
    return _task(
        "elastic_collision_momentum", PHYSICAL,
        "Event-driven 1-D elastic collision: momentum and kinetic energy are both conserved; "
        "do(m2=3) changes the outgoing velocities (the target starts at rest so p and KE references are unchanged).",
        _collision_rule,
        [
            _inv("momentum_conserved", lambda v: abs(mom(v) - v["p_ref"]) < 1e-9),
            _inv("kinetic_energy_conserved", lambda v: abs(ke(v) - v["ke_ref"]) < 1e-9),
            _inv("no_tunnelling", lambda v: v["x1"] <= v["x2"] + 1e-9),
        ],
        {"m2": ["v1", "v2"], "v1": ["x1"], "v2": ["x2"], "collisions": []},
        {"m1": 1.0, "m2": 1.0, "x1": 0.0, "x2": 2.0, "v1": 3.0, "v2": 0.0,
         "p_ref": 3.0, "ke_ref": 4.5, "collisions": 0},
        [_act("advance", dt=1.0) for _ in range(4)],
        CounterfactualIntervention("m2", 3.0, 0, description="heavier target"),
        ["v1", "v2", "x1", "x2", "collisions"],
        lambda r: _close(_fv(r)["v1"], 0.0) and _close(_fv(r)["v2"], 3.0) and _fv(r)["collisions"] == 1,
        lambda c: _close(c.counterfactual.final_state.variables["v1"], -1.5)
        and _close(c.counterfactual.final_state.variables["v2"], 1.5)
        and _close(mom(c.counterfactual.final_state.variables), mom(c.factual.final_state.variables))
        and {"v1", "v2", "x1", "x2"} <= set(c.affected_nodes),
    )


# 10. radioactive decay chain ---------------------------------------------- #
def _decay_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "decay":
        raise ValueError(f"unknown action {action.name}")
    n = v["n_total"]
    ua = [rng.random() for _ in range(n)]  # fixed-size draw blocks -> monotone coupling
    ub = [rng.random() for _ in range(n)]
    da = sum(1 for i in range(v["n_a"]) if ua[i] < v["p_a"])
    db = sum(1 for i in range(v["n_b"]) if ub[i] < v["p_b"])
    v["n_a"] -= da
    v["n_b"] += da - db
    v["n_c"] += db
    return v


def _task_decay() -> WorldModelTask:
    return _task(
        "radioactive_decay_chain", PHYSICAL,
        "Stochastic A->B->C decay of 1000 nuclei: nucleon count is conserved; "
        "do(p_a=0.3) accelerates the parent and, via CRN, depletes A strictly faster.",
        _decay_rule,
        [
            _inv("nuclei_conserved", lambda v: v["n_a"] + v["n_b"] + v["n_c"] == v["n_total"]),
            _inv("counts_non_negative", lambda v: min(v["n_a"], v["n_b"], v["n_c"]) >= 0),
        ],
        {"p_a": ["n_a", "n_b"], "p_b": ["n_b", "n_c"], "n_a": ["n_b"], "n_b": ["n_c"]},
        {"n_a": 1000, "n_b": 0, "n_c": 0, "n_total": 1000, "p_a": 0.10, "p_b": 0.20},
        [_act("decay") for _ in range(15)],
        CounterfactualIntervention("p_a", 0.30, 0, description="parent half-life shortened"),
        ["n_a", "n_b", "n_c"],
        lambda r: 100 < _fv(r)["n_a"] < 400 and _fv(r)["n_c"] > 200
        and sum(_fv(r)[k] for k in ("n_a", "n_b", "n_c")) == 1000,
        lambda c: c.outcome_deltas["n_a"] < -100 and c.outcome_deltas["n_c"] > 0
        and sum(c.counterfactual.final_state.variables[k] for k in ("n_a", "n_b", "n_c")) == 1000
        and {"n_a", "n_b"} <= set(c.affected_nodes),
        stochastic=True,
    )


# ========================== RESOURCE / ECONOMIC (5) ======================== #
# 11. bounded queue with backpressure -------------------------------------- #
def _queue_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "tick":
        raise ValueError(f"unknown action {action.name}")
    arrivals = sum(1 for _ in range(10) if rng.random() < v["arrival_p"])  # always 10 draws
    admit = min(arrivals, max(0, v["high_wm"] - v["queue_len"]))  # credit-based admission below the watermark
    v["throttled"] += arrivals - admit
    v["arrived"] += arrivals
    accepted = min(admit, v["capacity"] - v["queue_len"])
    v["dropped"] += admit - accepted
    v["queue_len"] += accepted
    svc = min(v["service_rate"], v["queue_len"])
    v["served"] += svc
    v["queue_len"] -= svc
    v["backpressure"] = v["queue_len"] >= v["high_wm"] - 2
    v["bp_ticks"] += int(v["backpressure"])
    return v


def _task_queue() -> WorldModelTask:
    return _task(
        "bounded_queue_backpressure", RESOURCE,
        "Bounded queue under overload: backpressure above the high watermark throttles producers and "
        "prevents drops; do(high_wm=1000) disables it and the queue overflows.",
        _queue_rule,
        [
            _inv("queue_within_capacity", lambda v: 0 <= v["queue_len"] <= v["capacity"]),
            _inv("arrivals_accounted",
                 lambda v: v["arrived"] == v["served"] + v["dropped"] + v["throttled"] + v["queue_len"]),
        ],
        {"high_wm": ["backpressure"], "backpressure": ["throttled", "queue_len"],
         "queue_len": ["dropped", "backpressure"], "service_rate": ["queue_len", "served"]},
        {"capacity": 20, "service_rate": 2, "high_wm": 15, "arrival_p": 0.5, "queue_len": 0,
         "arrived": 0, "served": 0, "dropped": 0, "throttled": 0, "backpressure": False, "bp_ticks": 0},
        [_act("tick") for _ in range(40)],
        CounterfactualIntervention("high_wm", 1000, 0, description="backpressure disabled"),
        ["dropped", "throttled", "bp_ticks", "queue_len", "served"],
        lambda r: _fv(r)["dropped"] == 0 and _fv(r)["throttled"] > 0 and _fv(r)["queue_len"] <= 20,
        lambda c: c.counterfactual.final_state.variables["dropped"] > 0
        and c.counterfactual.final_state.variables["throttled"] == 0
        and c.outcome_deltas["dropped"] > 0 and {"dropped", "throttled"} <= set(c.affected_nodes),
        stochastic=True,
    )


# 12. token bucket ---------------------------------------------------------- #
def _bucket_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "tick":
        raise ValueError(f"unknown action {action.name}")
    n = int(action.params.get("n", 0))
    v["elapsed"] += 1
    v["tokens"] = min(float(v["capacity"]), v["tokens"] + v["refill_rate"])
    a = min(n, int(math.floor(v["tokens"] + 1e-12)))
    v["tokens"] -= a
    v["requests"] += n
    v["allowed"] += a
    v["denied"] += n - a
    return v


def _task_bucket() -> WorldModelTask:
    bursts = [10, 0, 3, 3, 3, 8, 2, 2, 2, 6]
    return _task(
        "token_bucket_rate_limiter", RESOURCE,
        "Token bucket (capacity 10, refill 2/tick) under bursty load: admitted <= capacity + refill*elapsed; "
        "do(refill_rate=5) admits strictly more of the identical traffic.",
        _bucket_rule,
        [
            _inv("tokens_in_range", lambda v: -1e-9 <= v["tokens"] <= v["capacity"] + 1e-9),
            _inv("requests_accounted", lambda v: v["allowed"] + v["denied"] == v["requests"]),
            _inv("rate_bound", lambda v: v["allowed"] <= v["capacity"] + v["refill_rate"] * v["elapsed"] + 1e-9),
        ],
        {"refill_rate": ["tokens"], "tokens": ["allowed", "denied"]},
        {"capacity": 10, "refill_rate": 2.0, "tokens": 10.0, "elapsed": 0, "requests": 0,
         "allowed": 0, "denied": 0},
        [_act("tick", n=n) for n in bursts],
        CounterfactualIntervention("refill_rate", 5.0, 0, description="faster refill"),
        ["allowed", "denied", "tokens"],
        lambda r: _fv(r)["allowed"] <= 10 + 2 * 10 and _fv(r)["denied"] > 0
        and _fv(r)["allowed"] + _fv(r)["denied"] == 39,
        lambda c: c.outcome_deltas["allowed"] > 0 and c.outcome_deltas["denied"] < 0
        and _close(c.outcome_deltas["allowed"], -c.outcome_deltas["denied"])
        and "tokens" in c.affected_nodes,
    )


# 13. supply chain ---------------------------------------------------------- #
def _supply_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "day":
        raise ValueError(f"unknown action {action.name}")
    demand = 3 + rng.randint(0, 4)  # exactly one draw per day
    transit = []
    for days_left, qty in v["in_transit"]:
        if days_left - 1 <= 0:
            v["inv_retail"] += qty
        else:
            transit.append([days_left - 1, qty])
    sell = min(demand, v["inv_retail"])
    v["sold"] += sell
    v["lost_sales"] += demand - sell
    v["inv_retail"] -= sell
    position = v["inv_retail"] + sum(q for _, q in transit)
    if position <= v["reorder_point"]:
        ship = min(v["order_qty"], v["inv_wh"])
        if ship > 0:
            v["inv_wh"] -= ship
            transit.append([v["lead_time"], ship])
    v["in_transit"] = transit
    v["inv_wh"] += v["production_rate"]
    v["produced"] += v["production_rate"]
    return v


def _task_supply() -> WorldModelTask:
    return _task(
        "supply_chain_inventory", RESOURCE,
        "Factory->warehouse->retailer with lead times and random demand: unit conservation holds; "
        "do(reorder_point=2) reorders too late and loses sales.",
        _supply_rule,
        [
            _inv("units_conserved",
                 lambda v: v["initial_total"] + v["produced"]
                 == v["sold"] + v["inv_retail"] + v["inv_wh"] + sum(q for _, q in v["in_transit"])),
            _inv("inventory_non_negative", lambda v: v["inv_retail"] >= 0 and v["inv_wh"] >= 0),
        ],
        {"reorder_point": ["in_transit"], "in_transit": ["inv_retail"], "inv_retail": ["sold", "lost_sales"],
         "inv_wh": ["in_transit"]},
        {"inv_retail": 20, "inv_wh": 40, "in_transit": [], "reorder_point": 12, "order_qty": 15,
         "lead_time": 2, "production_rate": 5, "produced": 0, "sold": 0, "lost_sales": 0,
         "initial_total": 60},
        [_act("day") for _ in range(40)],
        CounterfactualIntervention("reorder_point", 2, 0, description="late reorder policy"),
        ["lost_sales", "sold", "inv_retail", "inv_wh"],
        lambda r: _fv(r)["sold"] > 0 and _fv(r)["lost_sales"] <= 0.1 * (_fv(r)["sold"] + _fv(r)["lost_sales"]),
        lambda c: c.outcome_deltas["lost_sales"] > 0 and "lost_sales" in c.affected_nodes
        and c.counterfactual.final_state.variables["initial_total"]
        + c.counterfactual.final_state.variables["produced"] > 0,
        stochastic=True,
    )


# 14. GPU cluster scheduler ------------------------------------------------- #
def _gpu_schedule(v: _Vars) -> None:
    remaining = []
    blocked = False
    for job in v["queue"]:
        jid, gpus, dur = job
        if not blocked and gpus <= v["free_gpus"]:
            v["free_gpus"] -= gpus
            v["running"].append([jid, gpus, dur])
        else:
            remaining.append(job)
            if not v["backfill"]:
                blocked = True  # strict FIFO: the head blocks everyone behind it
    v["queue"] = remaining


def _gpu_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name == "submit":
        p = action.params
        v["queue"].append([p["job"], p["gpus"], p["duration"]])
        v["submitted"] += 1
        _gpu_schedule(v)
    elif action.name == "tick":
        still = []
        for jid, gpus, rem in v["running"]:
            if rem - 1 <= 0:
                v["free_gpus"] += gpus
                v["completed"].append(jid)
            else:
                still.append([jid, gpus, rem - 1])
        v["running"] = still
        _gpu_schedule(v)
        v["wait_ticks"] += len(v["queue"])
    else:
        raise ValueError(f"unknown action {action.name}")
    return v


def _task_gpu() -> WorldModelTask:
    acts = [
        _act("submit", job="j1", gpus=3, duration=3),
        _act("submit", job="j2", gpus=3, duration=2),
        _act("submit", job="j3", gpus=1, duration=2),
    ] + [_act("tick") for _ in range(4)]
    return _task(
        "gpu_cluster_scheduler", RESOURCE,
        "4-GPU cluster, strict FIFO suffers head-of-line blocking; do(backfill=True) lets the 1-GPU job "
        "run beside the 3-GPU job, finishing more work with less waiting.",
        _gpu_rule,
        [
            _inv("gpu_conservation",
                 lambda v: v["free_gpus"] + sum(g for _, g, _ in v["running"]) == v["total_gpus"]),
            _inv("free_non_negative", lambda v: v["free_gpus"] >= 0),
            _inv("jobs_conserved",
                 lambda v: len(v["queue"]) + len(v["running"]) + len(v["completed"]) == v["submitted"]),
        ],
        {"backfill": ["queue", "running"], "queue": ["wait_ticks", "running"], "running": ["completed", "free_gpus"]},
        {"total_gpus": 4, "free_gpus": 4, "backfill": False, "queue": [], "running": [],
         "completed": [], "submitted": 0, "wait_ticks": 0},
        acts,
        CounterfactualIntervention("backfill", True, 0, description="enable backfill scheduling"),
        ["completed", "wait_ticks", "free_gpus"],
        lambda r: _fv(r)["completed"] == ["j1"] and _fv(r)["wait_ticks"] == 4,
        lambda c: len(c.counterfactual.final_state.variables["completed"]) == 2
        and c.counterfactual.final_state.variables["completed"] == ["j3", "j1"]
        and c.outcome_deltas["wait_ticks"] == -2.0 and "completed" in c.affected_nodes,
    )


# 15. conserved market exchange -------------------------------------------- #
_AGENTS = ["a", "b", "c", "d"]


def _market_rule(state: WorldState, action: WorldAction, rng: random.Random) -> dict[str, Any]:
    v = copy.deepcopy(state.variables)
    if action.name != "round":
        raise ValueError(f"unknown action {action.name}")
    for _ in range(5):
        b = _AGENTS[int(rng.random() * len(_AGENTS))]
        s = _AGENTS[int(rng.random() * len(_AGENTS))]  # both draws always consumed
        if b == s or v[f"cash_{b}"] < v["price"] or v[f"units_{s}"] < 1:
            v["rejected"] += 1
            continue
        v[f"cash_{b}"] -= v["price"]
        v[f"cash_{s}"] += v["price"]
        v[f"units_{b}"] += 1
        v[f"units_{s}"] -= 1
        v["trades"] += 1
        v["volume"] += v["price"]
    return v


def _task_market() -> WorldModelTask:
    init: _Vars = {"price": 10, "trades": 0, "rejected": 0, "volume": 0, "cash_ref": 400, "units_ref": 20}
    for a in _AGENTS:
        init[f"cash_{a}"], init[f"units_{a}"] = 100, 5
    graph = {"price": ["trades", "rejected", "volume"]}
    for a in _AGENTS:
        graph["trades"] = graph.get("trades", []) + [f"cash_{a}", f"units_{a}"]
    return _task(
        "conserved_market_exchange", RESOURCE,
        "Four agents trade one unit at a time at a posted price: total cash and units are exactly conserved; "
        "do(price=150) prices everyone out (cash 100), freezing all trade.",
        _market_rule,
        [
            _inv("cash_conserved", lambda v: sum(v[f"cash_{a}"] for a in _AGENTS) == v["cash_ref"]),
            _inv("units_conserved", lambda v: sum(v[f"units_{a}"] for a in _AGENTS) == v["units_ref"]),
            _inv("no_negative_holdings",
                 lambda v: all(v[f"cash_{a}"] >= 0 and v[f"units_{a}"] >= 0 for a in _AGENTS)),
        ],
        graph,
        init,
        [_act("round") for _ in range(12)],
        CounterfactualIntervention("price", 150, 0, description="price shock above everyone's cash"),
        ["trades", "rejected", "volume"] + [f"cash_{a}" for a in _AGENTS],
        lambda r: _fv(r)["trades"] > 0 and sum(_fv(r)[f"cash_{a}"] for a in _AGENTS) == 400
        and _fv(r)["trades"] + _fv(r)["rejected"] == 60,
        lambda c: c.counterfactual.final_state.variables["trades"] == 0
        and c.counterfactual.final_state.variables["rejected"] == 60
        and c.outcome_deltas["trades"] < 0 and "trades" in c.affected_nodes,
        stochastic=True,
    )


# --------------------------------------------------------------------------- #
# Suite API
# --------------------------------------------------------------------------- #
def get_worldmodel_suite() -> list[WorldModelTask]:
    """The 15 built-in tasks (5 software, 5 physical, 5 resource/economic)."""
    return [
        _task_build_dag(), _task_circuit_breaker(), _task_cache_cascade(), _task_auth(), _task_canary(),
        _task_thermal(), _task_water(), _task_tanks(), _task_collision(), _task_decay(),
        _task_queue(), _task_bucket(), _task_supply(), _task_gpu(), _task_market(),
    ]


def run_worldmodel_suite(seed: int = 42) -> WorldModelSuiteReport:
    outcomes: list[WorldModelTaskOutcome] = []
    domain_counts: dict[str, int] = {}
    for task in get_worldmodel_suite():
        domain_counts[task.domain] = domain_counts.get(task.domain, 0) + 1
        try:
            cf = task.simulator.evaluate_counterfactual(
                task.initial_state, task.actions, task.intervention, task.outcome_keys, seed=seed
            )
            factual_ok = bool(task.factual_check(cf.factual))
            cf_ok = bool(task.counterfactual_check(cf))
            inv_ok = cf.factual.all_invariants_held and cf.counterfactual.all_invariants_held
            deltas, affected = cf.outcome_deltas, cf.affected_nodes
            error = None
        except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task, not a crashed suite
            factual_ok = cf_ok = inv_ok = False
            deltas, affected = {}, []
            error = f"{type(exc).__name__}: {exc}"
        outcomes.append(
            WorldModelTaskOutcome(
                task_id=task.task_id,
                domain=task.domain,
                passed=factual_ok and cf_ok and inv_ok,
                factual_ok=factual_ok,
                counterfactual_ok=cf_ok,
                invariants_ok=inv_ok,
                outcome_deltas=deltas,
                affected_nodes=affected,
                evaluated_at_et=now_et(),
                error=error,
            )
        )
    passed = sum(1 for o in outcomes if o.passed)
    return WorldModelSuiteReport(
        total_tasks=len(outcomes),
        passed_tasks=passed,
        domain_counts=domain_counts,
        outcomes=outcomes,
        all_passed=passed == len(outcomes),
        evaluated_at_et=now_et(),
    )


# --------------------------------------------------------------------------- #
# Spine hooks
# --------------------------------------------------------------------------- #
def to_spine_payload(report: WorldModelSuiteReport | None = None) -> dict[str, Any]:
    """Summarise the suite as a spine-compatible dict (runs the suite if no report given)."""
    report = report if report is not None else run_worldmodel_suite()
    payload = SpinePayload(
        subsystem=SUBSYSTEM_NAME,
        status="pass" if report.all_passed else "fail",
        summary=f"{report.passed_tasks}/{report.total_tasks} world-model tasks passed",
        metrics={
            "total_tasks": report.total_tasks,
            "passed_tasks": report.passed_tasks,
            "domain_counts": dict(report.domain_counts),
        },
        details={
            "failed": [o.task_id for o in report.outcomes if not o.passed],
            "spine_available": SPINE_AVAILABLE,
        },
    )
    return payload.to_dict()


def register_with_spine() -> bool:
    """Register with the spine if present; a harmless no-op (returns False) otherwise."""
    if not SPINE_AVAILABLE or _spine is None:
        return False
    for attr in ("register_subsystem", "register"):
        fn = getattr(_spine, attr, None)
        if callable(fn):
            try:
                fn(SUBSYSTEM_NAME, to_spine_payload)
                return True
            except Exception:  # noqa: BLE001 - spine API mismatch must never break the engine
                return False
    return False


if __name__ == "__main__":  # pragma: no cover
    rep = run_worldmodel_suite()
    for o in rep.outcomes:
        print(f"{'PASS' if o.passed else 'FAIL'}  {o.domain:22s} {o.task_id}")
    print(f"{rep.passed_tasks}/{rep.total_tasks} passed  [{rep.evaluated_at_et}]")
