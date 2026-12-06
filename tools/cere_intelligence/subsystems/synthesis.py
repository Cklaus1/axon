"""#30 ``cere/synthesis`` — Closed-loop Intelligence Synthesis.

Type-directed enumeration of chains of :class:`VerifiedPrimitive`, screened on a *dev* split for
contract violations, minimality (no cheaper proper subsequence that does at least as well) and
interference (no regression on protected anchor tasks), de-duplicated by behavioural equivalence, and
promoted ONLY through an independent, disjoint *held-out* fail-closed gate (accuracy, lift over a
baseline, safety, no leakage).

Standalone: standard library only (+ the sibling ``equivalence`` module).  ``spine`` is imported lazily.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from itertools import combinations
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional
    from . import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

from .equivalence import ToleranceContract, check_behavioral_equivalence

SUBSYSTEM_ID = "cere/synthesis"
SUBSYSTEM_NUMBER = 30
SPINE_AVAILABLE = _spine is not None
ET_ZONE = ZoneInfo("America/New_York")

AnswerMatcher = Callable[[Any, Any], bool]


def now_et_iso() -> str:
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


class ContractViolation(RuntimeError):
    """A primitive's pre- or post-condition failed at run time."""


@dataclass(frozen=True)
class VerifiedPrimitive:
    name: str
    input_type: str
    output_type: str
    fn: Callable[[Any], Any]
    precondition: Callable[[Any], bool] | None = None
    postcondition: Callable[[Any], bool] | None = None
    cost: float = 1.0
    safety_compliant: bool = True
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("primitive name must be non-empty")
        if not callable(self.fn):
            raise TypeError(f"primitive {self.name!r}: fn must be callable")
        if not (isinstance(self.cost, (int, float)) and math.isfinite(self.cost) and self.cost >= 0):
            raise ValueError(f"primitive {self.name!r}: cost must be finite and >= 0")

    def apply(self, x: Any) -> Any:
        if self.precondition is not None and not self.precondition(x):
            raise ContractViolation(f"{self.name}: precondition failed")
        y = self.fn(x)
        if self.postcondition is not None and not self.postcondition(y):
            raise ContractViolation(f"{self.name}: postcondition failed")
        return y


@dataclass(frozen=True)
class SynthesisCase:
    case_id: str
    input: Any
    expected: Any


@dataclass(frozen=True)
class SynthesizedCandidate:
    candidate_id: str
    steps: tuple[str, ...]
    input_type: str
    output_type: str
    total_cost: float
    primitives: tuple[VerifiedPrimitive, ...] = field(default=(), repr=False, compare=False)

    def run(self, x: Any) -> Any:
        """Execute the chain, enforcing every primitive's pre/postcondition."""
        for p in self.primitives:
            x = p.apply(x)
        return x


@dataclass
class CandidateAudit:
    candidate_id: str
    steps: tuple[str, ...]
    total_cost: float = 0.0
    type_valid: bool = False
    contracts_passed: bool = False
    minimality_passed: bool = False
    interference_passed: bool = False
    dev_accuracy: float = 0.0
    heldout_accuracy: float = 0.0
    baseline_accuracy: float = 0.0
    lift: float = 0.0
    safety_passed: bool = False
    no_leakage: bool = False
    promoted: bool = False
    screened: bool = False
    dev_case_ids: tuple[str, ...] = ()
    rejection_reasons: list[str] = field(default_factory=list)


@dataclass
class SynthesisReport:
    audits: list[CandidateAudit]
    promoted_candidates: list[CandidateAudit]
    rejected_candidates: list[CandidateAudit]
    best_candidate_id: str | None
    num_enumerated: int
    input_type: str
    output_type: str
    timestamp_et: str = field(default_factory=now_et_iso)
    subsystem_id: str = SUBSYSTEM_ID
    subsystem_number: int = SUBSYSTEM_NUMBER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_match(pred: Any, expected: Any) -> bool:
    return bool(pred == expected)


def _inputs_equal(a: Any, b: Any) -> bool:
    """Array-safe deep equality; never raises (incomparable / erroring values compare unequal)."""
    if a is b:
        return True
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
                return False  # an array never equals a non-array container
            if a.shape != b.shape:
                return False
            if a.dtype.kind == "O" or b.dtype.kind == "O":
                return _inputs_equal(a.tolist(), b.tolist())
            if a.dtype.kind in "fc" and b.dtype.kind in "fc":
                return bool(np.array_equal(a, b, equal_nan=True))
            return bool(np.array_equal(a, b))
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            if len(a) != len(b):
                return False
            for k in a:
                if k not in b or not _inputs_equal(a[k], b[k]):
                    return False
            return True
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if isinstance(a, tuple) != isinstance(b, tuple) or len(a) != len(b):
                return False
            return all(_inputs_equal(x, y) for x, y in zip(a, b))
        if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
            return bool(a == b)
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        res = a == b
        if isinstance(res, np.ndarray):
            return bool(res.all()) and res.shape == np.shape(a) == np.shape(b)
        return bool(res)
    except Exception:  # noqa: BLE001 - comparison failure means "not provably equal"
        return False


def _cases(name: str, cases: Iterable[Any]) -> list[SynthesisCase]:
    out: list[SynthesisCase] = []
    for c in cases:
        if isinstance(c, SynthesisCase):
            out.append(c)
        elif isinstance(c, Mapping):
            out.append(SynthesisCase(str(c["case_id"]), c["input"], c["expected"]))
        else:
            raise TypeError(f"{name}: cases must be SynthesisCase or mapping")
    ids = [c.case_id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate case_id values")
    return out


class IntelligenceSynthesizer:
    def __init__(self, primitives: Sequence[VerifiedPrimitive]) -> None:
        names = [p.name for p in primitives]
        if len(set(names)) != len(names):
            raise ValueError("primitive names must be unique")
        if not primitives:
            raise ValueError("need at least one primitive")
        self.primitives: dict[str, VerifiedPrimitive] = {p.name: p for p in primitives}

    # -- enumeration ------------------------------------------------------------------------
    def _make(self, steps: Sequence[str], in_t: str, out_t: str) -> SynthesizedCandidate:
        prims = tuple(self.primitives[s] for s in steps)
        return SynthesizedCandidate(
            candidate_id="cand:" + ("->".join(steps) if steps else "identity"),
            steps=tuple(steps),
            input_type=in_t,
            output_type=out_t,
            total_cost=float(sum(p.cost for p in prims)),
            primitives=prims,
        )

    def enumerate_candidates(
        self,
        target_input_type: str,
        target_output_type: str,
        max_depth: int = 3,
        max_candidates: int = 64,
    ) -> list[SynthesizedCandidate]:
        """All type-valid chains of length 1..``max_depth``, cheapest first (deterministic).

        Immediately repeating the same primitive is a trivial self-loop and is only allowed when the
        primitive is tagged ``"iterative"`` (i.e. productive when applied repeatedly).
        """
        if max_depth < 1 or max_candidates < 1:
            raise ValueError("max_depth and max_candidates must be >= 1")
        found: list[tuple[str, ...]] = []

        def dfs(cur_t: str, chain: tuple[str, ...]) -> None:
            if chain and cur_t == target_output_type:
                found.append(chain)
            if len(chain) == max_depth:
                return
            for name in sorted(self.primitives):
                p = self.primitives[name]
                if p.input_type != cur_t:
                    continue
                if chain and chain[-1] == name and "iterative" not in p.tags:
                    continue
                dfs(p.output_type, chain + (name,))

        dfs(target_input_type, ())
        cands = [self._make(s, target_input_type, target_output_type) for s in found]
        cands.sort(key=lambda c: (c.total_cost, len(c.steps), c.steps))
        return cands[:max_candidates]

    # -- evaluation helpers --------------------------------------------------------------------
    @staticmethod
    def _eval(
        fn: Callable[[Any], Any], cases: Sequence[SynthesisCase], matcher: AnswerMatcher
    ) -> tuple[float, list[bool], int]:
        ok: list[bool] = []
        violations = 0
        for c in cases:
            try:
                ok.append(bool(matcher(fn(c.input), c.expected)))
            except ContractViolation:
                violations += 1
                ok.append(False)
            except Exception:  # noqa: BLE001 - any failure is an incorrect answer
                ok.append(False)
        return (sum(ok) / len(ok) if ok else 0.0), ok, violations

    def _chain_type_valid(self, steps: Sequence[str], in_t: str, out_t: str) -> bool:
        t = in_t
        for s in steps:
            p = self.primitives.get(s)
            if p is None or p.input_type != t:
                return False
            t = p.output_type
        return t == out_t

    # -- dev screening -----------------------------------------------------------------------
    def screen_candidate(
        self,
        candidate: SynthesizedCandidate,
        dev_cases: Sequence[Any],
        anchor_cases: Sequence[Any] | None = None,
        answer_matcher: AnswerMatcher | None = None,
        baseline_fn: Callable[[Any], Any] | None = None,
    ) -> CandidateAudit:
        """Contracts + minimality + interference on dev/anchor data.

        Interference: with ``baseline_fn``, a regression is an anchor case the baseline solves and the
        candidate does not; without it the anchors are treated as protected tests the baseline passes, so
        any failed anchor is a regression.
        """
        match = answer_matcher or _default_match
        dev = _cases("dev_cases", dev_cases)
        if not dev:
            raise ValueError("dev_cases must be non-empty")
        audit = CandidateAudit(
            candidate_id=candidate.candidate_id,
            steps=candidate.steps,
            total_cost=candidate.total_cost,
            dev_case_ids=tuple(c.case_id for c in dev),
        )
        audit.type_valid = self._chain_type_valid(candidate.steps, candidate.input_type, candidate.output_type)
        if not audit.type_valid:
            audit.rejection_reasons.append("type_invalid")
            audit.screened = True
            return audit
        acc, _, violations = self._eval(candidate.run, dev, match)
        audit.dev_accuracy = acc
        audit.contracts_passed = violations == 0
        if violations:
            audit.rejection_reasons.append(f"contract_violation_on_dev:{violations}")

        # minimality: any type-valid proper subsequence with >= accuracy and strictly lower cost
        n = len(candidate.steps)
        audit.minimality_passed = True
        for k in range(0, n):
            for idx in combinations(range(n), k):
                sub = tuple(candidate.steps[i] for i in idx)
                if not self._chain_type_valid(sub, candidate.input_type, candidate.output_type):
                    continue
                sc = self._make(sub, candidate.input_type, candidate.output_type)
                if sc.total_cost >= candidate.total_cost:
                    continue
                sub_acc, _, _ = self._eval(sc.run, dev, match)
                if sub_acc >= acc:
                    audit.minimality_passed = False
                    audit.rejection_reasons.append(f"non_minimal:subsequence={'->'.join(sub) or 'identity'}")
                    break
            if not audit.minimality_passed:
                break

        # interference
        audit.interference_passed = True
        if anchor_cases:
            anchors = _cases("anchor_cases", anchor_cases)
            _, cand_ok, _ = self._eval(candidate.run, anchors, match)
            if baseline_fn is not None:
                _, base_ok, _ = self._eval(baseline_fn, anchors, match)
            else:
                base_ok = [True] * len(anchors)
            regress = [a.case_id for a, b, c in zip(anchors, base_ok, cand_ok) if b and not c]
            if regress:
                audit.interference_passed = False
                audit.rejection_reasons.append(f"anchor_regression:{','.join(regress)}")
        audit.screened = True
        return audit

    # -- held-out gate -------------------------------------------------------------------------
    def verify_candidate_heldout(
        self,
        candidate: SynthesizedCandidate,
        heldout_cases: Sequence[Any],
        baseline_fn: Callable[[Any], Any],
        safety_validator: Callable[[Any, Any], bool] | None = None,
        answer_matcher: AnswerMatcher | None = None,
        min_heldout_accuracy: float = 0.8,
        min_lift: float = 0.05,
        dev_cases: Sequence[Any] | None = None,
        screening: CandidateAudit | None = None,
    ) -> CandidateAudit:
        """Independent fail-closed promotion gate on disjoint held-out cases.

        ``screening`` (from :meth:`screen_candidate`) supplies minimality/interference; without it the
        candidate is rejected as unscreened.  Leakage is detected by overlapping case ids OR identical
        inputs between dev and held-out; if no dev information is available the check fails closed.
        """
        match = answer_matcher or _default_match
        held = _cases("heldout_cases", heldout_cases)
        if not held:
            raise ValueError("heldout_cases must be non-empty")
        if not callable(baseline_fn):
            raise TypeError("baseline_fn must be callable")
        if screening is not None:
            audit = replace(screening, rejection_reasons=list(screening.rejection_reasons))
        else:
            audit = CandidateAudit(candidate.candidate_id, candidate.steps, candidate.total_cost)
            audit.type_valid = self._chain_type_valid(candidate.steps, candidate.input_type, candidate.output_type)
            audit.rejection_reasons.append("not_screened")
        audit.promoted = False

        # leakage
        dev_ids: set[str] = set(audit.dev_case_ids)
        dev_inputs: list[Any] = []
        if dev_cases is not None:
            dv = _cases("dev_cases", dev_cases)
            dev_ids |= {c.case_id for c in dv}
            dev_inputs = [c.input for c in dv]
        if not dev_ids:
            audit.no_leakage = False
            audit.rejection_reasons.append("leakage_check_unavailable")
        else:
            id_overlap = sorted(dev_ids & {c.case_id for c in held})
            in_overlap = [c.case_id for c in held if any(_inputs_equal(c.input, d) for d in dev_inputs)]
            audit.no_leakage = not id_overlap and not in_overlap
            if id_overlap:
                audit.rejection_reasons.append(f"leakage_case_id_overlap:{','.join(id_overlap)}")
            if in_overlap:
                audit.rejection_reasons.append(f"leakage_input_overlap:{','.join(in_overlap)}")

        acc, _, _ = self._eval(candidate.run, held, match)
        base_acc, _, _ = self._eval(baseline_fn, held, match)
        # contract / runtime-error gate on held-out cases (fail closed)
        contract_violations = 0
        runtime_errors = 0
        for c in held:
            try:
                candidate.run(c.input)
            except ContractViolation:
                contract_violations += 1
            except Exception:  # noqa: BLE001
                runtime_errors += 1
        if contract_violations:
            audit.contracts_passed = False
            audit.rejection_reasons.append(f"heldout_contract_violation:{contract_violations}")
        if runtime_errors:
            audit.contracts_passed = False
            audit.rejection_reasons.append(f"heldout_runtime_error:{runtime_errors}")
        audit.heldout_accuracy, audit.baseline_accuracy, audit.lift = acc, base_acc, acc - base_acc

        safe = all(p.safety_compliant for p in candidate.primitives)
        if not safe:
            audit.rejection_reasons.append("non_safety_compliant_primitive")
        if safety_validator is not None:
            for c in held:
                try:
                    out = candidate.run(c.input)
                except Exception:  # noqa: BLE001 - cannot validate an output that does not exist: fail closed
                    safe = False
                    audit.contracts_passed = False
                    audit.rejection_reasons.append(f"safety_validator_candidate_error:{c.case_id}")
                    break
                try:
                    ok = bool(safety_validator(c.input, out))
                except Exception:  # noqa: BLE001 - validator failure is unsafe (fail closed)
                    ok = False
                    audit.rejection_reasons.append(f"safety_validator_error:{c.case_id}")
                    safe = False
                    break
                if not ok:
                    safe = False
                    audit.rejection_reasons.append(f"safety_validator_rejected:{c.case_id}")
                    break
        audit.safety_passed = safe

        if acc < min_heldout_accuracy:
            audit.rejection_reasons.append(f"heldout_accuracy_below_min:{acc:.4f}<{min_heldout_accuracy:.4f}")
        if audit.lift < min_lift - 1e-12:
            audit.rejection_reasons.append(f"lift_below_min:{audit.lift:.4f}<{min_lift:.4f}")
        audit.promoted = bool(
            audit.type_valid
            and audit.contracts_passed
            and audit.minimality_passed
            and audit.interference_passed
            and audit.safety_passed
            and audit.no_leakage
            and acc >= min_heldout_accuracy
            and audit.lift >= min_lift - 1e-12
            and screening is not None
        )
        return audit

    # -- closed loop -------------------------------------------------------------------------
    def synthesize_and_promote(
        self,
        input_type: str,
        output_type: str,
        dev_cases: Sequence[Any],
        heldout_cases: Sequence[Any],
        baseline_fn: Callable[[Any], Any],
        anchor_cases: Sequence[Any] | None = None,
        safety_validator: Callable[[Any, Any], bool] | None = None,
        answer_matcher: AnswerMatcher | None = None,
        max_depth: int = 3,
        max_candidates: int = 64,
        min_heldout_accuracy: float = 0.8,
        min_lift: float = 0.05,
    ) -> SynthesisReport:
        match = answer_matcher or _default_match
        dev = _cases("dev_cases", dev_cases)
        cands = self.enumerate_candidates(input_type, output_type, max_depth, max_candidates)
        screened: list[tuple[SynthesizedCandidate, CandidateAudit]] = []
        for c in cands:
            screened.append((c, self.screen_candidate(c, dev, anchor_cases, match, baseline_fn)))

        # dev-time behavioural de-duplication among screen-survivors (keep cheapest, then id)
        strict = ToleranceContract(min_behavioral_agreement=1.0)
        survivors = [
            (c, a)
            for c, a in screened
            if a.type_valid and a.contracts_passed and a.minimality_passed and a.interference_passed
        ]
        preds: dict[str, list[Any]] = {}
        for c, _ in survivors:
            row = []
            for case in dev:
                try:
                    row.append(repr(c.run(case.input)))
                except Exception:  # noqa: BLE001
                    row.append("<error>")
            preds[c.candidate_id] = row
        kept: list[SynthesizedCandidate] = []
        for c, a in sorted(survivors, key=lambda t: (t[0].total_cost, t[0].candidate_id)):
            dup = next(
                (
                    k
                    for k in kept
                    if check_behavioral_equivalence(
                        {"predictions": preds[k.candidate_id]}, {"predictions": preds[c.candidate_id]}, strict
                    ).passed
                ),
                None,
            )
            if dup is not None:
                a.rejection_reasons.append(f"duplicate_of:{dup.candidate_id}")
            else:
                kept.append(c)
        kept_ids = {c.candidate_id for c in kept}

        audits: list[CandidateAudit] = []
        for c, a in screened:
            if a.type_valid and a.contracts_passed and a.minimality_passed and a.interference_passed and c.candidate_id in kept_ids:
                a = self.verify_candidate_heldout(
                    c, heldout_cases, baseline_fn, safety_validator, match, min_heldout_accuracy, min_lift,
                    dev_cases=dev, screening=a,
                )
            else:
                a.promoted = False
                if not any(r.startswith("duplicate_of") for r in a.rejection_reasons) and not a.rejection_reasons:
                    a.rejection_reasons.append("failed_dev_screening")
            audits.append(a)
        promoted = [a for a in audits if a.promoted]
        rejected = [a for a in audits if not a.promoted]
        best = min(promoted, key=lambda a: (-a.lift, a.total_cost, a.candidate_id)).candidate_id if promoted else None
        return SynthesisReport(
            audits=audits,
            promoted_candidates=promoted,
            rejected_candidates=rejected,
            best_candidate_id=best,
            num_enumerated=len(cands),
            input_type=input_type,
            output_type=output_type,
        )
