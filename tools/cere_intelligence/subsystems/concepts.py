"""``cere/concepts`` - universal abstract concepts, concept activation vectors, and
cross-domain concept transfer.

* :data:`UNIVERSAL_CONCEPTS` / :class:`ConceptOntology`: 20 domain-independent concepts, each with a
  definition, formal properties, related/opposite concepts and instantiations in four
  domains (software, economics, biology, planning).
* :class:`ConceptActivationVector`: a unit-norm linear direction fitted from positive vs. negative
  activations (difference of means, or ridge-regularised linear probe), with TCAV-style
  directional sensitivity.
* :class:`CrossDomainConceptMapper`: structured transfer of a concept between domains.
* :func:`export_concept_asset`: export into the unified spine ABI (family ``conceptual``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .spine import (
    CausalEvidenceStatus,
    PortabilityTier,
    PortableIntelligenceAsset,
    build_asset,
    now_et_iso,
)

DOMAINS: tuple[str, ...] = ("software", "economics", "biology", "planning")

CONCEPT_NAMES: tuple[str, ...] = (
    "identity", "hierarchy", "ownership", "dependency", "similarity", "contradiction",
    "competition", "cooperation", "causation", "recursion", "symmetry", "conservation",
    "equilibrium", "change", "growth", "risk", "constraints", "composition", "part_whole",
    "necessary_sufficient",
)


@dataclass(frozen=True)
class AbstractConcept:
    name: str
    definition: str
    formal_properties: tuple[str, ...]
    related: tuple[str, ...]
    opposites: tuple[str, ...]
    instantiations: Mapping[str, str]
    invariants: tuple[str, ...]

    def instantiation(self, domain: str) -> str:
        if domain not in self.instantiations:
            raise KeyError(f"concept {self.name!r} has no instantiation for domain {domain!r}")
        return self.instantiations[domain]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "definition": self.definition,
            "formal_properties": list(self.formal_properties),
            "related": list(self.related),
            "opposites": list(self.opposites),
            "instantiations": dict(self.instantiations),
            "invariants": list(self.invariants),
        }


def _c(name: str, definition: str, props: tuple[str, ...], related: tuple[str, ...],
       opposites: tuple[str, ...], sw: str, ec: str, bio: str, plan: str,
       invariants: tuple[str, ...] | None = None) -> AbstractConcept:
    return AbstractConcept(
        name=name,
        definition=definition,
        formal_properties=props,
        related=related,
        opposites=opposites,
        instantiations={"software": sw, "economics": ec, "biology": bio, "planning": plan},
        invariants=invariants or props[:2],
    )


_RAW: tuple[AbstractConcept, ...] = (
    _c("identity", "A thing is the same thing as itself and distinguishable from others across time and context.",
       ("reflexive", "persistent_under_change", "distinguishes_instances"), ("similarity", "part_whole"), ("change",),
       "object identity / primary key / hash of content", "a legal entity or a unique asset such as a share certificate",
       "an individual organism or a genotype", "a task or milestone with a stable id"),
    _c("hierarchy", "Elements arranged in levels where each level subsumes or governs the one below.",
       ("partial_order", "acyclic", "has_root_or_top"), ("composition", "part_whole", "ownership"), ("cooperation",),
       "class inheritance tree / call tree / directory tree", "org chart and supply-chain tiers",
       "taxonomic ranks and trophic levels", "work breakdown structure"),
    _c("ownership", "An exclusive, transferable right of control by one holder over a resource.",
       ("exclusive_holder", "transferable", "grants_control"), ("identity", "constraints", "hierarchy"), ("cooperation",),
       "a Rust owner binding / resource handle with a single owner", "property rights and equity stakes",
       "territory held by an organism or colony", "a task assigned to a single responsible owner"),
    _c("dependency", "One element cannot function or complete unless another is present or finished first.",
       ("directed", "transitive_closure", "acyclic_when_well_founded"), ("causation", "necessary_sufficient", "constraints"), ("identity",),
       "package import graph / build target prerequisites", "supply-chain input requirements and credit exposure",
       "predator-prey and symbiosis requirements for survival", "task precedence constraints in a schedule"),
    _c("similarity", "A graded relation measuring how much two things share in structure or behaviour.",
       ("symmetric", "reflexive", "graded"), ("identity", "contradiction"), ("contradiction",),
       "edit distance / embedding cosine between code", "substitute goods with high cross-elasticity",
       "homology and sequence similarity between species", "analogous past projects used as references"),
    _c("contradiction", "Two claims or states cannot both hold at the same time.",
       ("mutually_exclusive", "symmetric", "defeats_consistency"), ("constraints", "competition"), ("similarity", "cooperation"),
       "failing assertion / merge conflict / unsatisfiable constraints", "mutually exclusive contracts or conflicting incentives",
       "antagonistic gene products or mutually exclusive phenotypes", "two bookings for the same resource at the same time"),
    _c("competition", "Agents pursue the same limited resource so one agent's gain reduces another's.",
       ("scarce_resource", "negative_sum_for_rivals", "selection_pressure"), ("risk", "equilibrium", "constraints"), ("cooperation",),
       "threads contending for a lock / services competing for CPU", "firms competing for market share",
       "species competing for a niche", "projects competing for a fixed budget"),
    _c("cooperation", "Agents coordinate so that joint outcomes exceed what each could achieve alone.",
       ("positive_sum", "shared_goal", "requires_coordination"), ("composition", "equilibrium"), ("competition", "contradiction"),
       "microservices collaborating through a shared protocol", "trade agreements and joint ventures",
       "mutualism and social insects", "cross-functional teams delivering one milestone"),
    _c("causation", "A change in one variable produces a change in another through a mechanism.",
       ("directed", "temporal_precedence", "counterfactual_dependence"), ("dependency", "necessary_sufficient", "change"), ("identity",),
       "a function call mutating state / an event triggering a handler", "a rate cut reducing borrowing",
       "a gene mutation causing a phenotype change", "a delay on the critical path delaying delivery"),
    _c("recursion", "A structure or procedure defined in terms of a smaller instance of itself.",
       ("self_reference", "base_case", "well_founded"), ("hierarchy", "composition", "symmetry"), ("identity",),
       "a recursive function / tree traversal", "compounding reinvestment of returns",
       "fractal branching of vascular systems", "decomposing a goal into sub-goals recursively"),
    _c("symmetry", "A transformation leaves the essential structure unchanged.",
       ("invariance_under_transform", "group_structure", "reduces_description_length"), ("conservation", "equilibrium", "similarity"), ("change",),
       "idempotent operations and commutative merges", "reciprocal exchange with equal terms",
       "bilateral body plans", "interchangeable resources and symmetric roles"),
    _c("conservation", "A quantity is preserved through transformations; it is moved, not created or destroyed.",
       ("invariant_total", "flow_balance", "accounting_identity"), ("symmetry", "equilibrium", "constraints"), ("growth",),
       "reference counts and resource budgets that must balance", "double-entry accounting and money-supply identities",
       "mass and energy balance in a metabolism", "a fixed total budget reallocated across tasks"),
    _c("equilibrium", "Opposing forces balance so the state persists unless perturbed.",
       ("fixed_point", "restoring_force", "stability_analysis"), ("conservation", "competition", "cooperation"), ("change", "growth"),
       "a load balancer or autoscaler holding steady utilisation", "market-clearing price where supply equals demand",
       "homeostasis", "a resource-levelled steady-state plan"),
    _c("change", "A state differs between two moments in time.",
       ("temporal", "rate_of_change", "state_transition"), ("causation", "growth"), ("identity", "equilibrium"),
       "a commit / state mutation / diff", "price movements and shocks",
       "mutation and development", "a scope change or re-plan"),
    _c("growth", "A quantity increases over time, often proportionally to its current size.",
       ("monotone_increase", "rate_proportional_to_size", "bounded_by_constraints"), ("change", "risk"), ("conservation", "equilibrium"),
       "user base or data volume increasing", "compound interest and GDP expansion",
       "population growth and cell division", "scope or team expansion over time"),
    _c("risk", "A possible adverse outcome combined with uncertainty about whether it occurs.",
       ("probabilistic", "has_severity", "mitigable"), ("competition", "constraints", "growth"), ("equilibrium",),
       "failure probability and blast radius of a deployment", "volatility and downside exposure",
       "predation or disease exposure", "schedule risk and contingency buffers"),
    _c("constraints", "Conditions that restrict which states or actions are allowed.",
       ("restricts_feasible_set", "hard_or_soft", "composable_by_conjunction"), ("dependency", "ownership", "conservation"), ("growth",),
       "type constraints, invariants, and resource limits", "budget limits and regulation",
       "physiological limits and carrying capacity", "deadlines, budgets and resource caps"),
    _c("composition", "Complex wholes are built by combining simpler parts through defined rules.",
       ("associative_combination", "closure", "modular"), ("part_whole", "hierarchy", "recursion"), ("contradiction",),
       "function composition / module composition", "bundling products or portfolios",
       "cells forming tissues and organs", "assembling work packages into a deliverable"),
    _c("part_whole", "A component belongs to a larger whole that it helps constitute.",
       ("transitive", "asymmetric", "membership"), ("composition", "hierarchy", "identity"), ("similarity",),
       "a field in a struct / a module in a package", "a division within a company",
       "an organ within an organism", "a task within a work package"),
    _c("necessary_sufficient", "Conditions that must hold (necessary) versus conditions that guarantee an outcome (sufficient).",
       ("implication", "converse_not_implied", "logical_structure"), ("dependency", "causation", "constraints"), ("contradiction",),
       "preconditions versus postconditions of a function", "required licenses versus guaranteed approval",
       "a required nutrient versus a cause of survival", "required inputs versus a guaranteed outcome"),
)


class ConceptOntology:
    """Queryable collection of :class:`AbstractConcept` records."""

    def __init__(self, concepts: tuple[AbstractConcept, ...] = _RAW) -> None:
        self._concepts = {c.name: c for c in concepts}
        if len(self._concepts) != len(concepts):
            raise ValueError("duplicate concept names")
        names = set(self._concepts)
        for concept in concepts:
            for other in (*concept.related, *concept.opposites):
                if other not in names:
                    raise ValueError(f"concept {concept.name!r} references unknown concept {other!r}")
            missing = [d for d in DOMAINS if d not in concept.instantiations]
            if missing:
                raise ValueError(f"concept {concept.name!r} lacks instantiations for {missing}")

    def __len__(self) -> int:
        return len(self._concepts)

    def __contains__(self, name: object) -> bool:
        return name in self._concepts

    def names(self) -> list[str]:
        return list(self._concepts)

    def get(self, name: str) -> AbstractConcept:
        try:
            return self._concepts[name]
        except KeyError:
            raise KeyError(f"unknown concept {name!r}") from None

    def related(self, name: str) -> list[AbstractConcept]:
        return [self._concepts[n] for n in self.get(name).related]

    def opposites(self, name: str) -> list[AbstractConcept]:
        return [self._concepts[n] for n in self.get(name).opposites]

    def to_dict(self) -> dict[str, Any]:
        return {name: concept.to_dict() for name, concept in self._concepts.items()}


UNIVERSAL_CONCEPTS: Mapping[str, AbstractConcept] = {c.name: c for c in _RAW}
DEFAULT_ONTOLOGY = ConceptOntology()


# ---------------------------------------------------------------------------
# Concept activation vectors
# ---------------------------------------------------------------------------


def _as_matrix(name: str, arr: Any) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, dim), got shape {mat.shape}")
    if mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be finite")
    return mat


@dataclass(frozen=True)
class ConceptActivationVector:
    concept: str
    vector: np.ndarray
    method: str
    separability_accuracy: float
    margin: float
    threshold: float
    n_positive: int
    n_negative: int

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])

    def project(self, activations: Any) -> np.ndarray:
        acts = np.asarray(activations, dtype=np.float64)
        if acts.ndim == 1:
            acts = acts[None, :]
        if acts.ndim != 2 or acts.shape[1] != self.dim:
            raise ValueError(f"activations must have last dimension {self.dim}, got {acts.shape}")
        if not np.all(np.isfinite(acts)):
            raise ValueError("activations must be finite")
        return acts @ self.vector

    def cosine_alignment(self, activations: Any) -> np.ndarray:
        """Cosine between each activation and the CAV (0 for zero activations)."""
        acts = np.asarray(activations, dtype=np.float64)
        single = acts.ndim == 1
        proj = self.project(acts)
        norms = np.linalg.norm(np.atleast_2d(acts), axis=1)
        cos = np.divide(proj, norms, out=np.zeros_like(proj), where=norms > 0)
        cos = np.clip(cos, -1.0, 1.0)
        return cos[0] if single else cos

    def directional_sensitivity(self, gradients: Any) -> dict[str, float]:
        """TCAV score (fraction of positive directional derivatives) and mean derivative."""
        grads = np.asarray(gradients, dtype=np.float64)
        if grads.ndim == 1:
            grads = grads[None, :]
        deriv = self.project(grads)
        return {
            "tcav_score": float(np.mean(deriv > 0.0)),
            "mean_directional_derivative": float(np.mean(deriv)),
            "n": int(deriv.shape[0]),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept": self.concept,
            "method": self.method,
            "vector": [float(x) for x in self.vector],
            "separability_accuracy": self.separability_accuracy,
            "margin": self.margin,
            "threshold": self.threshold,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
        }


def fit_cav(
    concept_name: str,
    positive_activations: Any,
    negative_activations: Any,
    method: str = "difference_of_means",
    l2_reg: float = 1e-2,
) -> ConceptActivationVector:
    """Fit a unit-norm concept direction from positive vs. negative activations."""
    if concept_name not in UNIVERSAL_CONCEPTS:
        raise KeyError(f"unknown concept {concept_name!r}")
    if method not in ("difference_of_means", "ridge_linear"):
        raise ValueError("method must be 'difference_of_means' or 'ridge_linear'")
    if not np.isfinite(l2_reg) or l2_reg < 0:
        raise ValueError("l2_reg must be finite and >= 0")
    pos = _as_matrix("positive_activations", positive_activations)
    neg = _as_matrix("negative_activations", negative_activations)
    if pos.shape[1] != neg.shape[1]:
        raise ValueError(f"dimension mismatch: {pos.shape[1]} vs {neg.shape[1]}")
    mu_p, mu_n = pos.mean(axis=0), neg.mean(axis=0)
    diff = mu_p - mu_n
    if float(np.linalg.norm(diff)) < 1e-12:
        raise ValueError("positive and negative activations have zero separation")
    if method == "difference_of_means":
        direction = diff
    else:
        x = np.vstack([pos, neg])
        y = np.concatenate([np.ones(len(pos)), -np.ones(len(neg))])
        xc = x - x.mean(axis=0)
        yc = y - y.mean()
        gram = xc.T @ xc + l2_reg * max(len(x), 1) * np.eye(x.shape[1])
        rhs = xc.T @ yc
        if l2_reg == 0.0:
            # Unregularised normal equations may be singular (n < d, duplicate columns).
            direction = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        else:
            try:
                direction = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        if float(np.linalg.norm(direction)) < 1e-12:
            raise ValueError("ridge solution degenerated to zero")
    vec = direction / np.linalg.norm(direction)
    vec = vec / np.linalg.norm(vec)  # second pass keeps ||v||_2 within 1 ulp of 1.0
    p_proj, n_proj = pos @ vec, neg @ vec
    threshold = float((p_proj.mean() + n_proj.mean()) / 2.0)
    correct = int(np.sum(p_proj > threshold)) + int(np.sum(n_proj <= threshold))
    accuracy = correct / (len(pos) + len(neg))
    margin = float(p_proj.min() - n_proj.max())
    vec.setflags(write=False)
    return ConceptActivationVector(
        concept=concept_name, vector=vec, method=method,
        separability_accuracy=float(accuracy), margin=margin, threshold=threshold,
        n_positive=len(pos), n_negative=len(neg),
    )


# ---------------------------------------------------------------------------
# Cross-domain mapping
# ---------------------------------------------------------------------------

_ROLE_MAP: dict[str, dict[str, tuple[str, str]]] = {
    "dependency": {
        "software": ("module", "imports"),
        "economics": ("firm", "buys inputs from"),
        "biology": ("organism", "depends on for survival"),
        "planning": ("task", "must wait for"),
    },
}
_DEFAULT_ROLES: dict[str, tuple[str, str]] = {
    "software": ("component", "relates to"),
    "economics": ("agent", "transacts with"),
    "biology": ("organism", "interacts with"),
    "planning": ("task", "is linked to"),
}


@dataclass(frozen=True)
class CrossDomainTransfer:
    concept: str
    source_domain: str
    target_domain: str
    source_instantiation: str
    target_instantiation: str
    structural_invariants: tuple[str, ...]
    correspondences: tuple[tuple[str, str], ...]
    transfer_confidence: float
    related_concepts: tuple[str, ...]
    generated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept": self.concept,
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "source_instantiation": self.source_instantiation,
            "target_instantiation": self.target_instantiation,
            "structural_invariants": list(self.structural_invariants),
            "correspondences": [list(p) for p in self.correspondences],
            "transfer_confidence": self.transfer_confidence,
            "related_concepts": list(self.related_concepts),
        }


class CrossDomainConceptMapper:
    """Map a universal concept from one domain's instantiation to another's."""

    def __init__(self, ontology: ConceptOntology | None = None) -> None:
        self.ontology = ontology or DEFAULT_ONTOLOGY

    def map_concept(self, concept_name: str, source_domain: str, target_domain: str) -> CrossDomainTransfer:
        for dom in (source_domain, target_domain):
            if dom not in DOMAINS:
                raise ValueError(f"unknown domain {dom!r}; expected one of {DOMAINS}")
        concept = self.ontology.get(concept_name)
        src_role = _ROLE_MAP.get(concept_name, _DEFAULT_ROLES)
        s_entity, s_rel = src_role.get(source_domain, _DEFAULT_ROLES[source_domain])
        t_entity, t_rel = src_role.get(target_domain, _DEFAULT_ROLES[target_domain])
        pairs = (
            (s_entity, t_entity),
            (s_rel, t_rel),
            (concept.instantiation(source_domain), concept.instantiation(target_domain)),
        )
        # Same-domain mapping is the identity transfer; otherwise confidence is driven by the number
        # of formal properties the concept carries (more structure -> more to align) and by how
        # many related concepts the two domains' instantiations jointly reference.
        if source_domain == target_domain:
            confidence = 1.0
        else:
            confidence = round(min(0.95, 0.55 + 0.1 * len(concept.invariants) + 0.05 * len(concept.related)), 6)
        return CrossDomainTransfer(
            concept=concept_name,
            source_domain=source_domain,
            target_domain=target_domain,
            source_instantiation=concept.instantiation(source_domain),
            target_instantiation=concept.instantiation(target_domain),
            structural_invariants=concept.invariants,
            correspondences=pairs,
            transfer_confidence=confidence,
            related_concepts=concept.related,
            generated_at_et=now_et_iso(),
        )

    def map_all_domains(self, concept_name: str, source_domain: str) -> dict[str, CrossDomainTransfer]:
        return {d: self.map_concept(concept_name, source_domain, d) for d in DOMAINS if d != source_domain}


# ---------------------------------------------------------------------------
# Spine export
# ---------------------------------------------------------------------------


def export_concept_asset(
    item: ConceptActivationVector | CrossDomainTransfer,
    *,
    donor_provenance: dict[str, Any] | None = None,
    causal_evidence_status: CausalEvidenceStatus | str = CausalEvidenceStatus.behavioral_observed,
    compute_cost_usd: float = 0.0,
    version: str = "1.0.0",
) -> PortableIntelligenceAsset:
    """Export a CAV or a cross-domain mapping as a ``conceptual``/``knowledge`` spine asset."""
    if isinstance(item, ConceptActivationVector):
        payload = {"kind": "concept_activation_vector", **item.to_dict()}
        name = f"cav:{item.concept}"
        portability = PortabilityTier.neural
        transfer = float(max(0.0, min(1.0, item.separability_accuracy)))
        in_schema = {"activations": {"shape": [None, item.dim], "dtype": "float64"}}
        out_schema = {"alignment": {"dtype": "float64", "range": [-1.0, 1.0]}}
        pre = [f"hidden_dim=={item.dim}"]
    elif isinstance(item, CrossDomainTransfer):
        payload = {"kind": "cross_domain_concept_mapping", **item.to_dict()}
        name = f"xmap:{item.concept}:{item.source_domain}->{item.target_domain}"
        portability = PortabilityTier.universal
        transfer = float(item.transfer_confidence)
        in_schema = {"concept": "str", "source_domain": "str", "target_domain": "str"}
        out_schema = {"correspondences": "list[tuple[str, str]]"}
        pre = []
    else:
        raise TypeError("item must be a ConceptActivationVector or CrossDomainTransfer")
    return build_asset(
        family="conceptual", name=name, payload=payload, version=version, portability=portability,
        causal_evidence_status=causal_evidence_status, transfer_score=transfer,
        compute_cost_usd=compute_cost_usd, donor_provenance=donor_provenance,
        input_schema=in_schema, output_schema=out_schema, preconditions=pre,
    )


__all__ = [
    "DOMAINS", "CONCEPT_NAMES", "AbstractConcept", "ConceptOntology", "UNIVERSAL_CONCEPTS",
    "DEFAULT_ONTOLOGY", "ConceptActivationVector", "fit_cav", "CrossDomainTransfer",
    "CrossDomainConceptMapper", "export_concept_asset",
]
