"""``cere/multimodal`` - typed modality embeddings, cross-modal bridges and executable graphs.

* :class:`Modality` / :class:`ModalityEmbedding`: typed, validated vectors.
* :class:`CrossModalBridge`: a typed projector between exactly one ``(source, target)`` modality
  pair (ridge or orthogonal-Procrustes alignment) with top-k retrieval.
* :class:`ExecutableGraph` with :func:`convert_diagram_to_executable_graph` (structured dict or
  Mermaid flowchart text) and :func:`convert_ui_tree_to_executable_graph`: deterministic Kahn
  topological order, explicit cycle detection, deterministic execution traces.
* :func:`evaluate_cross_modal_alignment`: paired cosine, InfoNCE, Recall@k and MRR.
* :func:`export_multimodal_asset`: export into the unified spine ABI.
"""

from __future__ import annotations

import copy
import heapq
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .representation import (
    ProcrustesAlignment,
    RidgeAffineStitcher,
    fit_procrustes_alignment,
    fit_ridge_affine_stitcher,
)
from .spine import (
    CausalEvidenceStatus,
    PortabilityTier,
    PortableIntelligenceAsset,
    build_asset,
    canonical_json,
    ensure_et_timestamp,
    now_et_iso,
    sha256_hex,
)


class Modality(str, Enum):
    text = "text"
    code = "code"
    diagram_graph = "diagram_graph"
    ui_tree = "ui_tree"
    audio_events = "audio_events"
    video_timeline = "video_timeline"


MODALITIES: tuple[str, ...] = tuple(m.value for m in Modality)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModalityEmbedding:
    modality: Modality | str
    vector: np.ndarray
    source_id: str = ""
    created_at_et: str = ""

    def __post_init__(self) -> None:
        try:
            modality = Modality(self.modality)
        except ValueError:
            raise ValueError(f"invalid modality {self.modality!r}; expected one of {MODALITIES}") from None
        vec = np.array(self.vector, dtype=np.float64, copy=True)
        if vec.ndim != 1 or vec.shape[0] < 1:
            raise ValueError(f"embedding must be a non-empty 1-D vector, got shape {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("embedding must be finite")
        vec.setflags(write=False)
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "vector", vec)
        object.__setattr__(
            self, "created_at_et", ensure_et_timestamp(self.created_at_et) if self.created_at_et else now_et_iso()
        )

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.vector))

    def unit(self) -> np.ndarray:
        """Unit-normalised copy of the vector (zero vectors stay zero)."""
        n = self.norm
        out = self.vector / n if n > 0 else np.zeros_like(self.vector)
        out.setflags(write=False)
        return out

    def cosine(self, other: "ModalityEmbedding") -> float:
        if self.dim != other.dim:
            raise ValueError("dimension mismatch")
        return float(np.clip(self.unit() @ other.unit(), -1.0, 1.0))


def _stack(embs: Sequence[ModalityEmbedding], modality: Modality, name: str) -> np.ndarray:
    if len(embs) == 0:
        raise ValueError(f"{name} must be non-empty")
    for e in embs:
        if not isinstance(e, ModalityEmbedding):
            raise TypeError(f"{name} must contain ModalityEmbedding objects")
        if e.modality != modality:
            raise ValueError(f"{name} expected modality {modality.value!r}, got {e.modality.value!r}")
    dims = {e.dim for e in embs}
    if len(dims) != 1:
        raise ValueError(f"{name} embeddings have inconsistent dimensions {sorted(dims)}")
    return np.vstack([e.vector for e in embs])


# ---------------------------------------------------------------------------
# Cross-modal bridge
# ---------------------------------------------------------------------------


class CrossModalBridge:
    """Typed projector ``source_modality -> target_modality``."""

    def __init__(self, source_modality: Modality | str, target_modality: Modality | str, *, method: str = "ridge",
                 alpha: float = 1e-2) -> None:
        self.source_modality = Modality(source_modality)
        self.target_modality = Modality(target_modality)
        if method not in ("ridge", "procrustes"):
            raise ValueError("method must be 'ridge' or 'procrustes'")
        self.method = method
        self.alpha = float(alpha)
        self._map: RidgeAffineStitcher | ProcrustesAlignment | None = None
        self.source_dim = 0
        self.target_dim = 0

    @property
    def fitted(self) -> bool:
        return self._map is not None

    def fit(self, source_embeddings: Sequence[ModalityEmbedding], target_embeddings: Sequence[ModalityEmbedding]) -> "CrossModalBridge":
        x = _stack(source_embeddings, self.source_modality, "source_embeddings")
        y = _stack(target_embeddings, self.target_modality, "target_embeddings")
        if x.shape[0] != y.shape[0]:
            raise ValueError("source and target embeddings must be paired one-to-one")
        if self.method == "ridge":
            self._map = fit_ridge_affine_stitcher(x, y, alpha=self.alpha)
        else:
            self._map = fit_procrustes_alignment(x, y)
        self.source_dim, self.target_dim = x.shape[1], y.shape[1]
        return self

    def _check_source(self, emb: Any) -> None:
        if not isinstance(emb, ModalityEmbedding):
            raise TypeError("expected a ModalityEmbedding")
        if emb.modality != self.source_modality:
            raise ValueError(
                f"bridge {self.source_modality.value}->{self.target_modality.value} cannot project "
                f"a {emb.modality.value!r} embedding"
            )
        if self._map is None:
            raise RuntimeError("bridge is not fitted")
        if emb.dim != self.source_dim:
            raise ValueError(f"expected dimension {self.source_dim}, got {emb.dim}")

    def project(self, emb: ModalityEmbedding) -> ModalityEmbedding:
        self._check_source(emb)
        assert self._map is not None
        return ModalityEmbedding(self.target_modality, self._map.transform(emb.vector), source_id=emb.source_id)

    def retrieve_top_k(
        self, query_emb: ModalityEmbedding, candidates: Sequence[ModalityEmbedding], k: int = 5
    ) -> list[tuple[int, float]]:
        """Indices and cosines of the ``k`` target-modality candidates closest to the projected query."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        projected = self.project(query_emb)
        mat = _stack(candidates, self.target_modality, "candidates")
        if mat.shape[1] != self.target_dim:
            raise ValueError(f"candidates must have dimension {self.target_dim}")
        norms = np.linalg.norm(mat, axis=1)
        unit = np.divide(mat, norms[:, None], out=np.zeros_like(mat), where=norms[:, None] > 0)
        sims = unit @ projected.unit()
        order = sorted(range(len(sims)), key=lambda i: (-float(sims[i]), i))[:k]
        return [(i, float(sims[i])) for i in order]

    def to_dict(self) -> dict[str, Any]:
        if self._map is None:
            raise RuntimeError("bridge is not fitted")
        return {
            "kind": "cross_modal_bridge",
            "source_modality": self.source_modality.value,
            "target_modality": self.target_modality.value,
            "method": self.method,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "mean_cosine": self._map.mean_cosine,
            "map": self._map.to_dict(),
        }


# ---------------------------------------------------------------------------
# Executable graphs
# ---------------------------------------------------------------------------


class CycleDetectedError(ValueError):
    """Raised when a topological order or execution is requested on a cyclic graph."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = list(cycle)
        super().__init__("cycle detected: " + " -> ".join(self.cycle))


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    label: str = ""
    kind: str = "step"
    action: str | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("node_id must be a non-empty string")


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    label: str = ""
    kind: str = "flow"


Handler = Callable[[dict[str, Any], GraphNode], "Mapping[str, Any] | None"]


@dataclass(frozen=True)
class ExecutionResult:
    trace: tuple[dict[str, Any], ...]
    final_state: dict[str, Any]
    order: tuple[str, ...]
    sha256_digest: str


class ExecutableGraph:
    """Typed directed graph with deterministic ordering and execution."""

    def __init__(self, nodes: Sequence[GraphNode], edges: Sequence[GraphEdge], *, kind: str = "diagram_graph") -> None:
        self.kind = kind
        self._nodes: dict[str, GraphNode] = {}
        for node in nodes:
            if node.node_id in self._nodes:
                raise ValueError(f"duplicate node id {node.node_id!r}")
            self._nodes[node.node_id] = node
        self._edges: list[GraphEdge] = []
        for edge in edges:
            for end in (edge.source, edge.target):
                if end not in self._nodes:
                    raise ValueError(f"edge references unknown node {end!r}")
            self._edges.append(edge)

    @property
    def nodes(self) -> list[GraphNode]:
        return list(self._nodes.values())

    @property
    def edges(self) -> list[GraphEdge]:
        return list(self._edges)

    def node(self, node_id: str) -> GraphNode:
        return self._nodes[node_id]

    def _order_edges(self, kinds: Sequence[str] | None) -> list[GraphEdge]:
        return [e for e in self._edges if kinds is None or e.kind in kinds]

    def _kahn(self, kinds: Sequence[str] | None) -> tuple[list[str], list[str]]:
        indeg = {n: 0 for n in self._nodes}
        succ: dict[str, list[str]] = {n: [] for n in self._nodes}
        for e in self._order_edges(kinds):
            indeg[e.target] += 1
            succ[e.source].append(e.target)
        heap = [n for n, d in indeg.items() if d == 0]
        heapq.heapify(heap)
        out: list[str] = []
        while heap:
            n = heapq.heappop(heap)
            out.append(n)
            for m in succ[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    heapq.heappush(heap, m)
        return out, sorted(n for n, d in indeg.items() if d > 0)

    def find_cycle(self, kinds: Sequence[str] | None = None) -> list[str] | None:
        """One concrete cycle ``[a, b, ..., a]`` (deterministic), or ``None``."""
        _, stuck = self._kahn(kinds)
        if not stuck:
            return None
        stuck_set = set(stuck)
        adj: dict[str, set[str]] = {n: set() for n in stuck}
        for e in self._order_edges(kinds):
            if e.source in stuck_set and e.target in stuck_set:
                adj[e.source].add(e.target)
        # Deterministic iterative 3-color DFS (sorted roots, sorted neighbors). A gray hit is a
        # back edge, so the path slice from that node is an exact simple cycle.
        white, gray, black = 0, 1, 2
        color = {n: white for n in stuck}
        for root in stuck:  # ``stuck`` is already sorted
            if color[root] != white:
                continue
            path = [root]
            color[root] = gray
            iters = [iter(sorted(adj[root]))]
            while iters:
                advanced = False
                for nxt in iters[-1]:
                    if color[nxt] == gray:
                        return path[path.index(nxt):] + [nxt]
                    if color[nxt] == white:
                        color[nxt] = gray
                        path.append(nxt)
                        iters.append(iter(sorted(adj[nxt])))
                        advanced = True
                        break
                if not advanced:
                    color[path.pop()] = black
                    iters.pop()
        return None  # pragma: no cover - ``stuck`` non-empty implies a cycle

    def has_cycle(self, kinds: Sequence[str] | None = None) -> bool:
        return bool(self._kahn(kinds)[1])

    def topological_order(self, kinds: Sequence[str] | None = None) -> list[str]:
        """Kahn's algorithm with lexicographic tie-breaking; raises :class:`CycleDetectedError`."""
        order, stuck = self._kahn(kinds)
        if stuck:
            raise CycleDetectedError(self.find_cycle(kinds) or stuck)
        return order

    def successors(self, node_id: str, kinds: Sequence[str] | None = None) -> list[str]:
        return [e.target for e in self._order_edges(kinds) if e.source == node_id]

    def execute(
        self,
        initial_state: Mapping[str, Any] | None = None,
        handlers: Mapping[str, Handler] | None = None,
        *,
        kinds: Sequence[str] | None = None,
    ) -> ExecutionResult:
        """Run nodes in topological order. A handler is looked up by ``action`` then ``node_id``
        and returns a mapping merged into the state (or ``None``); nodes without a handler are
        recorded as ``noop``. Every step is deterministic and traced."""
        state: dict[str, Any] = copy.deepcopy(dict(initial_state or {}))
        handlers = dict(handlers or {})
        order = self.topological_order(kinds)
        trace: list[dict[str, Any]] = []
        for step, node_id in enumerate(order):
            node = self._nodes[node_id]
            handler = handlers.get(node.action) if node.action is not None else None
            handler = handler or handlers.get(node_id)
            before = copy.deepcopy(state)
            status = "noop"
            if handler is not None:
                update = handler(state, node)
                if update is not None:
                    if not isinstance(update, Mapping):
                        raise TypeError(f"handler for {node_id!r} must return a mapping or None")
                    state.update(copy.deepcopy(dict(update)))
                status = "ok"
            changed = sorted(k for k in state if k not in before or state[k] != before[k])
            trace.append({"step": step, "node": node_id, "label": node.label, "action": node.action,
                          "status": status, "changed": changed})
        digest = sha256_hex(canonical_json({"order": order, "trace": trace, "state": state}))
        return ExecutionResult(tuple(trace), state, tuple(order), digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "nodes": [
                {"id": n.node_id, "label": n.label, "kind": n.kind, "action": n.action, "attrs": dict(n.attrs)}
                for n in sorted(self._nodes.values(), key=lambda n: n.node_id)
            ],
            "edges": sorted(
                ([e.source, e.target, e.label, e.kind] for e in self._edges), key=lambda e: tuple(e)
            ),
        }

    @property
    def sha256_digest(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


_MERMAID_NODE = r"(?P<{p}id>[A-Za-z_][\w.-]*)(?:\s*(?:\[\[(?P<{p}l1>[^\]]*)\]\]|\[(?P<{p}l2>[^\]]*)\]|\((?P<{p}l3>[^)]*)\)|\{{(?P<{p}l4>[^}}]*)\}}))?"
_MERMAID_EDGE_RE = re.compile(
    r"^\s*" + _MERMAID_NODE.format(p="a_") + r"\s*(?P<arrow>-->|---|==>|-\.->)\s*(?:\|(?P<elabel>[^|]*)\|\s*)?"
    + _MERMAID_NODE.format(p="b_") + r"\s*$"
)
_MERMAID_NODE_ONLY_RE = re.compile(r"^\s*" + _MERMAID_NODE.format(p="a_") + r"\s*$")
_MERMAID_HEADER_RE = re.compile(r"^\s*(?:flowchart|graph)\b", re.IGNORECASE)
_SHAPE_KIND = (("l1", "subroutine"), ("l2", "step"), ("l3", "terminal"), ("l4", "decision"))


def _mermaid_node(m: re.Match[str], prefix: str) -> GraphNode:
    node_id = m.group(f"{prefix}id")
    label, kind = "", "step"
    for suffix, k in _SHAPE_KIND:
        val = m.group(f"{prefix}{suffix}")
        if val is not None:
            label, kind = val.strip().strip('"'), k
            break
    return GraphNode(node_id=node_id, label=label or node_id, kind=kind, action=_slug(label or node_id))


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "step"


def _merge_node(nodes: dict[str, GraphNode], new: GraphNode) -> None:
    old = nodes.get(new.node_id)
    if old is None or (old.label == old.node_id and new.label != new.node_id):
        nodes[new.node_id] = new


def _parse_mermaid(text: str) -> ExecutableGraph:
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    for raw in text.replace(";", "\n").splitlines():
        line = raw.split("%%", 1)[0].strip()
        if not line or _MERMAID_HEADER_RE.match(line) or line.lower().startswith(("subgraph", "end", "style", "classdef", "class ")):
            continue
        m = _MERMAID_EDGE_RE.match(line)
        if m:
            a, b = _mermaid_node(m, "a_"), _mermaid_node(m, "b_")
            _merge_node(nodes, a)
            _merge_node(nodes, b)
            edges.append(GraphEdge(a.node_id, b.node_id, (m.group("elabel") or "").strip(), "flow"))
            continue
        m = _MERMAID_NODE_ONLY_RE.match(line)
        if m:
            _merge_node(nodes, _mermaid_node(m, "a_"))
            continue
        raise ValueError(f"unsupported Mermaid line: {line!r}")
    if not nodes:
        raise ValueError("Mermaid diagram contains no nodes")
    return ExecutableGraph(list(nodes.values()), edges, kind="diagram_graph")


def convert_diagram_to_executable_graph(diagram: Mapping[str, Any] | str) -> ExecutableGraph:
    """Convert a structured diagram dict (``nodes`` + ``edges``) or Mermaid flowchart text."""
    if isinstance(diagram, str):
        return _parse_mermaid(diagram)
    if not isinstance(diagram, Mapping):
        raise TypeError("diagram must be a dict or Mermaid text")
    raw_nodes, raw_edges = diagram.get("nodes"), diagram.get("edges", [])
    if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)) or not raw_nodes:
        raise ValueError("diagram['nodes'] must be a non-empty list")
    nodes: list[GraphNode] = []
    for item in raw_nodes:
        if isinstance(item, str):
            nodes.append(GraphNode(item, item, action=_slug(item)))
            continue
        if not isinstance(item, Mapping) or "id" not in item:
            raise ValueError("each node needs an 'id'")
        label = str(item.get("label", item["id"]))
        extra = {k: v for k, v in item.items() if k not in ("id", "label", "kind", "action")}
        nodes.append(GraphNode(str(item["id"]), label, str(item.get("kind", "step")),
                               str(item["action"]) if item.get("action") is not None else _slug(label), extra))
    edges: list[GraphEdge] = []
    for item in raw_edges:
        if isinstance(item, Mapping):
            src, dst = item.get("source", item.get("from")), item.get("target", item.get("to"))
            label = str(item.get("label", ""))
        elif isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 2:
            src, dst = item[0], item[1]
            label = str(item[2]) if len(item) > 2 else ""
        else:
            raise ValueError(f"invalid edge {item!r}")
        if src is None or dst is None:
            raise ValueError(f"invalid edge {item!r}")
        edges.append(GraphEdge(str(src), str(dst), label, "flow"))
    return ExecutableGraph(nodes, edges, kind="diagram_graph")


def convert_ui_tree_to_executable_graph(ui_tree: Mapping[str, Any]) -> ExecutableGraph:
    """Convert a nested UI tree (``id``, ``role``, ``label``, ``action``, ``children``).

    ``child`` edges (parent -> child) encode the tree; ``flow`` edges chain the actionable
    nodes in document (pre-order) order, i.e. the order a user/agent would trigger them.
    ``ExecutableGraph.execute()`` / ``topological_order()`` default to ``kinds=None``, which
    traverses *all* edges (both ``child`` and ``flow``); pass ``kinds=["flow"]`` for flow-only
    execution in actionable-document order, or ``kinds=["child"]`` for the tree structure.
    """
    if not isinstance(ui_tree, Mapping) or "id" not in ui_tree:
        raise ValueError("ui_tree must be a dict with an 'id'")
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    actionable: list[str] = []
    seen: set[str] = set()

    def walk(node: Mapping[str, Any], parent: str | None) -> None:
        if not isinstance(node, Mapping) or "id" not in node:
            raise ValueError("every UI node needs an 'id'")
        node_id = str(node["id"])
        if node_id in seen:
            raise ValueError(f"duplicate UI node id {node_id!r}")
        seen.add(node_id)
        action = node.get("action")
        nodes.append(GraphNode(node_id, str(node.get("label", node_id)), str(node.get("role", "element")),
                               str(action) if action else None, {"role": str(node.get("role", "element"))}))
        if parent is not None:
            edges.append(GraphEdge(parent, node_id, "", "child"))
        if action:
            actionable.append(node_id)
        for child in node.get("children", []) or []:
            walk(child, node_id)

    walk(ui_tree, None)
    for a, b in zip(actionable, actionable[1:]):
        edges.append(GraphEdge(a, b, "then", "flow"))
    return ExecutableGraph(nodes, edges, kind="ui_tree")


# ---------------------------------------------------------------------------
# Cross-modal alignment evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossModalAlignmentReport:
    n_pairs: int
    positive_cosine_mean: float
    negative_cosine_mean: float
    margin: float
    infonce_loss: float
    infonce_source_to_target: float
    infonce_target_to_source: float
    recall_at_1: float
    recall_at_5: float
    mrr: float
    temperature: float
    source_modality: str
    target_modality: str
    generated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "cross_modal_alignment", "n_pairs": self.n_pairs,
            "positive_cosine_mean": self.positive_cosine_mean, "negative_cosine_mean": self.negative_cosine_mean,
            "margin": self.margin, "infonce_loss": self.infonce_loss,
            "infonce_source_to_target": self.infonce_source_to_target,
            "infonce_target_to_source": self.infonce_target_to_source,
            "recall_at_1": self.recall_at_1, "recall_at_5": self.recall_at_5, "mrr": self.mrr,
            "temperature": self.temperature, "source_modality": self.source_modality,
            "target_modality": self.target_modality,
        }


def _log_softmax_diag(logits: np.ndarray) -> float:
    shifted = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(shifted).sum(axis=1))
    return float(np.mean(lse - np.diag(shifted)))


def evaluate_cross_modal_alignment(
    source_embeddings: Sequence[ModalityEmbedding],
    target_embeddings: Sequence[ModalityEmbedding],
    *,
    temperature: float = 0.07,
) -> CrossModalAlignmentReport:
    """Paired evaluation: ``source_embeddings[i]`` is the positive match of ``target_embeddings[i]``."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and > 0")
    if len(source_embeddings) == 0 or len(source_embeddings) != len(target_embeddings):
        raise ValueError("source and target embeddings must be non-empty and paired")
    s_mod, t_mod = source_embeddings[0].modality, target_embeddings[0].modality
    src = _stack(source_embeddings, s_mod, "source_embeddings")
    tgt = _stack(target_embeddings, t_mod, "target_embeddings")
    if src.shape[1] != tgt.shape[1]:
        raise ValueError("source and target embeddings must share a dimension for cosine evaluation")
    n = src.shape[0]

    def unit(m: np.ndarray) -> np.ndarray:
        nr = np.linalg.norm(m, axis=1, keepdims=True)
        return np.divide(m, nr, out=np.zeros_like(m), where=nr > 0)

    sim = unit(src) @ unit(tgt).T
    pos = float(np.mean(np.diag(sim)))
    neg = float((sim.sum() - np.trace(sim)) / (n * (n - 1))) if n > 1 else 0.0
    logits = sim / temperature
    l_st, l_ts = _log_softmax_diag(logits), _log_softmax_diag(logits.T)
    # rank of the true target for each source (ties resolved pessimistically)
    diag = np.diag(sim)
    ranks = 1 + np.sum(sim > diag[:, None] + 1e-12, axis=1) + np.sum(
        (np.abs(sim - diag[:, None]) <= 1e-12) & ~np.eye(n, dtype=bool), axis=1
    )
    return CrossModalAlignmentReport(
        n_pairs=n, positive_cosine_mean=pos, negative_cosine_mean=neg, margin=pos - neg,
        infonce_loss=(l_st + l_ts) / 2.0, infonce_source_to_target=l_st, infonce_target_to_source=l_ts,
        recall_at_1=float(np.mean(ranks <= 1)), recall_at_5=float(np.mean(ranks <= 5)),
        mrr=float(np.mean(1.0 / ranks)), temperature=float(temperature),
        source_modality=s_mod.value, target_modality=t_mod.value, generated_at_et=now_et_iso(),
    )


# ---------------------------------------------------------------------------
# Spine export
# ---------------------------------------------------------------------------


def export_multimodal_asset(
    item: CrossModalBridge | ExecutableGraph | CrossModalAlignmentReport,
    *,
    donor_provenance: dict[str, Any] | None = None,
    causal_evidence_status: CausalEvidenceStatus | str = CausalEvidenceStatus.behavioral_observed,
    compute_cost_usd: float = 0.0,
    version: str = "1.0.0",
) -> PortableIntelligenceAsset:
    """Export a bridge, executable graph or alignment report as a ``multimodal`` spine asset."""
    if isinstance(item, CrossModalBridge):
        payload = item.to_dict()
        name = f"multimodal:bridge:{item.source_modality.value}->{item.target_modality.value}"
        transfer = max(0.0, min(1.0, item._map.mean_cosine if item._map else 0.0))
        io = ({"embedding": {"modality": item.source_modality.value, "dim": item.source_dim}},
              {"embedding": {"modality": item.target_modality.value, "dim": item.target_dim}})
        pre = [f"source_dim=={item.source_dim}"]
        tier = PortabilityTier.adapted
    elif isinstance(item, ExecutableGraph):
        payload = {**item.to_dict(), "sha256": item.sha256_digest, "acyclic": not item.has_cycle()}
        name = f"multimodal:graph:{item.kind}:{item.sha256_digest[:12]}"
        transfer = 1.0 if payload["acyclic"] else 0.0
        io = ({"initial_state": "dict"}, {"trace": "list", "final_state": "dict"})
        pre = ["acyclic"]
        tier = PortabilityTier.universal
    elif isinstance(item, CrossModalAlignmentReport):
        payload = item.to_dict()
        name = f"multimodal:alignment:{item.source_modality}->{item.target_modality}"
        transfer = max(0.0, min(1.0, item.recall_at_1))
        io = ({"source_embeddings": "list[ModalityEmbedding]"}, {"report": "CrossModalAlignmentReport"})
        pre = []
        tier = PortabilityTier.adapted
    else:
        raise TypeError("unsupported multimodal artefact")
    return build_asset(
        family="multimodal", name=name, payload=payload, version=version, portability=tier,
        causal_evidence_status=causal_evidence_status, transfer_score=transfer,
        compute_cost_usd=compute_cost_usd, donor_provenance=donor_provenance,
        input_schema=io[0], output_schema=io[1], preconditions=pre,
    )


__all__ = [
    "Modality", "MODALITIES", "ModalityEmbedding", "CrossModalBridge", "CycleDetectedError", "GraphNode",
    "GraphEdge", "ExecutionResult", "ExecutableGraph", "convert_diagram_to_executable_graph",
    "convert_ui_tree_to_executable_graph", "CrossModalAlignmentReport", "evaluate_cross_modal_alignment",
    "export_multimodal_asset",
]
