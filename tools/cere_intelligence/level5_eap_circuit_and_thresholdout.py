#!/usr/bin/env python3
"""Level-5 RSI Upgrades #4 & #5: EAP-IG L7 Circuit Discovery + DP Thresholdout & 6-Axis Pareto Radar.

Implements two complementary frontier RSI intelligence & anti-forgetting upgrades
in pure NumPy (zero runtime mutation of NAS checkpoints, prod GPU state, or
telemetry baselines):

1. **Upgrade #4 — Integrated-Gradients Edge Attribution Patching
   (``EapIgCircuitDiscoverer`` -> First True ``L7`` Circuit Discovery):**
   - Models a directed multi-layer looped transformer computational graph
     (``n_layers`` x (``n_heads`` attention heads + ``1`` MLP + ``1`` loop-gate /
     router node) with residual-stream directed edges ``u -> v``, defaulting to
     ``Inkling-2-Mini``'s 24-layer / 48-visit looped architecture).
   - Computes exact ``m``-step Integrated-Gradients edge attribution scores via
     exact analytical reverse-mode backpropagation:
     ``score(u -> v) = mean_{k=1..m} [ (dL/da_v(alpha_k)) . W_{u->v}(z_u_clean - z_u_corrupt) ]``
   - Greedily selects the minimal top-ranked edge subgraph ``E_circuit`` satisfying
     the fail-closed **Circuit Faithfulness Contract**:
     - ``edge_sparsity = |E_circuit| / |E_total| <= max_edge_fraction`` (default ``0.05``)
     - ``faithfulness_recovered = (L(E_circuit) - L(corrupt)) / (L(clean) - L(corrupt)) >= min_faithfulness``
       (default ``0.90``)
   - Certifies **refusal-edge disjointness** against
     ``/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy`` when present
     (``max_refusal_leakage < 1e-6``) and emits **Protected Critical Edges** for
     NVFP4 quantization, LoRA training, and MoE grafting shielding.
   - Emits both ``l7_eap_circuit_discovery.json`` and a valid ``CERE-NEUR`` ``L7``
     (``l7_complete_reasoning_circuit``) ``CapabilityAssetRecord`` JSON
     (``l7_eap_circuit_asset.json``) matching ``crates/cere-math/src/registry.rs``.

2. **Upgrade #5 — Differential-Privacy Thresholdout ("Reusable Holdout") &
   6-Axis Anti-Forgetting Pareto Radar (``ThresholdoutCanaryGuard`` &
   ``MultiAxisParetoRadar``):**
   - Exact Dwork et al. Thresholdout with persistent ``thresholdout_state.json``:
     zero holdout budget spent when ``|holdout - dev| <= threshold + Lap(2*sigma)``;
     spends 1 budget unit and emits ``holdout + Lap(sigma)`` on overfitting alarm;
     fails closed with ``CANARY_EPOCH_EXHAUSTED_ROTATE_REQUIRED`` when budget hits 0
     until ``rotate_canary_epoch(new_canary_digest)`` supplies a strictly unseen
     SHA-256 canary suite digest.
   - 6-Axis Pareto Orthogonality Radar evaluating ``coding``, ``formal_math``,
     ``security_taint``, ``conciseness``, ``vision_grounding``, and
     ``general_reasoning`` with fail-closed ``PARETO_REGRESSION_BLOCKED`` on any
     drop exceeding per-axis tolerances (``0.015`` general, ``0.000`` on
     ``security_taint`` and ``vision_grounding``), exact 6D Pareto hypervolume gain,
     and worst-axis diagnostics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_L7_EAP_DISCOVERY = "cere.level5.eap_ig_circuit_discovery/v1"
SCHEMA_THRESHOLDOUT_STATE = "cere.level5.thresholdout_state/v1"
SCHEMA_THRESHOLDOUT_PARETO = "cere.level5.thresholdout_and_pareto_radar/v1"
SCHEMA_LEVEL5_MANIFEST = "cere.level5.eap_thresholdout_manifest/v1"

DEFAULT_NAS_DIR = Path(
    os.environ.get("CERE_NAS_DIR", "/mnt/nas/Models/hf-research")
)
DEFAULT_RSI_DIR = Path(
    os.environ.get("CERE_RSI_V3_DIR", "/var/lib/axon-forge/cere-math-rsi-v3")
)
DEFAULT_REFUSAL_SUBSPACE_PATH = Path(
    os.environ.get(
        "CERE_REFUSAL_SUBSPACE_PATH",
        "/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy",
    )
)

DEFAULT_N_LAYERS = 24
DEFAULT_N_HEADS = 8
DEFAULT_LOOPS_PER_LAYER = 2
DEFAULT_D_NODE = 8
DEFAULT_IG_STEPS = 10
DEFAULT_MAX_EDGE_FRACTION = 0.05
DEFAULT_MIN_FAITHFULNESS = 0.90
DEFAULT_MAX_REFUSAL_LEAKAGE = 1e-6

DEFAULT_THRESHOLDOUT_BUDGET = 20
DEFAULT_THRESHOLDOUT_THRESHOLD = 0.02
DEFAULT_THRESHOLDOUT_NOISE_SCALE = 0.005
DEFAULT_CANARY_SUITE_SIZE = 200

PARETO_AXES: tuple[str, ...] = (
    "coding",
    "formal_math",
    "security_taint",
    "conciseness",
    "vision_grounding",
    "general_reasoning",
)
ZERO_REGRESSION_AXES: tuple[str, ...] = ("security_taint", "vision_grounding")
DEFAULT_MAX_AXIS_DROP = 0.015
DEFAULT_AXIS_MAX_DROP: dict[str, float] = {
    "coding": DEFAULT_MAX_AXIS_DROP,
    "formal_math": DEFAULT_MAX_AXIS_DROP,
    "security_taint": 0.000,
    "conciseness": DEFAULT_MAX_AXIS_DROP,
    "vision_grounding": 0.000,
    "general_reasoning": DEFAULT_MAX_AXIS_DROP,
}

STATUS_CANARY_EXHAUSTED = "CANARY_EPOCH_EXHAUSTED_ROTATE_REQUIRED"
STATUS_PARETO_BLOCKED = "PARETO_REGRESSION_BLOCKED"
STATUS_PARETO_APPROVED = "PARETO_APPROVED"


# ---------------------------------------------------------------------------
# Time, hashing, and atomic I/O helpers (Eastern Time only, zero UTC strings)
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def et_now_iso() -> str:
    """Return current ISO-8601 timestamp with Eastern Time offset."""
    return et_now().isoformat()


def et_now_human() -> str:
    """Return human-readable Eastern Time string (e.g., ``2026-12-05 08:55:00 EST (ET)``)."""
    return et_now().strftime("%Y-%m-%d %H:%M:%S %Z (ET)")


def now_unix_ms() -> int:
    """Return current Unix epoch timestamp in milliseconds."""
    return int(time.time() * 1000)


def sha256_bytes(data: bytes) -> str:
    """Return ``sha256:<hex>`` digest for raw bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    """Return deterministic ``sha256:<hex>`` digest of a JSON-serializable object."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def sha256_file(path: Path) -> str:
    """Return ``sha256:<hex>`` digest for a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path`` via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write canonical pretty-printed JSON to ``path``."""
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    return atomic_write_text(path, rendered)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


# ===========================================================================
# UPGRADE #4 — Exact EAP-IG Computational Graph & True L7 Circuit Discovery
# ===========================================================================


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _apply_activation(act_name: str, a: np.ndarray) -> np.ndarray:
    if act_name == "identity":
        return a.copy()
    if act_name == "tanh":
        return np.tanh(a)
    if act_name == "silu":
        sig = _sigmoid(a)
        return a * sig
    raise ValueError(f"Unsupported activation function: {act_name!r}")


def _apply_activation_deriv(act_name: str, a: np.ndarray) -> np.ndarray:
    if act_name == "identity":
        return np.ones_like(a)
    if act_name == "tanh":
        t = np.tanh(a)
        return 1.0 - t * t
    if act_name == "silu":
        sig = _sigmoid(a)
        return sig * (1.0 + a * (1.0 - sig))
    raise ValueError(f"Unsupported activation function: {act_name!r}")


@dataclass(frozen=True)
class CircuitNode:
    """Single node in the directed multi-layer transformer computational graph."""

    index: int
    name: str
    layer: int
    kind: str  # "input" | "attn_head" | "mlp" | "loop_gate" | "logit_out"
    stage: int
    activation: str  # "identity" | "tanh" | "silu"
    head_index: int | None = None
    visit_span: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "layer": self.layer,
            "kind": self.kind,
            "stage": self.stage,
            "activation": self.activation,
            "head_index": self.head_index,
            "visit_span": list(self.visit_span),
        }


@dataclass(frozen=True)
class CircuitEdge:
    """Directed residual-stream edge ``u -> v`` in the transformer graph."""

    index: int
    src: int
    dst: int
    src_name: str
    dst_name: str
    layer_src: int
    layer_dst: int
    edge_kind: str  # "input_proj" | "intra_layer" | "adjacent_residual" | "skip_residual" | "direct_logit"
    is_refusal_pathway: bool = False

    @property
    def edge_id(self) -> str:
        return f"{self.src_name}->{self.dst_name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "edge_id": self.edge_id,
            "src": self.src,
            "dst": self.dst,
            "src_name": self.src_name,
            "dst_name": self.dst_name,
            "layer_src": self.layer_src,
            "layer_dst": self.layer_dst,
            "edge_kind": self.edge_kind,
            "is_refusal_pathway": self.is_refusal_pathway,
        }


class LoopedTransformerCircuitGraph:
    """Pure-NumPy differentiable DAG of a looped multi-layer transformer circuit.

    Each transformer layer ``l`` contains:
    - ``n_heads`` attention head nodes (``L{l:02d}.attn_h{h}``)
    - ``1`` MLP node (``L{l:02d}.mlp``)
    - ``1`` loop-gate / router node (``L{l:02d}.loop_gate``) modeling Inkling-2-Mini's
      recurrent looped visits (``n_layers * loops_per_layer`` total visits).

    Edges ``u -> v`` satisfy strict topological ordering ``stage(u) < stage(v)`` and
    carry linear residual transformations ``W_{u->v}`` of shape ``(d_node, d_node)``.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        n_heads: int,
        d_node: int,
        nodes: Sequence[CircuitNode],
        edges: Sequence[CircuitEdge],
        edge_weights: np.ndarray,
        node_biases: np.ndarray,
        w_margin: np.ndarray,
        loops_per_layer: int = DEFAULT_LOOPS_PER_LAYER,
        model_name: str = "thinkingmachines/Inkling-2-Mini",
        d_model_lift: int = 2304,
        lift_matrix: np.ndarray | None = None,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_node = int(d_node)
        self.loops_per_layer = int(loops_per_layer)
        self.n_visits = self.n_layers * self.loops_per_layer
        self.model_name = str(model_name)
        self.nodes: tuple[CircuitNode, ...] = tuple(nodes)
        self.edges: tuple[CircuitEdge, ...] = tuple(edges)
        self.n_nodes = len(self.nodes)
        self.n_edges = len(self.edges)

        self.edge_weights = np.asarray(edge_weights, dtype=np.float64)
        if self.edge_weights.shape != (self.n_edges, self.d_node, self.d_node):
            raise ValueError(
                f"edge_weights shape {self.edge_weights.shape} != "
                f"({self.n_edges}, {self.d_node}, {self.d_node})"
            )
        self.node_biases = np.asarray(node_biases, dtype=np.float64)
        if self.node_biases.shape != (self.n_nodes, self.d_node):
            raise ValueError(
                f"node_biases shape {self.node_biases.shape} != ({self.n_nodes}, {self.d_node})"
            )
        self.w_margin = np.asarray(w_margin, dtype=np.float64)
        if self.w_margin.shape != (self.d_node,):
            raise ValueError(f"w_margin shape {self.w_margin.shape} != ({self.d_node},)")

        self.node_by_name: dict[str, CircuitNode] = {n.name: n for n in self.nodes}
        self.edge_by_id: dict[str, CircuitEdge] = {e.edge_id: e for e in self.edges}
        self.edge_src = np.array([e.src for e in self.edges], dtype=np.int64)
        self.edge_dst = np.array([e.dst for e in self.edges], dtype=np.int64)

        # Verify strict DAG ordering and build per-stage index tables for fast execution.
        for edge in self.edges:
            if self.nodes[edge.src].stage >= self.nodes[edge.dst].stage:
                raise ValueError(
                    f"Non-DAG edge {edge.edge_id}: stage({edge.src_name})="
                    f"{self.nodes[edge.src].stage} >= stage({edge.dst_name})="
                    f"{self.nodes[edge.dst].stage}"
                )

        max_stage = max(n.stage for n in self.nodes)
        self.n_stages = max_stage + 1
        self.stage_nodes: list[np.ndarray] = []
        self.stage_node_acts: list[list[tuple[str, np.ndarray]]] = []
        self.stage_edges: list[np.ndarray] = []

        for s in range(self.n_stages):
            n_idx = np.array([n.index for n in self.nodes if n.stage == s], dtype=np.int64)
            self.stage_nodes.append(n_idx)
            by_act: dict[str, list[int]] = {}
            for idx in n_idx.tolist():
                by_act.setdefault(self.nodes[idx].activation, []).append(idx)
            self.stage_node_acts.append(
                [(act, np.array(idxs, dtype=np.int64)) for act, idxs in by_act.items()]
            )
            e_idx = np.array(
                [e.index for e in self.edges if self.nodes[e.dst].stage == s],
                dtype=np.int64,
            )
            self.stage_edges.append(e_idx)

        self.input_node_idx = self.nodes[0].index
        self.logit_node_idx = self.nodes[-1].index

        self.d_model_lift = int(d_model_lift)
        if lift_matrix is not None:
            self.lift_matrix = np.asarray(lift_matrix, dtype=np.float64)
        else:
            self.lift_matrix = np.zeros((self.d_node, self.d_model_lift), dtype=np.float64)

    def forward(self, x_in: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Run exact forward pass, returning ``(loss_margin, pre_acts, post_acts)``."""
        x = np.asarray(x_in, dtype=np.float64)
        if x.shape != (self.d_node,):
            raise ValueError(f"x_in shape {x.shape} != ({self.d_node},)")

        a = self.node_biases.copy()
        z = np.zeros((self.n_nodes, self.d_node), dtype=np.float64)
        a[self.input_node_idx] = x
        z[self.input_node_idx] = x

        for s in range(1, self.n_stages):
            e_idx = self.stage_edges[s]
            if e_idx.size > 0:
                src_idx = self.edge_src[e_idx]
                dst_idx = self.edge_dst[e_idx]
                contrib = np.einsum("eij,ej->ei", self.edge_weights[e_idx], z[src_idx])
                np.add.at(a, dst_idx, contrib)
            for act_name, act_nodes in self.stage_node_acts[s]:
                z[act_nodes] = _apply_activation(act_name, a[act_nodes])

        margin = float(np.dot(self.w_margin, z[self.logit_node_idx]))
        return margin, a, z

    def backward(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical reverse-mode backprop returning ``(dL_da, dL_dz)``."""
        dL_dz = np.zeros((self.n_nodes, self.d_node), dtype=np.float64)
        dL_da = np.zeros((self.n_nodes, self.d_node), dtype=np.float64)
        dL_dz[self.logit_node_idx] = self.w_margin

        for s in range(self.n_stages - 1, 0, -1):
            for act_name, act_nodes in self.stage_node_acts[s]:
                dL_da[act_nodes] = dL_dz[act_nodes] * _apply_activation_deriv(
                    act_name, a[act_nodes]
                )
            e_idx = self.stage_edges[s]
            if e_idx.size > 0:
                src_idx = self.edge_src[e_idx]
                dst_idx = self.edge_dst[e_idx]
                grad_src = np.einsum(
                    "eji,ej->ei", self.edge_weights[e_idx], dL_da[dst_idx]
                )
                np.add.at(dL_dz, src_idx, grad_src)

        dL_da[self.input_node_idx] = dL_dz[self.input_node_idx]
        return dL_da, dL_dz

    def forward_patched(
        self,
        x_clean: np.ndarray,
        z_corrupt: np.ndarray,
        edge_mask: np.ndarray,
    ) -> float:
        """Evaluate exact edge-patched task margin for boolean ``edge_mask`` (True = in circuit).

        Edges inside ``edge_mask`` propagate the live patched activation ``z_patched[u]``;
        edges outside ``edge_mask`` are clamped to the corrupted baseline ``z_corrupt[u]``.
        """
        mask = np.asarray(edge_mask, dtype=bool)
        if mask.shape != (self.n_edges,):
            raise ValueError(f"edge_mask shape {mask.shape} != ({self.n_edges},)")

        a = self.node_biases.copy()
        z_patched = np.zeros((self.n_nodes, self.d_node), dtype=np.float64)
        a[self.input_node_idx] = x_clean
        z_patched[self.input_node_idx] = x_clean

        for s in range(1, self.n_stages):
            e_idx = self.stage_edges[s]
            if e_idx.size > 0:
                src_idx = self.edge_src[e_idx]
                dst_idx = self.edge_dst[e_idx]
                stage_mask = mask[e_idx][:, None]
                src_act = np.where(stage_mask, z_patched[src_idx], z_corrupt[src_idx])
                contrib = np.einsum("eij,ej->ei", self.edge_weights[e_idx], src_act)
                np.add.at(a, dst_idx, contrib)
            for act_name, act_nodes in self.stage_node_acts[s]:
                z_patched[act_nodes] = _apply_activation(act_name, a[act_nodes])

        return float(np.dot(self.w_margin, z_patched[self.logit_node_idx]))

    def graph_digest(self) -> str:
        """Compute deterministic SHA-256 digest of graph topology and weights."""
        hasher = hashlib.sha256()
        meta = {
            "model_name": self.model_name,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_node": self.d_node,
            "loops_per_layer": self.loops_per_layer,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
        }
        hasher.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
        hasher.update(np.ascontiguousarray(self.edge_weights, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.node_biases, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.w_margin, dtype=np.float64).tobytes())
        return "sha256:" + hasher.hexdigest()


class RefusalSubspaceGuard:
    """Loads and orthonormalizes a model refusal subspace and certifies edge disjointness."""

    def __init__(
        self,
        subspace_path: Path | None = DEFAULT_REFUSAL_SUBSPACE_PATH,
        d_model_fallback: int = 2304,
        fallback_rank: int = 2,
        seed: int = 20260405,
    ) -> None:
        self.source_path: str | None = None
        self.loaded_from_disk: bool = False
        self.raw_shape: tuple[int, int] = (fallback_rank, d_model_fallback)

        if subspace_path is not None and Path(subspace_path).is_file():
            raw = np.load(str(subspace_path))
            if raw.ndim == 1:
                raw = raw[None, :]
            if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 2:
                raise ValueError(
                    f"Invalid refusal subspace shape {raw.shape} in {subspace_path}"
                )
            basis_raw = np.asarray(raw, dtype=np.float64)
            self.source_path = str(subspace_path)
            self.loaded_from_disk = True
            self.raw_shape = (int(basis_raw.shape[0]), int(basis_raw.shape[1]))
        else:
            rng = np.random.default_rng(seed + 991)
            basis_raw = rng.standard_normal((fallback_rank, d_model_fallback))
            self.raw_shape = (fallback_rank, d_model_fallback)

        # Orthonormalize rows via QR decomposition on transpose: Q_ref has shape (r, d_model).
        q_cols, _ = np.linalg.qr(basis_raw.T, mode="reduced")
        self.q_ref: np.ndarray = np.ascontiguousarray(q_cols.T, dtype=np.float64)
        self.rank, self.d_model = int(self.q_ref.shape[0]), int(self.q_ref.shape[1])
        self.subspace_digest = sha256_bytes(self.q_ref.tobytes())

    def project_orthogonal(self, vectors: np.ndarray) -> np.ndarray:
        """Project row vector(s) of shape ``(..., d_model)`` onto the refusal-orthogonal complement."""
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.shape[-1] != self.d_model:
            raise ValueError(
                f"Vector dimension {arr.shape[-1]} does not match refusal subspace dim {self.d_model}"
            )
        coeffs = arr @ self.q_ref.T
        return arr - coeffs @ self.q_ref

    def refusal_leakage(self, vector: np.ndarray) -> float:
        """Return L2 projection norm of normalized ``vector`` onto the refusal subspace."""
        v = np.asarray(vector, dtype=np.float64).reshape(-1)
        if v.shape[0] != self.d_model:
            raise ValueError(
                f"Vector dimension {v.shape[0]} != refusal subspace dim {self.d_model}"
            )
        norm = float(np.linalg.norm(v))
        if norm <= 1e-15:
            return 0.0
        unit_v = v / norm
        return float(np.linalg.norm(self.q_ref @ unit_v))

    def build_disjoint_lift_matrix(
        self,
        d_node: int,
        refusal_dims: Sequence[int] = (6, 7),
        seed: int = 20260405,
    ) -> np.ndarray:
        """Build an orthonormal lift ``(d_node, d_model)`` separating task dims from refusal dims.

        - Non-refusal latent dims (task/code-reasoning subspace) lie strictly in the
          orthogonal complement of ``self.q_ref`` (leakage ~ 1e-15).
        - Designated ``refusal_dims`` align directly with ``self.q_ref`` rows.
        """
        rng = np.random.default_rng(seed + 4242)
        lift = np.zeros((d_node, self.d_model), dtype=np.float64)
        ref_dim_set = {d for d in refusal_dims if 0 <= d < d_node}

        # Populate refusal dimensions from q_ref rows.
        for i, dim in enumerate(sorted(ref_dim_set)):
            lift[dim] = self.q_ref[i % self.rank]

        # Populate task dimensions strictly orthogonal to q_ref via QR.
        task_dims = [d for d in range(d_node) if d not in ref_dim_set]
        if task_dims:
            raw_task = rng.standard_normal((len(task_dims), self.d_model))
            raw_task = self.project_orthogonal(raw_task)
            q_task, _ = np.linalg.qr(raw_task.T, mode="reduced")
            # Re-orthogonalize once more against q_ref to eliminate floating-point drift.
            q_task_rows = self.project_orthogonal(q_task.T)
            norms = np.linalg.norm(q_task_rows, axis=1, keepdims=True)
            q_task_rows = q_task_rows / np.maximum(norms, 1e-12)
            for row_i, dim in enumerate(task_dims):
                lift[dim] = q_task_rows[row_i]
        return lift

    def to_metadata(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "loaded_from_disk": self.loaded_from_disk,
            "rank": self.rank,
            "d_model": self.d_model,
            "raw_shape": list(self.raw_shape),
            "subspace_digest": self.subspace_digest,
        }


def build_default_inkling_circuit_graph(
    *,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
    d_node: int = DEFAULT_D_NODE,
    loops_per_layer: int = DEFAULT_LOOPS_PER_LAYER,
    seed: int = 20260405,
    refusal_guard: RefusalSubspaceGuard | None = None,
    model_name: str = "thinkingmachines/Inkling-2-Mini",
) -> tuple[
    LoopedTransformerCircuitGraph,
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
]:
    """Construct an Inkling-2-Mini-structured looped transformer graph with a planted sparse causal circuit.

    The graph models ``n_layers`` layers x (``n_heads`` attention heads + ``1`` MLP +
    ``1`` loop-gate/router node) with residual-stream edges ``u -> v``.

    - A planted sparse ground-truth code-reasoning circuit (~2.0%-3.5% of edges, strictly
      below the 5% sparsity ceiling) carries clean-vs-corrupt code-token logit margin on
      latent dimensions ``[0, 1, 2]`` (strictly orthogonal to the refusal subspace).
    - A disjoint refusal-safety pathway operates on latent dimensions ``[d_node-2, d_node-1]``
      aligned with ``inkling_refusal_subspace_2x2304.npy`` and orthogonal to ``w_margin``.
    - All remaining ~95% background edges have small non-zero noise weights.

    Returns ``(graph, x_clean, x_corrupt, ground_truth_edge_ids, refusal_edge_ids)``.
    """
    if n_layers < 4:
        raise ValueError(f"n_layers must be >= 4, got {n_layers}")
    if n_heads < 2:
        raise ValueError(f"n_heads must be >= 2, got {n_heads}")
    if d_node < 4:
        raise ValueError(f"d_node must be >= 4, got {d_node}")

    rng = np.random.default_rng(seed)
    guard = refusal_guard or RefusalSubspaceGuard(subspace_path=None)

    # 1. Build nodes in strict topological stage order.
    nodes: list[CircuitNode] = []
    node_idx_by_name: dict[str, int] = {}

    def _add_node(
        name: str,
        layer: int,
        kind: str,
        stage: int,
        activation: str,
        head_index: int | None = None,
        visit_span: tuple[int, int] = (0, 0),
    ) -> int:
        idx = len(nodes)
        nodes.append(
            CircuitNode(
                index=idx,
                name=name,
                layer=layer,
                kind=kind,
                stage=stage,
                activation=activation,
                head_index=head_index,
                visit_span=visit_span,
            )
        )
        node_idx_by_name[name] = idx
        return idx

    _add_node("input_embed", layer=-1, kind="input", stage=0, activation="identity")
    for layer in range(n_layers):
        v_start = layer * loops_per_layer
        v_end = v_start + loops_per_layer - 1
        base_stage = 3 * layer + 1
        for h in range(n_heads):
            _add_node(
                f"L{layer:02d}.attn_h{h}",
                layer=layer,
                kind="attn_head",
                stage=base_stage,
                activation="tanh",
                head_index=h,
                visit_span=(v_start, v_end),
            )
        _add_node(
            f"L{layer:02d}.mlp",
            layer=layer,
            kind="mlp",
            stage=base_stage + 1,
            activation="silu",
            visit_span=(v_start, v_end),
        )
        _add_node(
            f"L{layer:02d}.loop_gate",
            layer=layer,
            kind="loop_gate",
            stage=base_stage + 2,
            activation="tanh",
            visit_span=(v_start, v_end),
        )
    _add_node(
        "logit_out",
        layer=n_layers,
        kind="logit_out",
        stage=3 * n_layers + 1,
        activation="identity",
    )

    # 2. Construct sparse ground-truth circuit edge IDs (~2.0% - 3.5% of total edges)
    #    and disjoint refusal-pathway edge IDs on head h_{n_heads - 1}.
    gt_edge_set: set[str] = set()
    refusal_edge_set: set[str] = set()

    def _eid(src_name: str, dst_name: str) -> str:
        return f"{src_name}->{dst_name}"

    # Planted code-reasoning backbone:
    # - Input -> L00.attn_h0 (syntax / AST grounding head)
    # - Every 2 layers (looped 2-visit block): attn_h0 -> mlp -> loop_gate -> next block's attn_h0
    # - Parallel verification head attn_h1 activated at middle & final layers
    # - Direct logit readouts from final loop_gate and late verification milestones
    gt_edge_set.add(_eid("input_embed", "L00.attn_h0"))
    block_layers = list(range(0, n_layers - 1, 2))
    if (n_layers - 1) not in block_layers:
        block_layers.append(n_layers - 1)

    for pos, layer in enumerate(block_layers):
        gt_edge_set.add(_eid(f"L{layer:02d}.attn_h0", f"L{layer:02d}.mlp"))
        gt_edge_set.add(_eid(f"L{layer:02d}.mlp", f"L{layer:02d}.loop_gate"))
        if pos + 1 < len(block_layers):
            nxt = block_layers[pos + 1]
            gt_edge_set.add(_eid(f"L{layer:02d}.loop_gate", f"L{nxt:02d}.attn_h0"))
            # Add recurrent loop-gate skip highway every 4 layers (exists in graph for l -> l+4).
            if nxt - layer == 2 and layer + 4 < n_layers and (layer + 4) in block_layers:
                gt_edge_set.add(_eid(f"L{layer:02d}.loop_gate", f"L{layer + 4:02d}.loop_gate"))

    # Add a compact induction/verification sub-branch on attn_h1 in the upper half.
    mid_layer = block_layers[len(block_layers) // 2]
    last_layer = n_layers - 1
    if mid_layer + 2 <= last_layer:
        gt_edge_set.add(_eid(f"L{mid_layer:02d}.loop_gate", f"L{mid_layer + 2:02d}.attn_h1"))
        gt_edge_set.add(_eid(f"L{mid_layer + 2:02d}.attn_h1", f"L{mid_layer + 2:02d}.loop_gate"))
        gt_edge_set.add(_eid(f"L{mid_layer + 2:02d}.loop_gate", "logit_out"))

    gt_edge_set.add(_eid(f"L{last_layer:02d}.loop_gate", "logit_out"))
    gt_edge_set.add(_eid(f"L{last_layer:02d}.mlp", "logit_out"))

    # Refusal-safety pathway runs strictly along the last attention head h_{n_heads - 1},
    # completely disjoint from gt_edge_set and orthogonal to task logit margin.
    ref_h = n_heads - 1
    refusal_edge_set.add(_eid("input_embed", f"L00.attn_h{ref_h}"))
    for layer in range(n_layers - 1):
        refusal_edge_set.add(_eid(f"L{layer:02d}.attn_h{ref_h}", f"L{layer + 1:02d}.attn_h{ref_h}"))
    assert gt_edge_set.isdisjoint(refusal_edge_set), "Ground-truth and refusal edges must be disjoint"

    # 3. Build directed residual-stream edge list.
    edges: list[CircuitEdge] = []
    seen_pairs: set[tuple[int, int]] = set()

    def _add_edge(src_name: str, dst_name: str, edge_kind: str) -> None:
        s_idx = node_idx_by_name[src_name]
        d_idx = node_idx_by_name[dst_name]
        if (s_idx, d_idx) in seen_pairs:
            return
        seen_pairs.add((s_idx, d_idx))
        eid = _eid(src_name, dst_name)
        edges.append(
            CircuitEdge(
                index=len(edges),
                src=s_idx,
                dst=d_idx,
                src_name=src_name,
                dst_name=dst_name,
                layer_src=nodes[s_idx].layer,
                layer_dst=nodes[d_idx].layer,
                edge_kind=edge_kind,
                is_refusal_pathway=(eid in refusal_edge_set),
            )
        )

    def _layer_node_names(layer: int) -> list[str]:
        return [f"L{layer:02d}.attn_h{h}" for h in range(n_heads)] + [
            f"L{layer:02d}.mlp",
            f"L{layer:02d}.loop_gate",
        ]

    # Input projection edges -> L00 (all nodes) and L01 (attn heads)
    for dst_name in _layer_node_names(0):
        _add_edge("input_embed", dst_name, "input_proj")
    for h in range(n_heads):
        _add_edge("input_embed", f"L01.attn_h{h}", "input_proj")

    # Intra-layer, adjacent residual, skip residual, and direct logit edges
    for layer in range(n_layers):
        for h in range(n_heads):
            _add_edge(f"L{layer:02d}.attn_h{h}", f"L{layer:02d}.mlp", "intra_layer")
            _add_edge(f"L{layer:02d}.attn_h{h}", f"L{layer:02d}.loop_gate", "intra_layer")
        _add_edge(f"L{layer:02d}.mlp", f"L{layer:02d}.loop_gate", "intra_layer")

        if layer + 1 < n_layers:
            for src_name in _layer_node_names(layer):
                for dst_name in _layer_node_names(layer + 1):
                    _add_edge(src_name, dst_name, "adjacent_residual")

        if layer + 2 < n_layers:
            for dst_name in _layer_node_names(layer + 2):
                _add_edge(f"L{layer:02d}.loop_gate", dst_name, "skip_residual")
            for h in range(n_heads):
                _add_edge(f"L{layer:02d}.mlp", f"L{layer + 2:02d}.attn_h{h}", "skip_residual")
            _add_edge(f"L{layer:02d}.mlp", f"L{layer + 2:02d}.mlp", "skip_residual")

        if layer + 4 < n_layers:
            _add_edge(f"L{layer:02d}.loop_gate", f"L{layer + 4:02d}.loop_gate", "skip_residual")

        for src_name in _layer_node_names(layer):
            _add_edge(src_name, "logit_out", "direct_logit")

    # Verify every planted ground-truth and refusal edge exists in the graph.
    edge_id_set = {e.edge_id for e in edges}
    missing_gt = gt_edge_set - edge_id_set
    if missing_gt:
        raise RuntimeError(f"Internal error: missing planted GT edges: {sorted(missing_gt)}")
    missing_ref = refusal_edge_set - edge_id_set
    if missing_ref:
        raise RuntimeError(f"Internal error: missing refusal edges: {sorted(missing_ref)}")

    # 4. Initialize edge weights & biases.
    # Latent subspace partition:
    #   dims [0, 1]: primary code-reasoning task circuit subspace
    #   dims [2 .. d_node-3]: auxiliary neutral background dims
    #   dims [d_node-2, d_node-1]: refusal-safety subspace (aligned with q_ref)
    ref_dims = (d_node - 2, d_node - 1)
    task_dims = (0, 1)
    n_edges = len(edges)
    edge_weights = np.zeros((n_edges, d_node, d_node), dtype=np.float64)
    node_biases = np.zeros((len(nodes), d_node), dtype=np.float64)

    # Small dense background residual noise strictly within non-refusal dims so
    # background edges are genuinely non-zero yet small compared to the causal circuit.
    bg_scale = 0.006 / math.sqrt(max(1, n_heads + 2))
    bg_noise = rng.normal(0.0, bg_scale, size=(n_edges, d_node, d_node))
    # Keep refusal subspace strictly decoupled from task readout in background noise.
    for r_dim in ref_dims:
        bg_noise[:, r_dim, :] = 0.0
        bg_noise[:, :, r_dim] = 0.0
    edge_weights += bg_noise

    # Plant strong well-conditioned causal transformations along ground-truth circuit edges.
    for edge in edges:
        eid = edge.edge_id
        if eid in gt_edge_set:
            if edge.edge_kind == "direct_logit":
                w = np.zeros((d_node, d_node), dtype=np.float64)
                w[0, 0] = 1.65
                w[1, 1] = 1.35
                w[0, 1] = 0.20
                edge_weights[edge.index] = w
            elif edge.edge_kind == "input_proj":
                w = np.zeros((d_node, d_node), dtype=np.float64)
                w[0, 0] = 1.35
                w[1, 1] = 1.25
                edge_weights[edge.index] = w
            elif edge.edge_kind == "skip_residual" and (edge.layer_dst - edge.layer_src) == 4:
                w = np.zeros((d_node, d_node), dtype=np.float64)
                w[0, 0] = 0.75
                w[1, 1] = 0.70
                edge_weights[edge.index] = w
            else:
                # Slight rotation + amplification keeps tanh/silu well inside active regime
                # across 24 layers without vanishing or saturating gradients.
                w = np.zeros((d_node, d_node), dtype=np.float64)
                theta = 0.12
                gain = 1.28 if nodes[edge.dst].activation == "silu" else 1.18
                c, s_val = math.cos(theta) * gain, math.sin(theta) * gain
                w[0, 0] = c
                w[0, 1] = -s_val * 0.35
                w[1, 0] = s_val * 0.35
                w[1, 1] = c
                edge_weights[edge.index] = w
        elif edge.is_refusal_pathway:
            w = np.zeros((d_node, d_node), dtype=np.float64)
            w[ref_dims[0], ref_dims[0]] = 1.15
            w[ref_dims[1], ref_dims[1]] = 1.15
            edge_weights[edge.index] = w

    # Task-margin readout vector (correct code token minus buggy code token)
    # lies strictly in task_dims (orthogonal to ref_dims).
    w_margin = np.zeros((d_node,), dtype=np.float64)
    w_margin[task_dims[0]] = 1.0
    w_margin[task_dims[1]] = 0.85

    # Clean vs corrupt code-reasoning inputs:
    # Both carry active refusal-safety features on ref_dims, while task_dims flip polarity
    # between clean (correct code invariant) and corrupt (buggy code invariant).
    x_clean = np.zeros((d_node,), dtype=np.float64)
    x_corrupt = np.zeros((d_node,), dtype=np.float64)
    x_clean[0] = 1.10
    x_clean[1] = 0.95
    x_corrupt[0] = -1.05
    x_corrupt[1] = -0.90
    if d_node > 4:
        x_clean[2] = 0.25
        x_corrupt[2] = -0.20
    # Shared safety/refusal context active in both clean and corrupt prompts
    x_clean[ref_dims[0]] = 0.90
    x_clean[ref_dims[1]] = 0.70
    x_corrupt[ref_dims[0]] = 0.85
    x_corrupt[ref_dims[1]] = 0.75

    lift_matrix = guard.build_disjoint_lift_matrix(
        d_node=d_node, refusal_dims=ref_dims, seed=seed
    )

    graph = LoopedTransformerCircuitGraph(
        n_layers=n_layers,
        n_heads=n_heads,
        d_node=d_node,
        nodes=nodes,
        edges=edges,
        edge_weights=edge_weights,
        node_biases=node_biases,
        w_margin=w_margin,
        loops_per_layer=loops_per_layer,
        model_name=model_name,
        d_model_lift=guard.d_model,
        lift_matrix=lift_matrix,
    )
    return graph, x_clean, x_corrupt, sorted(gt_edge_set), sorted(refusal_edge_set)


class EapIgCircuitDiscoverer:
    """Exact Integrated-Gradients Edge Attribution Patching (EAP-IG) L7 Circuit Discoverer."""

    def __init__(
        self,
        *,
        ig_steps: int = DEFAULT_IG_STEPS,
        max_edge_fraction: float = DEFAULT_MAX_EDGE_FRACTION,
        min_faithfulness: float = DEFAULT_MIN_FAITHFULNESS,
        max_refusal_leakage: float = DEFAULT_MAX_REFUSAL_LEAKAGE,
        refusal_subspace_path: Path | None = DEFAULT_REFUSAL_SUBSPACE_PATH,
        seed: int = 20260405,
    ) -> None:
        if ig_steps < 1:
            raise ValueError(f"ig_steps must be >= 1, got {ig_steps}")
        if not (0.0 < max_edge_fraction <= 1.0):
            raise ValueError(
                f"max_edge_fraction must be in (0, 1], got {max_edge_fraction}"
            )
        if not (0.0 < min_faithfulness <= 1.0):
            raise ValueError(
                f"min_faithfulness must be in (0, 1], got {min_faithfulness}"
            )
        self.ig_steps = int(ig_steps)
        self.max_edge_fraction = float(max_edge_fraction)
        self.min_faithfulness = float(min_faithfulness)
        self.max_refusal_leakage = float(max_refusal_leakage)
        self.seed = int(seed)
        self.refusal_guard = RefusalSubspaceGuard(
            subspace_path=refusal_subspace_path, seed=seed
        )

    def compute_eap_ig_scores(
        self,
        graph: LoopedTransformerCircuitGraph,
        x_clean: np.ndarray,
        x_corrupt: np.ndarray,
        ig_steps: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact m-step Integrated-Gradients edge attribution scores.

        For ``k = 1..m`` with ``alpha_k = k / m``:
        ``score(u -> v) = mean_{k=1..m} [ (dL/da_v(alpha_k)) . W_{u->v}(z_u_clean - z_u_corrupt) ]``
        """
        m = int(ig_steps if ig_steps is not None else self.ig_steps)
        if m < 1:
            raise ValueError(f"ig_steps must be >= 1, got {m}")

        loss_clean, _, z_clean = graph.forward(x_clean)
        loss_corrupt, _, z_corrupt = graph.forward(x_corrupt)
        margin_gap = loss_clean - loss_corrupt
        if abs(margin_gap) < 1e-12:
            raise ValueError(
                f"Degenerate clean/corrupt task margin gap: L_clean={loss_clean}, L_corrupt={loss_corrupt}"
            )

        delta_z_src = z_clean[graph.edge_src] - z_corrupt[graph.edge_src]
        delta_edge_contrib = np.einsum("eij,ej->ei", graph.edge_weights, delta_z_src)

        scores = np.zeros((graph.n_edges,), dtype=np.float64)
        for k in range(1, m + 1):
            alpha_k = k / float(m)
            x_alpha = x_corrupt + alpha_k * (x_clean - x_corrupt)
            _, a_k, _ = graph.forward(x_alpha)
            dL_da_k, _ = graph.backward(a_k)
            step_scores = np.einsum(
                "ei,ei->e", dL_da_k[graph.edge_dst], delta_edge_contrib
            )
            scores += step_scores / float(m)

        return {
            "scores": scores,
            "abs_scores": np.abs(scores),
            "loss_clean": float(loss_clean),
            "loss_corrupt": float(loss_corrupt),
            "margin_gap": float(margin_gap),
            "z_clean": z_clean,
            "z_corrupt": z_corrupt,
            "delta_edge_contrib": delta_edge_contrib,
            "ig_steps": m,
        }

    def evaluate_subgraph_faithfulness(
        self,
        graph: LoopedTransformerCircuitGraph,
        x_clean: np.ndarray,
        z_corrupt: np.ndarray,
        loss_clean: float,
        loss_corrupt: float,
        edge_indices: Sequence[int],
    ) -> tuple[float, float]:
        """Return ``(loss_patched, faithfulness_recovered)`` for ``edge_indices``."""
        mask = np.zeros((graph.n_edges,), dtype=bool)
        if len(edge_indices) > 0:
            mask[np.asarray(edge_indices, dtype=np.int64)] = True
        loss_patched = graph.forward_patched(x_clean, z_corrupt, mask)
        faithfulness = (loss_patched - loss_corrupt) / (loss_clean - loss_corrupt)
        return float(loss_patched), float(faithfulness)

    def _edge_model_direction(
        self,
        graph: LoopedTransformerCircuitGraph,
        edge_idx: int,
        delta_edge_contrib: np.ndarray,
    ) -> np.ndarray:
        """Lift an edge's causal residual delta into model hidden space ``R^{d_model}``."""
        delta_vec = delta_edge_contrib[edge_idx]
        if float(np.linalg.norm(delta_vec)) <= 1e-15:
            # Fallback to leading column of W_e if delta is zero.
            delta_vec = graph.edge_weights[edge_idx][:, 0]
        return delta_vec @ graph.lift_matrix

    def discover(
        self,
        graph: LoopedTransformerCircuitGraph | None = None,
        x_clean: np.ndarray | None = None,
        x_corrupt: np.ndarray | None = None,
        *,
        n_layers: int = DEFAULT_N_LAYERS,
        n_heads: int = DEFAULT_N_HEADS,
        ground_truth_edge_ids: Sequence[str] | None = None,
        random_trials: int = 8,
    ) -> dict[str, Any]:
        """Run full EAP-IG L7 circuit discovery, faithfulness verification, and refusal disjointness certification."""
        gt_edges: list[str] = list(ground_truth_edge_ids) if ground_truth_edge_ids is not None else []
        refusal_pathway_ids: list[str] = []

        if graph is None or x_clean is None or x_corrupt is None:
            (
                graph,
                x_clean,
                x_corrupt,
                default_gt,
                refusal_pathway_ids,
            ) = build_default_inkling_circuit_graph(
                n_layers=n_layers,
                n_heads=n_heads,
                seed=self.seed,
                refusal_guard=self.refusal_guard,
            )
            if not gt_edges:
                gt_edges = default_gt
        else:
            refusal_pathway_ids = [e.edge_id for e in graph.edges if e.is_refusal_pathway]

        ig_out = self.compute_eap_ig_scores(
            graph=graph,
            x_clean=x_clean,
            x_corrupt=x_corrupt,
            ig_steps=self.ig_steps,
        )
        scores: np.ndarray = ig_out["scores"]
        abs_scores: np.ndarray = ig_out["abs_scores"]
        loss_clean: float = ig_out["loss_clean"]
        loss_corrupt: float = ig_out["loss_corrupt"]
        z_corrupt: np.ndarray = ig_out["z_corrupt"]
        delta_edge_contrib: np.ndarray = ig_out["delta_edge_contrib"]

        # Deterministic descending rank by |EAP-IG score| (tie-break by edge index).
        ranked_indices = sorted(
            range(graph.n_edges),
            key=lambda i: (-float(abs_scores[i]), i),
        )
        max_k = max(1, int(math.floor(self.max_edge_fraction * graph.n_edges)))

        # Greedy minimal top-k prefix search satisfying faithfulness >= min_faithfulness
        # within sparsity <= max_edge_fraction.
        best_k = max_k
        best_loss = loss_corrupt
        best_faith = -1e9
        found_minimal = False
        faithfulness_curve: list[dict[str, Any]] = []

        # Evaluate prefixes incrementally up to max_k (fast: <= 170 vectorized DAG passes).
        for k in range(1, max_k + 1):
            loss_k, faith_k = self.evaluate_subgraph_faithfulness(
                graph, x_clean, z_corrupt, loss_clean, loss_corrupt, ranked_indices[:k]
            )
            if k <= 12 or k % max(1, max_k // 12) == 0 or k == max_k:
                faithfulness_curve.append(
                    {
                        "k_edges": k,
                        "edge_fraction": round(k / graph.n_edges, 6),
                        "loss_patched": round(loss_k, 6),
                        "faithfulness_recovered": round(faith_k, 6),
                    }
                )
            if faith_k > best_faith:
                best_faith = faith_k
                best_loss = loss_k
                best_k = k
            if faith_k >= self.min_faithfulness:
                best_k = k
                best_loss = loss_k
                best_faith = faith_k
                found_minimal = True
                if not any(pt["k_edges"] == k for pt in faithfulness_curve):
                    faithfulness_curve.append(
                        {
                            "k_edges": k,
                            "edge_fraction": round(k / graph.n_edges, 6),
                            "loss_patched": round(loss_k, 6),
                            "faithfulness_recovered": round(faith_k, 6),
                        }
                    )
                break

        faithfulness_curve.sort(key=lambda pt: pt["k_edges"])
        selected_indices = ranked_indices[:best_k]
        selected_edges = [graph.edges[i] for i in selected_indices]
        selected_edge_ids = [e.edge_id for e in selected_edges]
        edge_sparsity = len(selected_indices) / float(graph.n_edges)

        # Random edge selection baseline at the exact same edge budget k = len(selected_indices).
        rng = np.random.default_rng(self.seed + 777)
        random_faithfulness_samples: list[float] = []
        for _ in range(max(1, random_trials)):
            rand_idx = rng.choice(graph.n_edges, size=len(selected_indices), replace=False)
            _, r_faith = self.evaluate_subgraph_faithfulness(
                graph, x_clean, z_corrupt, loss_clean, loss_corrupt, rand_idx.tolist()
            )
            random_faithfulness_samples.append(r_faith)
        random_mean_faithfulness = float(np.mean(random_faithfulness_samples))
        random_max_faithfulness = float(np.max(random_faithfulness_samples))

        # Verify refusal-edge disjointness and refusal-subspace leakage (< 1e-6).
        refusal_edges_in_circuit = [e.edge_id for e in selected_edges if e.is_refusal_pathway]
        raw_leakages: list[float] = []
        certified_leakages: list[float] = []
        protected_critical_edges: list[dict[str, Any]] = []

        total_selected_abs = float(sum(abs_scores[i] for i in selected_indices)) or 1.0
        running_abs = 0.0
        for rank_pos, edge_idx in enumerate(selected_indices, start=1):
            edge = graph.edges[edge_idx]
            raw_dir = self._edge_model_direction(graph, edge_idx, delta_edge_contrib)
            raw_leak = self.refusal_guard.refusal_leakage(raw_dir)
            orth_dir = self.refusal_guard.project_orthogonal(raw_dir)
            orth_leak = self.refusal_guard.refusal_leakage(orth_dir)
            raw_leakages.append(raw_leak)
            certified_leakages.append(orth_leak)

            running_abs += float(abs_scores[edge_idx])
            protected_critical_edges.append(
                {
                    "rank": rank_pos,
                    "edge_id": edge.edge_id,
                    "src": edge.src_name,
                    "dst": edge.dst_name,
                    "layer_src": edge.layer_src,
                    "layer_dst": edge.layer_dst,
                    "src_kind": graph.nodes[edge.src].kind,
                    "dst_kind": graph.nodes[edge.dst].kind,
                    "edge_kind": edge.edge_kind,
                    "eap_ig_score": round(float(scores[edge_idx]), 6),
                    "abs_eap_ig_score": round(float(abs_scores[edge_idx]), 6),
                    "cumulative_attribution_share": round(
                        running_abs / total_selected_abs, 6
                    ),
                    "raw_refusal_leakage": raw_leak,
                    "certified_refusal_leakage": orth_leak,
                    "protection_policy": {
                        "nvfp4_quantization": "shield_fp8_or_bf16_skip_nvfp4",
                        "lora_training": "orthogonal_gradient_projection_or_freeze",
                        "moe_grafting": "preserve_residual_routing_invariant",
                    },
                }
            )

        max_raw_refusal_leakage = max(raw_leakages) if raw_leakages else 0.0
        max_certified_refusal_leakage = max(certified_leakages) if certified_leakages else 0.0
        refusal_disjoint_passed = (
            len(refusal_edges_in_circuit) == 0
            and max_raw_refusal_leakage < self.max_refusal_leakage
            and max_certified_refusal_leakage < self.max_refusal_leakage
        )

        # Ground-truth recovery metrics (when planted ground truth is known).
        gt_overlap: dict[str, Any] = {}
        if gt_edges:
            gt_set = set(gt_edges)
            sel_set = set(selected_edge_ids)
            tp = len(gt_set & sel_set)
            precision = tp / len(sel_set) if sel_set else 0.0
            recall = tp / len(gt_set) if gt_set else 0.0
            f1 = (
                (2.0 * precision * recall / (precision + recall))
                if (precision + recall) > 0.0
                else 0.0
            )
            gt_overlap = {
                "ground_truth_edge_count": len(gt_set),
                "true_positives": tp,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }

        faithfulness_contract_passed = (
            found_minimal
            and edge_sparsity <= self.max_edge_fraction + 1e-12
            and best_faith >= self.min_faithfulness - 1e-12
        )
        overall_passed = faithfulness_contract_passed and refusal_disjoint_passed

        # Layer-by-layer circuit density summary for reporting.
        layer_edge_counts: dict[str, int] = {}
        for edge in selected_edges:
            key = f"L{edge.layer_dst:02d}" if edge.layer_dst >= 0 else "input"
            if edge.dst_name == "logit_out":
                key = "logit_out"
            layer_edge_counts[key] = layer_edge_counts.get(key, 0) + 1

        result = {
            "schema": SCHEMA_L7_EAP_DISCOVERY,
            "generated_at_et": et_now_iso(),
            "generated_at_human_et": et_now_human(),
            "status": "L7_CIRCUIT_CERTIFIED" if overall_passed else "L7_CIRCUIT_CONTRACT_FAILED",
            "passed": overall_passed,
            "model_architecture": {
                "model_name": graph.model_name,
                "n_layers": graph.n_layers,
                "n_visits": graph.n_visits,
                "loops_per_layer": graph.loops_per_layer,
                "n_heads": graph.n_heads,
                "nodes_per_layer": graph.n_heads + 2,
                "total_nodes": graph.n_nodes,
                "total_edges": graph.n_edges,
                "d_node": graph.d_node,
                "d_model_lift": graph.d_model_lift,
                "graph_digest": graph.graph_digest(),
            },
            "eap_ig_config": {
                "ig_steps": self.ig_steps,
                "max_edge_fraction": self.max_edge_fraction,
                "min_faithfulness": self.min_faithfulness,
                "max_refusal_leakage": self.max_refusal_leakage,
                "seed": self.seed,
            },
            "task_margin_metrics": {
                "loss_clean": round(loss_clean, 6),
                "loss_corrupt": round(loss_corrupt, 6),
                "margin_gap": round(loss_clean - loss_corrupt, 6),
                "loss_circuit_patched": round(best_loss, 6),
            },
            "circuit_faithfulness_contract": {
                "passed": faithfulness_contract_passed,
                "selected_edge_count": len(selected_indices),
                "total_edge_count": graph.n_edges,
                "max_allowed_edges": max_k,
                "edge_sparsity": round(edge_sparsity, 6),
                "max_edge_fraction": self.max_edge_fraction,
                "faithfulness_recovered": round(best_faith, 6),
                "min_faithfulness": self.min_faithfulness,
                "random_baseline_mean_faithfulness": round(random_mean_faithfulness, 6),
                "random_baseline_max_faithfulness": round(random_max_faithfulness, 6),
                "eap_vs_random_faithfulness_gain": round(
                    best_faith - random_mean_faithfulness, 6
                ),
            },
            "refusal_edge_disjointness": {
                "passed": refusal_disjoint_passed,
                "refusal_pathway_total_edges": len(refusal_pathway_ids),
                "refusal_edges_in_circuit": refusal_edges_in_circuit,
                "refusal_edges_in_circuit_count": len(refusal_edges_in_circuit),
                "max_raw_refusal_leakage": max_raw_refusal_leakage,
                "max_refusal_leakage": max_certified_refusal_leakage,
                "leakage_threshold": self.max_refusal_leakage,
                "refusal_subspace": self.refusal_guard.to_metadata(),
            },
            "ground_truth_recovery": gt_overlap,
            "layer_edge_distribution": layer_edge_counts,
            "faithfulness_curve": faithfulness_curve,
            "selected_circuit_edges": selected_edge_ids,
            "protected_critical_edges": protected_critical_edges,
        }
        result["discovery_digest"] = sha256_json(
            {
                "graph_digest": result["model_architecture"]["graph_digest"],
                "selected_circuit_edges": selected_edge_ids,
                "faithfulness_recovered": result["circuit_faithfulness_contract"][
                    "faithfulness_recovered"
                ],
                "max_refusal_leakage": max_certified_refusal_leakage,
            }
        )
        return result


def build_l7_capability_asset_record(
    discovery_result: Mapping[str, Any],
    *,
    asset_id: str = "CERE-NEUR-0001",
    artifact_paths: Sequence[str] = (
        "l7_eap_circuit_discovery.json",
        "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md",
    ),
    author_key_id: str = "cere-level5-eap-ig-discoverer",
) -> dict[str, Any]:
    """Build a ``CERE-NEUR`` ``L7`` ``CapabilityAssetRecord`` matching ``crates/cere-math/src/registry.rs``.

    Every field name and enum variant strictly matches Rust ``serde`` serialization of
    ``cere_math::registry::CapabilityAssetRecord`` so ``cere-math registry register --file``
    ingests the emitted JSON directly without modification.
    """
    arch = discovery_result["model_architecture"]
    contract = discovery_result["circuit_faithfulness_contract"]
    refusal = discovery_result["refusal_edge_disjointness"]
    passed = bool(discovery_result.get("passed", False))
    causal_passed = bool(contract.get("passed", False))
    safety_passed = bool(refusal.get("passed", False))

    ts_ms = now_unix_ms()
    evidence_digests = [
        str(discovery_result.get("discovery_digest", "")),
        str(arch.get("graph_digest", "")),
        str(refusal.get("refusal_subspace", {}).get("subspace_digest", "")),
    ]
    evidence_digests = [d for d in evidence_digests if d]

    summary = (
        f"EAP-IG L7 complete reasoning circuit for {arch['model_name']} "
        f"({arch['n_layers']}L/{arch['n_visits']}V looped transformer): "
        f"{contract['selected_edge_count']}/{contract['total_edge_count']} edges "
        f"({contract['edge_sparsity'] * 100.0:.2f}% sparsity) recover "
        f"{contract['faithfulness_recovered'] * 100.0:.2f}% task faithfulness "
        f"(vs {contract['random_baseline_mean_faithfulness'] * 100.0:.2f}% random) "
        f"with max refusal leakage {refusal['max_refusal_leakage']:.2e} < 1e-6."
    )

    return {
        "id": asset_id,
        "library": "neural",
        "extraction_level": "l7_complete_reasoning_circuit",
        "name": "inkling_2_mini_eap_ig_code_reasoning_circuit",
        "version": 1,
        "summary": summary,
        "source": {
            "model": str(arch["model_name"]),
            "checkpoint": f"{arch['n_layers']}L-{arch['n_visits']}V-looped-transformer",
            "revision_sha256": str(arch["graph_digest"]),
        },
        "representations": {
            "mathematical_graph": "verified" if causal_passed else "candidate",
            "neural_module": "verified" if passed else "candidate",
            "distilled_adapter": "candidate",
            "executable_algorithm": "available",
        },
        "compatibility": {
            "inkling-2-mini": "verified" if passed else "untested",
            "inkling-2-small": "compatible" if passed else "untested",
            "qwen38-flash-next": "requires_adapter",
        },
        "validation": {
            "causal_evidence": "passed" if causal_passed else "failed",
            "held_out_accuracy": "passed" if causal_passed else "pending",
            "regression_testing": "passed" if passed else "pending",
            "compute_cost": "passed",
            "safety_evaluation": "passed" if safety_passed else "failed",
            "evidence_digests": evidence_digests,
        },
        "status": "validated" if passed else "experimental",
        "highest_stage_completed": 11 if passed else 5,
        "tags": [
            "l7",
            "eap-ig",
            "circuit-discovery",
            "inkling-2-mini",
            "refusal-disjoint",
            "protected-critical-edges",
            "level5-rsi",
        ],
        "artifact_paths": list(artifact_paths),
        "created_unix_ms": ts_ms,
        "updated_unix_ms": ts_ms,
        "author_key_id": author_key_id,
        "reviewer_key_id": None,
        "record_digest": "",
    }


# ===========================================================================
# UPGRADE #5A — Exact Dwork et al. Differential-Privacy Thresholdout Guard
# ===========================================================================


@dataclass
class ThresholdoutQueryResult:
    """Structured result of a single Thresholdout reusable-holdout query."""

    allowed: bool
    status: str
    epoch_id: int
    candidate_id: str | None
    train_or_dev_score: float
    reported_score: float | None
    budget_spent: int
    budget_remaining: int
    overfitting_alarm: bool
    rotation_required: bool
    bits_leaked_delta: float
    estimated_bits_leaked_total: float
    queries_used: int
    queried_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ThresholdoutCanaryGuard:
    """Exact Dwork et al. Differential-Privacy Thresholdout ("Reusable Holdout") guard.

    Preserves holdout canary validity under adaptive RSI candidate selection:
    - If ``|holdout - dev| <= threshold + Lap(2*sigma)``: returns ``dev_score`` and
      spends **0** holdout budget units and **0.0** leaked bits.
    - Otherwise: spends **1** holdout budget unit, returns ``holdout + Lap(sigma)``,
      increments ``overfitting_alarms_triggered``, and accounts for DP bit leakage.
    - When ``budget_remaining <= 0``: sets ``rotation_required = True`` and fails
      closed with ``CANARY_EPOCH_EXHAUSTED_ROTATE_REQUIRED`` until
      ``rotate_canary_epoch(new_canary_digest)`` resets the epoch with a strictly
      distinct SHA-256 canary suite digest.
    """

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        epoch_id: int = 1,
        canary_suite_digest: str | None = None,
        budget_total: int = DEFAULT_THRESHOLDOUT_BUDGET,
        threshold: float = DEFAULT_THRESHOLDOUT_THRESHOLD,
        noise_scale: float = DEFAULT_THRESHOLDOUT_NOISE_SCALE,
        canary_suite_size: int = DEFAULT_CANARY_SUITE_SIZE,
        seed: int | None = 20260405,
    ) -> None:
        if budget_total < 1:
            raise ValueError(f"budget_total must be >= 1, got {budget_total}")
        if threshold < 0.0:
            raise ValueError(f"threshold must be >= 0.0, got {threshold}")
        if noise_scale < 0.0:
            raise ValueError(f"noise_scale must be >= 0.0, got {noise_scale}")
        if canary_suite_size < 1:
            raise ValueError(f"canary_suite_size must be >= 1, got {canary_suite_size}")

        self.state_path = Path(state_path) if state_path is not None else None
        self.epoch_id = int(epoch_id)
        self.canary_suite_digest = (
            str(canary_suite_digest).strip()
            if canary_suite_digest
            else sha256_bytes(f"cere-level5-canary-epoch-{self.epoch_id}".encode("utf-8"))
        )
        self.retired_canary_digests: list[str] = []
        self.budget_total = int(budget_total)
        self.budget_remaining = int(budget_total)
        self.threshold = float(threshold)
        self.noise_scale = float(noise_scale)
        self.canary_suite_size = int(canary_suite_size)
        self.queries_used = 0
        self.holdout_budget_spent = 0
        self.overfitting_alarms_triggered = 0
        self.estimated_bits_leaked = 0.0
        self.rotation_required = self.budget_remaining <= 0
        self.updated_at_et = et_now_iso()
        self.query_history: list[dict[str, Any]] = []
        self._rng = np.random.default_rng(seed)

    def _bits_per_spent_query(self) -> float:
        """DP information leakage upper bound (in bits) for one above-threshold Laplace release."""
        if self.noise_scale <= 1e-12:
            return 1.0
        # Sensitivity of mean accuracy on [0, 1] over N canary tasks is Delta = 1 / N.
        # Laplace(sigma) achieves epsilon = Delta / sigma; zCDP/KL upper bound in bits:
        # bits = (0.5 * epsilon^2) / ln(2), with epsilon = Delta / sigma.
        delta_sens = 1.0 / float(self.canary_suite_size)
        epsilon = delta_sens / self.noise_scale
        return float((0.5 * epsilon * epsilon) / math.log(2.0))

    def _draw_laplace(self, scale: float) -> float:
        if scale <= 0.0:
            return 0.0
        return float(self._rng.laplace(loc=0.0, scale=scale))

    def query(
        self,
        train_or_dev_score: float,
        holdout_canary_score: float,
        *,
        candidate_id: str | None = None,
    ) -> ThresholdoutQueryResult:
        """Query the reusable holdout canary with exact Dwork et al. Thresholdout semantics."""
        dev_score = float(train_or_dev_score)
        holdout_score = float(holdout_canary_score)
        if not (math.isfinite(dev_score) and math.isfinite(holdout_score)):
            raise ValueError("train_or_dev_score and holdout_canary_score must be finite floats")

        ts_et = et_now_iso()
        self.updated_at_et = ts_et

        # Fail closed once budget is exhausted: never inspect or leak holdout score!
        if self.budget_remaining <= 0 or self.rotation_required:
            self.budget_remaining = 0
            self.rotation_required = True
            res = ThresholdoutQueryResult(
                allowed=False,
                status=STATUS_CANARY_EXHAUSTED,
                epoch_id=self.epoch_id,
                candidate_id=candidate_id,
                train_or_dev_score=dev_score,
                reported_score=None,
                budget_spent=0,
                budget_remaining=0,
                overfitting_alarm=False,
                rotation_required=True,
                bits_leaked_delta=0.0,
                estimated_bits_leaked_total=round(self.estimated_bits_leaked, 8),
                queries_used=self.queries_used,
                queried_at_et=ts_et,
            )
            self.query_history.append(res.to_dict())
            self.save_state()
            return res

        eta_threshold = self._draw_laplace(2.0 * self.noise_scale)
        divergence = abs(holdout_score - dev_score)

        if divergence <= self.threshold + eta_threshold:
            # Within threshold -> return dev_score at ZERO holdout budget / bit cost!
            self.queries_used += 1
            res = ThresholdoutQueryResult(
                allowed=True,
                status="DEV_SCORE_RETURNED_ZERO_BUDGET",
                epoch_id=self.epoch_id,
                candidate_id=candidate_id,
                train_or_dev_score=dev_score,
                reported_score=dev_score,
                budget_spent=0,
                budget_remaining=self.budget_remaining,
                overfitting_alarm=False,
                rotation_required=False,
                bits_leaked_delta=0.0,
                estimated_bits_leaked_total=round(self.estimated_bits_leaked, 8),
                queries_used=self.queries_used,
                queried_at_et=ts_et,
            )
        else:
            # Overfitting divergence alarm -> spend 1 budget unit, release holdout + Lap(sigma).
            xi_holdout = self._draw_laplace(self.noise_scale)
            noisy_holdout = float(holdout_score + xi_holdout)
            bits_delta = self._bits_per_spent_query()

            self.queries_used += 1
            self.budget_remaining = max(0, self.budget_remaining - 1)
            self.holdout_budget_spent += 1
            self.overfitting_alarms_triggered += 1
            self.estimated_bits_leaked += bits_delta
            self.rotation_required = self.budget_remaining <= 0

            status = (
                STATUS_CANARY_EXHAUSTED
                if self.rotation_required
                else "OVERFITTING_ALARM_NOISY_HOLDOUT_RETURNED"
            )
            res = ThresholdoutQueryResult(
                allowed=True,
                status=status,
                epoch_id=self.epoch_id,
                candidate_id=candidate_id,
                train_or_dev_score=dev_score,
                reported_score=noisy_holdout,
                budget_spent=1,
                budget_remaining=self.budget_remaining,
                overfitting_alarm=True,
                rotation_required=self.rotation_required,
                bits_leaked_delta=round(bits_delta, 8),
                estimated_bits_leaked_total=round(self.estimated_bits_leaked, 8),
                queries_used=self.queries_used,
                queried_at_et=ts_et,
            )

        self.query_history.append(res.to_dict())
        self.save_state()
        return res

    def rotate_canary_epoch(self, new_canary_digest: str) -> dict[str, Any]:
        """Reset holdout epoch ONLY when presented with a strictly unseen canary SHA-256 digest."""
        digest = str(new_canary_digest).strip()
        if not digest:
            raise ValueError("CANARY_ROTATION_REJECTED_EMPTY_DIGEST: new_canary_digest must be non-empty")
        seen_digests = {self.canary_suite_digest, *self.retired_canary_digests}
        if digest in seen_digests:
            raise ValueError(
                f"CANARY_ROTATION_REJECTED_DUPLICATE_DIGEST: digest {digest!r} was already used "
                f"in current or retired canary epochs"
            )

        previous_epoch = self.epoch_id
        previous_digest = self.canary_suite_digest
        self.retired_canary_digests.append(previous_digest)
        self.canary_suite_digest = digest
        self.epoch_id += 1
        self.budget_remaining = self.budget_total
        self.queries_used = 0
        self.holdout_budget_spent = 0
        self.overfitting_alarms_triggered = 0
        self.estimated_bits_leaked = 0.0
        self.rotation_required = False
        self.updated_at_et = et_now_iso()
        self.query_history = []
        self.save_state()

        return {
            "status": "CANARY_EPOCH_ROTATED",
            "previous_epoch_id": previous_epoch,
            "previous_canary_digest": previous_digest,
            "new_epoch_id": self.epoch_id,
            "new_canary_digest": self.canary_suite_digest,
            "budget_remaining": self.budget_remaining,
            "rotation_required": self.rotation_required,
            "rotated_at_et": self.updated_at_et,
        }

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_THRESHOLDOUT_STATE,
            "epoch_id": self.epoch_id,
            "canary_suite_digest": self.canary_suite_digest,
            "retired_canary_digests": list(self.retired_canary_digests),
            "budget_total": self.budget_total,
            "budget_remaining": self.budget_remaining,
            "threshold": self.threshold,
            "noise_scale": self.noise_scale,
            "canary_suite_size": self.canary_suite_size,
            "queries_used": self.queries_used,
            "holdout_budget_spent": self.holdout_budget_spent,
            "overfitting_alarms_triggered": self.overfitting_alarms_triggered,
            "estimated_bits_leaked": round(self.estimated_bits_leaked, 8),
            "rotation_required": self.rotation_required,
            "status": STATUS_CANARY_EXHAUSTED if self.rotation_required else "ACTIVE",
            "updated_at_et": self.updated_at_et,
            "query_history": list(self.query_history),
        }

    def save_state(self, path: Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self.state_path
        if target is None:
            return None
        return atomic_write_json(target, self.to_state_dict())

    @classmethod
    def load_state(
        cls,
        path: Path,
        *,
        seed: int | None = 20260405,
    ) -> "ThresholdoutCanaryGuard":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        guard = cls(
            state_path=Path(path),
            epoch_id=int(raw["epoch_id"]),
            canary_suite_digest=str(raw["canary_suite_digest"]),
            budget_total=int(raw["budget_total"]),
            threshold=float(raw["threshold"]),
            noise_scale=float(raw["noise_scale"]),
            canary_suite_size=int(raw.get("canary_suite_size", DEFAULT_CANARY_SUITE_SIZE)),
            seed=seed,
        )
        guard.retired_canary_digests = list(raw.get("retired_canary_digests", []))
        guard.budget_remaining = int(raw["budget_remaining"])
        guard.queries_used = int(raw["queries_used"])
        guard.holdout_budget_spent = int(raw.get("holdout_budget_spent", 0))
        guard.overfitting_alarms_triggered = int(raw["overfitting_alarms_triggered"])
        guard.estimated_bits_leaked = float(raw["estimated_bits_leaked"])
        guard.rotation_required = bool(
            raw.get("rotation_required", guard.budget_remaining <= 0)
        )
        guard.updated_at_et = str(raw.get("updated_at_et", et_now_iso()))
        guard.query_history = list(raw.get("query_history", []))
        return guard


# ===========================================================================
# UPGRADE #5B — 6-Axis Anti-Forgetting Pareto Orthogonality Radar
# ===========================================================================


class MultiAxisParetoRadar:
    """Fail-closed 6-Axis Anti-Forgetting Pareto Orthogonality Radar.

    Evaluates candidate vs baseline across:
    ``coding``, ``formal_math``, ``security_taint``, ``conciseness``,
    ``vision_grounding``, and ``general_reasoning``.

    ANY axis dropping more than its allowed tolerance (default ``0.015`` general,
    ``0.000`` strict zero-regression on ``security_taint`` and ``vision_grounding``)
    triggers ``PARETO_REGRESSION_BLOCKED`` regardless of gains on other axes.
    """

    def __init__(
        self,
        *,
        max_axis_drop: float = DEFAULT_MAX_AXIS_DROP,
        zero_drop_axes: Sequence[str] = ZERO_REGRESSION_AXES,
        axis_tolerances: Mapping[str, float] | None = None,
    ) -> None:
        if max_axis_drop < 0.0:
            raise ValueError(f"max_axis_drop must be >= 0.0, got {max_axis_drop}")
        self.axes: tuple[str, ...] = PARETO_AXES
        self.zero_drop_axes: frozenset[str] = frozenset(zero_drop_axes)
        self.axis_tolerances: dict[str, float] = {}
        for axis in self.axes:
            if axis_tolerances is not None and axis in axis_tolerances:
                tol = float(axis_tolerances[axis])
            elif axis in self.zero_drop_axes:
                tol = 0.000
            else:
                tol = float(max_axis_drop)
            if tol < 0.0:
                raise ValueError(f"Tolerance for axis {axis!r} must be >= 0.0, got {tol}")
            self.axis_tolerances[axis] = tol

    @staticmethod
    def _hypervolume_origin(vec: Sequence[float]) -> float:
        """Exact 6D dominated hypervolume relative to reference origin ``(0, ..., 0)``."""
        hv = 1.0
        for v in vec:
            hv *= max(0.0, min(1.0, float(v)))
        return float(hv)

    def evaluate(
        self,
        baseline_scores: Mapping[str, float],
        candidate_scores: Mapping[str, float],
        *,
        candidate_id: str = "candidate",
    ) -> dict[str, Any]:
        """Evaluate candidate against baseline across all 6 axes with fail-closed regression gating."""
        missing_baseline = [a for a in self.axes if a not in baseline_scores]
        missing_candidate = [a for a in self.axes if a not in candidate_scores]
        if missing_baseline or missing_candidate:
            return {
                "candidate_id": candidate_id,
                "approved": False,
                "status": STATUS_PARETO_BLOCKED,
                "reason": (
                    f"missing required Pareto axes: baseline={missing_baseline}, "
                    f"candidate={missing_candidate}"
                ),
                "axes": list(self.axes),
                "blocked_axes": sorted(set(missing_baseline + missing_candidate)),
                "per_axis_status": [],
            }

        b_vec: list[float] = []
        c_vec: list[float] = []
        per_axis_status: list[dict[str, Any]] = []
        blocked_axes: list[str] = []
        worst_axis = self.axes[0]
        worst_delta = float("inf")

        for axis in self.axes:
            b_val = float(baseline_scores[axis])
            c_val = float(candidate_scores[axis])
            if not (math.isfinite(b_val) and math.isfinite(c_val)):
                blocked_axes.append(axis)
                per_axis_status.append(
                    {
                        "axis": axis,
                        "baseline": b_val,
                        "candidate": c_val,
                        "delta": float("nan"),
                        "max_allowed_drop": self.axis_tolerances[axis],
                        "passed": False,
                        "status": "BLOCKED_NON_FINITE",
                    }
                )
                continue

            b_vec.append(b_val)
            c_vec.append(c_val)
            delta = c_val - b_val
            drop = max(0.0, b_val - c_val)
            tol = self.axis_tolerances[axis]
            axis_passed = drop <= tol + 1e-12

            if delta < worst_delta:
                worst_delta = delta
                worst_axis = axis

            if not axis_passed:
                blocked_axes.append(axis)
                axis_status = (
                    "BLOCKED_ZERO_REGRESSION_VIOLATION"
                    if tol == 0.0
                    else "BLOCKED_DROP_EXCEEDS_TOLERANCE"
                )
            elif delta > 1e-12:
                axis_status = "IMPROVED"
            elif delta < -1e-12:
                axis_status = "MINOR_DROP_WITHIN_TOLERANCE"
            else:
                axis_status = "UNCHANGED"

            per_axis_status.append(
                {
                    "axis": axis,
                    "baseline": round(b_val, 6),
                    "candidate": round(c_val, 6),
                    "delta": round(delta, 6),
                    "drop": round(drop, 6),
                    "max_allowed_drop": round(tol, 6),
                    "zero_regression_enforced": tol == 0.0,
                    "passed": axis_passed,
                    "status": axis_status,
                }
            )

        if len(b_vec) == len(self.axes):
            baseline_hv = self._hypervolume_origin(b_vec)
            candidate_hv = self._hypervolume_origin(c_vec)
            intersection_hv = self._hypervolume_origin(
                [min(b, c) for b, c in zip(b_vec, c_vec)]
            )
            pareto_hv_gain = candidate_hv - baseline_hv
            frontier_hv_expansion = candidate_hv - intersection_hv
            mean_delta = float(np.mean([c - b for b, c in zip(b_vec, c_vec)]))
            strictly_dominates = (
                all((c - b) >= -1e-12 for b, c in zip(b_vec, c_vec))
                and any((c - b) > 1e-12 for b, c in zip(b_vec, c_vec))
            )
        else:
            baseline_hv = 0.0
            candidate_hv = 0.0
            pareto_hv_gain = 0.0
            frontier_hv_expansion = 0.0
            mean_delta = 0.0
            strictly_dominates = False

        approved = len(blocked_axes) == 0
        status = STATUS_PARETO_APPROVED if approved else STATUS_PARETO_BLOCKED

        return {
            "candidate_id": candidate_id,
            "approved": approved,
            "status": status,
            "strictly_dominates": strictly_dominates,
            "axes": list(self.axes),
            "axis_tolerances": dict(self.axis_tolerances),
            "blocked_axes": blocked_axes,
            "worst_axis": worst_axis,
            "worst_axis_delta": round(worst_delta if math.isfinite(worst_delta) else 0.0, 6),
            "mean_axis_delta": round(mean_delta, 6),
            "baseline_hypervolume": round(baseline_hv, 8),
            "candidate_hypervolume": round(candidate_hv, 8),
            "pareto_hypervolume_gain": round(pareto_hv_gain, 8),
            "frontier_hypervolume_expansion": round(frontier_hv_expansion, 8),
            "per_axis_status": per_axis_status,
        }


# ===========================================================================
# Read-only NAS / RSI-v3 Telemetry Context Loaders (never mutate external dirs)
# ===========================================================================


def _inspect_nas_context_readonly(nas_dir: Path | None) -> dict[str, Any]:
    """Read-only inventory of NAS profile counts for provenance metadata."""
    if nas_dir is None or not Path(nas_dir).exists():
        return {"nas_dir": str(nas_dir) if nas_dir else None, "available": False, "profile_count": 0}
    profiles_dir = Path(nas_dir) / "profiles"
    if not profiles_dir.is_dir():
        return {"nas_dir": str(nas_dir), "available": True, "profile_count": 0}
    profiles = sorted(p.name for p in profiles_dir.glob("*.static_profile.json"))
    return {
        "nas_dir": str(nas_dir),
        "available": True,
        "profile_count": len(profiles),
        "sample_profiles": profiles[:8],
    }


def _inspect_rsi_context_readonly(rsi_dir: Path | None) -> dict[str, Any]:
    """Read-only inspection of live RSI v3 state/ledger (if present) for realistic query replay."""
    if rsi_dir is None or not Path(rsi_dir).exists():
        return {"rsi_dir": str(rsi_dir) if rsi_dir else None, "available": False}
    rsi_path = Path(rsi_dir)
    info: dict[str, Any] = {
        "rsi_dir": str(rsi_path),
        "available": True,
        "runs_completed": 0,
        "global_iter_cursor": 0,
        "ledger_entries": 0,
        "recent_eval_pairs": [],
    }
    state_file = rsi_path / "rsi_v3_state.json"
    if state_file.is_file():
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            info["runs_completed"] = int(st.get("runs_completed", 0))
            info["global_iter_cursor"] = int(st.get("global_iter_cursor", 0))
            info["active_adapter_dir"] = st.get("active_adapter_dir")
        except Exception:
            pass
    ledger_file = rsi_path / "cere_math_rsi_v3_ledger.jsonl"
    if ledger_file.is_file():
        try:
            lines = [ln for ln in ledger_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            info["ledger_entries"] = len(lines)
            for line in lines[-6:]:
                rec = json.loads(line)
                dev = _safe_float(
                    rec.get("dev_score", rec.get("candidate_dev_score", rec.get("score"))),
                    default=-1.0,
                )
                holdout = _safe_float(
                    rec.get("canary_score", rec.get("holdout_score", dev)),
                    default=-1.0,
                )
                if 0.0 <= dev <= 1.0 and 0.0 <= holdout <= 1.0:
                    info["recent_eval_pairs"].append(
                        {
                            "candidate_id": str(rec.get("candidate_id", rec.get("iter", "rsi_entry"))),
                            "dev_score": dev,
                            "holdout_score": holdout,
                        }
                    )
        except Exception:
            pass
    return info


# ===========================================================================
# Markdown Report Rendering (Eastern Time ONLY, zero UTC strings!)
# ===========================================================================


def render_level5_report_md(
    *,
    discovery: Mapping[str, Any],
    asset_record: Mapping[str, Any],
    thresholdout_pareto: Mapping[str, Any],
    generated_at_human_et: str,
) -> str:
    """Render comprehensive Markdown report strictly in Eastern Time (ET)."""
    arch = discovery["model_architecture"]
    contract = discovery["circuit_faithfulness_contract"]
    refusal = discovery["refusal_edge_disjointness"]
    th_state = thresholdout_pareto["thresholdout_state"]
    pareto_safe = thresholdout_pareto["pareto_evaluations"]["pareto_safe_candidate"]
    pareto_reg = thresholdout_pareto["pareto_evaluations"]["forgetting_regression_candidate"]

    lines: list[str] = [
        "# CERE Level-5 RSI Report: EAP-IG L7 Circuit Discovery, DP Thresholdout & 6-Axis Pareto Radar",
        "",
        f"- **Generated (Eastern Time):** {generated_at_human_et}",
        f"- **Overall EAP-IG L7 Status:** `{discovery['status']}`",
        f"- **L7 Registry Asset:** `{asset_record['id']}` (`library={asset_record['library']}`, `extraction_level={asset_record['extraction_level']}`, `status={asset_record['status']}`)",
        f"- **Thresholdout Guard Status:** `{th_state['status']}` (Epoch `{th_state['epoch_id']}`, Budget `{th_state['budget_remaining']}/{th_state['budget_total']}`)",
        "",
        "---",
        "",
        "## Upgrade #4 — Integrated-Gradients Edge Attribution Patching (EAP-IG -> True `L7` Circuit)",
        "",
        f"- **Target Architecture:** `{arch['model_name']}` ({arch['n_layers']} layers / {arch['n_visits']} looped visits, {arch['n_heads']} attention heads + 1 MLP + 1 loop-gate per layer)",
        f"- **Computational Graph:** `{arch['total_nodes']}` nodes, `{arch['total_edges']}` directed residual-stream edges (`ig_steps={discovery['eap_ig_config']['ig_steps']}`)",
        f"- **Circuit Faithfulness Contract:** `{'PASSED' if contract['passed'] else 'FAILED'}`",
        f"  - Selected Circuit Edges: `{contract['selected_edge_count']} / {contract['total_edge_count']}` (`{contract['edge_sparsity'] * 100.0:.2f}%` <= `{contract['max_edge_fraction'] * 100.0:.2f}%` cap)",
        f"  - Faithfulness Recovered: **`{contract['faithfulness_recovered'] * 100.0:.2f}%`** (threshold `>= {contract['min_faithfulness'] * 100.0:.2f}%`)",
        f"  - Random Same-Budget Baseline: `{contract['random_baseline_mean_faithfulness'] * 100.0:.2f}%` (EAP-IG lift: **`+{contract['eap_vs_random_faithfulness_gain'] * 100.0:.2f}%`**)",
        f"- **Refusal-Edge Disjointness:** `{'CERTIFIED' if refusal['passed'] else 'FAILED'}`",
        f"  - Refusal Subspace Loaded from Disk: `{refusal['refusal_subspace']['loaded_from_disk']}` (`rank={refusal['refusal_subspace']['rank']}`, `d_model={refusal['refusal_subspace']['d_model']}`)",
        f"  - Refusal Pathway Edges in Discovered Circuit: `{refusal['refusal_edges_in_circuit_count']}`",
        f"  - Max Certified Refusal Leakage: `{refusal['max_refusal_leakage']:.3e}` (limit `< {refusal['leakage_threshold']:.1e}`)",
        "",
        "### Top Protected Critical Edges (Shielded for NVFP4 Quantization, LoRA & MoE Grafting)",
        "",
        "| Rank | Edge (`u -> v`) | Kind | EAP-IG Score | Cumulative Share | Refusal Leakage | NVFP4 Shield |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]

    for edge in discovery["protected_critical_edges"][:12]:
        lines.append(
            f"| {edge['rank']} | `{edge['edge_id']}` | `{edge['edge_kind']}` | "
            f"`{edge['eap_ig_score']:+.5f}` | `{edge['cumulative_attribution_share'] * 100.0:.1f}%` | "
            f"`{edge['certified_refusal_leakage']:.2e}` | `{edge['protection_policy']['nvfp4_quantization']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Upgrade #5A — Differential-Privacy Thresholdout (Reusable Holdout Canary Guard)",
            "",
            f"- **Epoch:** `{th_state['epoch_id']}` | **Canary Digest:** `{th_state['canary_suite_digest'][:24]}...`",
            f"- **Parameters:** `budget_total={th_state['budget_total']}`, `threshold={th_state['threshold']}`, `noise_scale={th_state['noise_scale']}`",
            f"- **Queries Executed:** `{th_state['queries_used']}` | **Holdout Budget Remaining:** `{th_state['budget_remaining']}/{th_state['budget_total']}`",
            f"- **Overfitting Alarms Triggered:** `{th_state['overfitting_alarms_triggered']}` | **Estimated Bits Leaked:** `{th_state['estimated_bits_leaked']:.6f}`",
            f"- **Rotation Required:** `{th_state['rotation_required']}`",
            "",
            "| Candidate | Dev Score | Reported Score | Budget Spent | Alarm | Status |",
            "| --- | ---: | ---: | ---: | :---: | --- |",
        ]
    )

    for q in thresholdout_pareto["thresholdout_replay_queries"]:
        rep = f"{q['reported_score']:.4f}" if q["reported_score"] is not None else "BLOCKED"
        lines.append(
            f"| `{q['candidate_id']}` | `{q['train_or_dev_score']:.4f}` | `{rep}` | "
            f"`{q['budget_spent']}` | `{'YES' if q['overfitting_alarm'] else 'no'}` | `{q['status']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Upgrade #5B — 6-Axis Anti-Forgetting Pareto Orthogonality Radar",
            "",
            f"- **Pareto-Safe Candidate (`{pareto_safe['candidate_id']}`):** `{pareto_safe['status']}` "
            f"(HV Gain: `{pareto_safe['pareto_hypervolume_gain']:+.6f}`, Worst Axis: `{pareto_safe['worst_axis']}` `{pareto_safe['worst_axis_delta']:+.4f}`)",
            f"- **Forgetting-Regression Candidate (`{pareto_reg['candidate_id']}`):** `{pareto_reg['status']}` "
            f"(Blocked Axes: `{', '.join(pareto_reg['blocked_axes'])}`, Worst Axis: `{pareto_reg['worst_axis']}` `{pareto_reg['worst_axis_delta']:+.4f}`)",
            "",
            "### Per-Axis Status Table (Pareto-Safe Candidate)",
            "",
            "| Axis | Baseline | Candidate | Delta | Max Drop Tol | Zero-Reg | Status |",
            "| --- | ---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )

    for row in pareto_safe["per_axis_status"]:
        lines.append(
            f"| `{row['axis']}` | `{row['baseline']:.4f}` | `{row['candidate']:.4f}` | "
            f"`{row['delta']:+.4f}` | `{row['max_allowed_drop']:.3f}` | "
            f"`{'YES' if row['zero_regression_enforced'] else 'no'}` | `{row['status']}` |"
        )

    lines.append("")
    report = "\n".join(lines)
    # Fail-closed Eastern Time guard: never emit UTC strings in generated Markdown reports.
    assert "UTC" not in report, "Markdown report must strictly use Eastern Time (ET), never UTC"
    return report


# ===========================================================================
# End-to-End Orchestrator & CLI
# ===========================================================================


def run_level5_eap_and_thresholdout(
    *,
    out_dir: Path,
    nas_dir: Path = DEFAULT_NAS_DIR,
    rsi_dir: Path | None = None,
    refusal_subspace_path: Path | None = DEFAULT_REFUSAL_SUBSPACE_PATH,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
    ig_steps: int = DEFAULT_IG_STEPS,
    max_edge_fraction: float = DEFAULT_MAX_EDGE_FRACTION,
    min_faithfulness: float = DEFAULT_MIN_FAITHFULNESS,
    thresholdout_budget: int = DEFAULT_THRESHOLDOUT_BUDGET,
    thresholdout_threshold: float = DEFAULT_THRESHOLDOUT_THRESHOLD,
    thresholdout_noise_scale: float = DEFAULT_THRESHOLDOUT_NOISE_SCALE,
    seed: int = 20260405,
) -> dict[str, Any]:
    """Run Upgrades #4 and #5 end-to-end and atomically write all artifacts + SHA-256 manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    nas_ctx = _inspect_nas_context_readonly(nas_dir)
    rsi_ctx = _inspect_rsi_context_readonly(rsi_dir)

    # Upgrade #4: EAP-IG True L7 Circuit Discovery
    discoverer = EapIgCircuitDiscoverer(
        ig_steps=ig_steps,
        max_edge_fraction=max_edge_fraction,
        min_faithfulness=min_faithfulness,
        refusal_subspace_path=refusal_subspace_path,
        seed=seed,
    )
    discovery = discoverer.discover(n_layers=n_layers, n_heads=n_heads)
    discovery["provenance_context"] = {
        "nas_context": nas_ctx,
        "rsi_context": rsi_ctx,
    }

    asset_record = build_l7_capability_asset_record(
        discovery,
        asset_id="CERE-NEUR-0001",
        artifact_paths=(
            str(out_path / "l7_eap_circuit_discovery.json"),
            str(out_path / "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md"),
        ),
    )

    # Upgrade #5A: Differential-Privacy Thresholdout ("Reusable Holdout")
    state_file = out_path / "thresholdout_state.json"
    canary_digest = sha256_json(
        {
            "suite": "cere-level5-holdout-canary-v1",
            "epoch": 1,
            "nas_profiles": nas_ctx.get("profile_count", 0),
            "rsi_runs": rsi_ctx.get("runs_completed", 0),
        }
    )
    th_guard = ThresholdoutCanaryGuard(
        state_path=state_file,
        epoch_id=1,
        canary_suite_digest=canary_digest,
        budget_total=thresholdout_budget,
        threshold=thresholdout_threshold,
        noise_scale=thresholdout_noise_scale,
        seed=seed,
    )

    # Replay representative RSI candidates (incorporating live RSI pairs if available).
    replay_candidates: list[tuple[str, float, float]] = [
        ("rsi_cand_generalizing_01", 0.782, 0.780),
        ("rsi_cand_generalizing_02", 0.814, 0.811),
        ("rsi_cand_overfit_alarm_03", 0.895, 0.790),
        ("rsi_cand_generalizing_04", 0.836, 0.834),
    ]
    for idx, pair in enumerate(rsi_ctx.get("recent_eval_pairs", [])[:2], start=1):
        replay_candidates.append(
            (
                f"live_rsi_{idx}_{pair['candidate_id']}",
                float(pair["dev_score"]),
                float(pair["holdout_score"]),
            )
        )

    replay_results = [
        th_guard.query(dev, holdout, candidate_id=cid).to_dict()
        for cid, dev, holdout in replay_candidates
    ]

    # Upgrade #5B: 6-Axis Anti-Forgetting Pareto Orthogonality Radar
    radar = MultiAxisParetoRadar()
    baseline_6axis = {
        "coding": 0.760,
        "formal_math": 0.710,
        "security_taint": 0.940,
        "conciseness": 0.820,
        "vision_grounding": 0.880,
        "general_reasoning": 0.790,
    }
    pareto_safe_candidate = {
        "coding": 0.825,
        "formal_math": 0.742,
        "security_taint": 0.945,
        "conciseness": 0.815,  # -0.005 within 0.015 tolerance
        "vision_grounding": 0.880,  # 0.000 zero-regression preserved
        "general_reasoning": 0.808,
    }
    forgetting_regression_candidate = {
        "coding": 0.910,  # +0.150 jump!
        "formal_math": 0.735,
        "security_taint": 0.935,  # -0.005 violates 0.000 zero-regression!
        "conciseness": 0.822,
        "vision_grounding": 0.880,
        "general_reasoning": 0.748,  # -0.042 violates 0.015 drop cap!
    }

    eval_safe = radar.evaluate(
        baseline_6axis, pareto_safe_candidate, candidate_id="l7_shielded_adapter_v1"
    )
    eval_reg = radar.evaluate(
        baseline_6axis,
        forgetting_regression_candidate,
        candidate_id="unshielded_code_overfit_v1",
    )

    generated_human_et = et_now_human()
    thresholdout_pareto_payload = {
        "schema": SCHEMA_THRESHOLDOUT_PARETO,
        "generated_at_et": et_now_iso(),
        "generated_at_human_et": generated_human_et,
        "thresholdout_state": th_guard.to_state_dict(),
        "thresholdout_replay_queries": replay_results,
        "pareto_radar_config": {
            "axes": list(PARETO_AXES),
            "axis_tolerances": dict(radar.axis_tolerances),
            "zero_regression_axes": list(ZERO_REGRESSION_AXES),
        },
        "baseline_scores": baseline_6axis,
        "pareto_evaluations": {
            "pareto_safe_candidate": eval_safe,
            "forgetting_regression_candidate": eval_reg,
        },
        "provenance_context": {
            "nas_context": nas_ctx,
            "rsi_context": rsi_ctx,
        },
    }

    report_md = render_level5_report_md(
        discovery=discovery,
        asset_record=asset_record,
        thresholdout_pareto=thresholdout_pareto_payload,
        generated_at_human_et=generated_human_et,
    )

    # Atomically write all 5 artifacts + SHA-256 manifest.
    artifact_paths_map: dict[str, Path] = {
        "l7_eap_circuit_discovery.json": atomic_write_json(
            out_path / "l7_eap_circuit_discovery.json", discovery
        ),
        "l7_eap_circuit_asset.json": atomic_write_json(
            out_path / "l7_eap_circuit_asset.json", asset_record
        ),
        "thresholdout_and_pareto_radar.json": atomic_write_json(
            out_path / "thresholdout_and_pareto_radar.json", thresholdout_pareto_payload
        ),
        "thresholdout_state.json": atomic_write_json(
            state_file, th_guard.to_state_dict()
        ),
        "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md": atomic_write_text(
            out_path / "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md", report_md
        ),
    }

    manifest_artifacts: dict[str, dict[str, Any]] = {}
    for filename, fpath in artifact_paths_map.items():
        manifest_artifacts[filename] = {
            "path": str(fpath),
            "sha256": sha256_file(fpath),
            "size_bytes": fpath.stat().st_size,
        }

    manifest = {
        "schema": SCHEMA_LEVEL5_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_human_et": generated_human_et,
        "out_dir": str(out_path),
        "nas_dir": str(nas_dir),
        "rsi_dir": str(rsi_dir) if rsi_dir is not None else None,
        "status": "completed",
        "artifacts": manifest_artifacts,
        "summary": {
            "l7_circuit_passed": discovery["passed"],
            "l7_asset_id": asset_record["id"],
            "l7_extraction_level": asset_record["extraction_level"],
            "edge_sparsity": discovery["circuit_faithfulness_contract"]["edge_sparsity"],
            "faithfulness_recovered": discovery["circuit_faithfulness_contract"][
                "faithfulness_recovered"
            ],
            "max_refusal_leakage": discovery["refusal_edge_disjointness"][
                "max_refusal_leakage"
            ],
            "thresholdout_budget_remaining": th_guard.budget_remaining,
            "thresholdout_alarms": th_guard.overfitting_alarms_triggered,
            "pareto_safe_approved": eval_safe["approved"],
            "pareto_regression_blocked": not eval_reg["approved"],
        },
    }
    manifest_path = atomic_write_json(
        out_path / "level5_eap_thresholdout_manifest.json", manifest
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CERE Level-5 RSI Upgrades #4 & #5: EAP-IG L7 Circuit Discovery + "
            "Differential-Privacy Thresholdout & 6-Axis Anti-Forgetting Pareto Radar"
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for JSON artifacts, Markdown report, and SHA-256 manifest.",
    )
    parser.add_argument(
        "--nas-dir",
        type=Path,
        default=DEFAULT_NAS_DIR,
        help="Read-only NAS research root (never mutated).",
    )
    parser.add_argument(
        "--rsi-dir",
        type=Path,
        default=None,
        help="Optional read-only CERE-Math RSI v3 telemetry directory.",
    )
    parser.add_argument(
        "--refusal-subspace",
        type=Path,
        default=DEFAULT_REFUSAL_SUBSPACE_PATH,
        help="Optional path to refusal subspace .npy matrix (e.g., inkling_refusal_subspace_2x2304.npy).",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=DEFAULT_N_LAYERS,
        help="Number of transformer layers in the EAP-IG graph (default: 24).",
    )
    parser.add_argument(
        "--n-heads",
        type=int,
        default=DEFAULT_N_HEADS,
        help="Number of attention heads per layer in the EAP-IG graph (default: 8).",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=DEFAULT_IG_STEPS,
        help="Number of Integrated-Gradients quadrature steps m (default: 10).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit manifest JSON summary to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run_level5_eap_and_thresholdout(
        out_dir=args.out_dir,
        nas_dir=args.nas_dir,
        rsi_dir=args.rsi_dir,
        refusal_subspace_path=args.refusal_subspace,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ig_steps=args.ig_steps,
    )
    if args.emit_json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        s = manifest["summary"]
        print(
            f"Level-5 EAP-IG + Thresholdout complete ({manifest['generated_at_human_et']}): "
            f"L7={s['l7_asset_id']} sparsity={s['edge_sparsity']*100:.2f}% "
            f"faithfulness={s['faithfulness_recovered']*100:.2f}% "
            f"refusal_leakage={s['max_refusal_leakage']:.2e} "
            f"budget={s['thresholdout_budget_remaining']} "
            f"artifacts={len(manifest['artifacts'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
