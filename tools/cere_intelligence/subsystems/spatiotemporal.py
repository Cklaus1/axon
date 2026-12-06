"""cere/spatiotemporal -- Spatial & Temporal Intelligence.

Stdlib + numpy only.  Every timestamp is Eastern Time (America/New_York);
UTC / 'Z' timestamps are never produced.

Sections
--------
1. Spine integration (lazy, with self-contained fallbacks)
2. Spatial engine   (boxes, transforms, distances, segment intersection, topology)
3. Temporal engine  (Allen interval algebra, event ordering, durations, causal lags)
4. Linear space-time probe evaluator (Gurnee & Tegmark, ICLR 2024 style)

Allen-relation convention for zero-length (point) intervals
-----------------------------------------------------------
Classification is a pure function of the four endpoint comparisons
(a.start~b.start, a.end~b.end, a.end~b.start, a.start~b.end), each reduced to
{-1, 0, +1} using ``eps``.  Rules are applied in a fixed priority order:
BEFORE/AFTER, EQUALS, STARTS/STARTED_BY, FINISHES/FINISHED_BY, MEETS/MET_BY,
then OVERLAPS/OVERLAPPED_BY/DURING/CONTAINS.  Every rule has an exact mirror
rule for the swapped pair, so ``classify(b, a) == invert(classify(a, b))``
holds for all valid intervals, including points.  E.g. a point at the end of a
non-degenerate interval FINISHES it (rather than being MET_BY it), and a point
at its start STARTS it.  Two coincident points are EQUALS.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

SUBSYSTEM_NAME = "cere/spatiotemporal"
_ET = ZoneInfo("America/New_York")


def now_et() -> str:
    """Current Eastern Time as '%Y-%m-%d %H:%M:%S %Z' (EST/EDT)."""
    from datetime import datetime

    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


# ---------------------------------------------------------------------------
# 1. Spine integration (lazy; clean fallback when spine is absent)
# ---------------------------------------------------------------------------
def _load_spine() -> Any | None:
    try:
        from tools.cere_intelligence.subsystems import spine  # type: ignore

        return spine
    except ImportError:
        return None


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def to_spine_payload(result: Any, kind: str | None = None) -> dict[str, Any]:
    """Wrap any result object in a JSON-friendly, ET-stamped spine payload."""
    spine = _load_spine()
    fn = getattr(spine, "to_spine_payload", None) if spine is not None else None
    if callable(fn):
        try:
            return fn(SUBSYSTEM_NAME, _jsonable(result))
        except TypeError:
            pass
    return {
        "subsystem": SUBSYSTEM_NAME,
        "kind": kind or type(result).__name__,
        "timestamp_et": now_et(),
        "payload": _jsonable(result),
    }


def register_with_spine(*args: Any, **kwargs: Any) -> bool:
    """Register with the spine if present; harmless no-op (returns False) otherwise."""
    spine = _load_spine()
    fn = getattr(spine, "register_subsystem", None) if spine is not None else None
    if not callable(fn):
        return False
    try:
        try:
            fn(SUBSYSTEM_NAME, *args, **kwargs)
        except TypeError:
            fn(SUBSYSTEM_NAME)
    except Exception:  # a misbehaving spine must never break the engine
        return False
    return True


# ---------------------------------------------------------------------------
# 2. Spatial engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self) -> None:
        _require_finite(self.x, self.y)


@dataclass(frozen=True)
class Point3D:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        _require_finite(self.x, self.y, self.z)


def _require_finite(*vals: float) -> None:
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"non-finite value: {v!r}")


@dataclass(frozen=True)
class BoundingBox2D:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def __post_init__(self) -> None:
        _require_finite(self.min_x, self.min_y, self.max_x, self.max_y)
        if self.min_x > self.max_x or self.min_y > self.max_y:
            raise ValueError("BoundingBox2D requires min <= max on every axis")

    def contains_point(self, p: Point2D) -> bool:
        return self.min_x <= p.x <= self.max_x and self.min_y <= p.y <= self.max_y

    def contains_box(self, other: "BoundingBox2D") -> bool:
        return (self.min_x <= other.min_x and other.max_x <= self.max_x
                and self.min_y <= other.min_y and other.max_y <= self.max_y)

    def intersects(self, other: "BoundingBox2D", include_boundary: bool = True) -> bool:
        if include_boundary:
            return (self.min_x <= other.max_x and other.min_x <= self.max_x
                    and self.min_y <= other.max_y and other.min_y <= self.max_y)
        return (self.min_x < other.max_x and other.min_x < self.max_x
                and self.min_y < other.max_y and other.min_y < self.max_y)

    def area(self) -> float:
        return (self.max_x - self.min_x) * (self.max_y - self.min_y)


@dataclass(frozen=True)
class BoundingBox3D:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    def __post_init__(self) -> None:
        _require_finite(self.min_x, self.min_y, self.min_z, self.max_x, self.max_y, self.max_z)
        if self.min_x > self.max_x or self.min_y > self.max_y or self.min_z > self.max_z:
            raise ValueError("BoundingBox3D requires min <= max on every axis")

    def contains_point(self, p: Point3D) -> bool:
        return (self.min_x <= p.x <= self.max_x and self.min_y <= p.y <= self.max_y
                and self.min_z <= p.z <= self.max_z)

    def contains_box(self, other: "BoundingBox3D") -> bool:
        return (self.min_x <= other.min_x and other.max_x <= self.max_x
                and self.min_y <= other.min_y and other.max_y <= self.max_y
                and self.min_z <= other.min_z and other.max_z <= self.max_z)

    def intersects(self, other: "BoundingBox3D", include_boundary: bool = True) -> bool:
        if include_boundary:
            return (self.min_x <= other.max_x and other.min_x <= self.max_x
                    and self.min_y <= other.max_y and other.min_y <= self.max_y
                    and self.min_z <= other.max_z and other.min_z <= self.max_z)
        return (self.min_x < other.max_x and other.min_x < self.max_x
                and self.min_y < other.max_y and other.min_y < self.max_y
                and self.min_z < other.max_z and other.min_z < self.max_z)

    def volume(self) -> float:
        return ((self.max_x - self.min_x) * (self.max_y - self.min_y)
                * (self.max_z - self.min_z))


@dataclass(frozen=True)
class Segment2D:
    start: Point2D
    end: Point2D


# ---- coordinate transforms -------------------------------------------------
def translate_2d(pt: Point2D, dx: float, dy: float) -> Point2D:
    return Point2D(pt.x + dx, pt.y + dy)


def translate_3d(pt: Point3D, dx: float, dy: float, dz: float) -> Point3D:
    return Point3D(pt.x + dx, pt.y + dy, pt.z + dz)


def rotation_matrix_2d(angle_rad: float) -> np.ndarray:
    _require_finite(angle_rad)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def rotate_2d(pt: Point2D, angle_rad: float, origin: Point2D | None = None) -> Point2D:
    ox, oy = (0.0, 0.0) if origin is None else (origin.x, origin.y)
    r = rotation_matrix_2d(angle_rad) @ np.array([pt.x - ox, pt.y - oy], dtype=float)
    return Point2D(float(r[0]) + ox, float(r[1]) + oy)


def rotation_matrix_3d(axis: str | tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """3x3 rotation about 'x'/'y'/'z' or an arbitrary non-zero axis (Rodrigues)."""
    _require_finite(angle_rad)
    if isinstance(axis, str):
        key = axis.strip().lower()
        units = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        if key not in units:
            raise ValueError(f"invalid axis {axis!r}; expected 'x', 'y', 'z' or a 3-vector")
        vec = np.array(units[key], dtype=float)
    else:
        try:
            vec = np.asarray(axis, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid axis {axis!r}") from exc
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"invalid axis {axis!r}; need 3 finite components")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            raise ValueError("rotation axis must be a non-zero vector")
        vec = vec / norm
    kx, ky, kz = vec
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def rotate_3d(pt: Point3D, axis: str | tuple[float, float, float], angle_rad: float,
              origin: Point3D | None = None) -> Point3D:
    o = np.zeros(3) if origin is None else np.array([origin.x, origin.y, origin.z], dtype=float)
    v = np.array([pt.x, pt.y, pt.z], dtype=float) - o
    r = rotation_matrix_3d(axis, angle_rad) @ v + o
    return Point3D(float(r[0]), float(r[1]), float(r[2]))


def compose_affine_3d(rotation: np.ndarray, translation: tuple[float, float, float]) -> np.ndarray:
    R = np.asarray(rotation, dtype=float)
    t = np.asarray(translation, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("rotation must be 3x3")
    if t.shape != (3,):
        raise ValueError("translation must have 3 components")
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def apply_affine_3d(pt: Point3D, matrix_4x4: np.ndarray) -> Point3D:
    M = np.asarray(matrix_4x4, dtype=float)
    if M.shape != (4, 4):
        raise ValueError("matrix must be 4x4")
    r = M @ np.array([pt.x, pt.y, pt.z, 1.0])
    w = r[3]
    if w != 1.0 and abs(w) > 1e-15:
        r = r / w
    return Point3D(float(r[0]), float(r[1]), float(r[2]))


# ---- distances -------------------------------------------------------------
def _coords(p1: Any, p2: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if isinstance(p1, Point2D) and isinstance(p2, Point2D):
        return (p1.x, p1.y), (p2.x, p2.y)
    if isinstance(p1, Point3D) and isinstance(p2, Point3D):
        return (p1.x, p1.y, p1.z), (p2.x, p2.y, p2.z)
    raise TypeError(f"points must both be Point2D or both Point3D, got "
                    f"{type(p1).__name__} and {type(p2).__name__}")


def euclidean_distance(p1: Point2D | Point3D, p2: Point2D | Point3D) -> float:
    a, b = _coords(p1, p2)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan_distance(p1: Point2D | Point3D, p2: Point2D | Point3D) -> float:
    a, b = _coords(p1, p2)
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def geodesic_distance_km(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float,
                         radius_km: float = 6371.0088) -> float:
    """Great-circle distance by the Haversine formula."""
    _require_finite(lat1_deg, lon1_deg, lat2_deg, lon2_deg, radius_km)
    for lat in (lat1_deg, lat2_deg):
        if not -90.0 <= lat <= 90.0:
            raise ValueError(f"latitude out of range [-90, 90]: {lat}")
    for lon in (lon1_deg, lon2_deg):
        if not -180.0 <= lon <= 180.0:
            raise ValueError(f"longitude out of range [-180, 180]: {lon}")
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    p1, p2 = math.radians(lat1_deg), math.radians(lat2_deg)
    dphi = p2 - p1
    dlmb = math.radians(lon2_deg - lon1_deg)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    h = min(1.0, max(0.0, h))
    return 2.0 * radius_km * math.asin(math.sqrt(h))


# ---- segment intersection --------------------------------------------------
@dataclass(frozen=True)
class SegmentIntersectionResult:
    intersects: bool
    kind: str  # 'none' | 'proper' | 'endpoint' | 'collinear_overlap'
    point: Point2D | None = None


_NO_HIT = SegmentIntersectionResult(False, "none", None)


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_segment_distance(p: Point2D, a: Point2D, b: Point2D) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    L2 = dx * dx + dy * dy
    if L2 == 0.0:
        return math.hypot(p.x - a.x, p.y - a.y)
    t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / L2
    t = min(1.0, max(0.0, t))
    return math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))


def segments_intersect_2d(s1: Segment2D, s2: Segment2D, eps: float = 1e-9) -> SegmentIntersectionResult:
    """Classify the intersection of two segments (distance tolerance ``eps``).

    kinds: 'none', 'proper' (interior crossing), 'endpoint' (touch at an
    endpoint of either segment, or single-point collinear contact, or a
    degenerate point segment lying on the other), 'collinear_overlap'
    (positive-length overlap; point = midpoint of the overlap).
    """
    p, p2, q, q2 = s1.start, s1.end, s2.start, s2.end
    rx, ry = p2.x - p.x, p2.y - p.y
    sx, sy = q2.x - q.x, q2.y - q.y
    lr, ls = math.hypot(rx, ry), math.hypot(sx, sy)
    deg1, deg2 = lr <= eps, ls <= eps

    if deg1 and deg2:
        if math.hypot(p.x - q.x, p.y - q.y) <= eps:
            return SegmentIntersectionResult(True, "endpoint", Point2D((p.x + q.x) / 2, (p.y + q.y) / 2))
        return _NO_HIT
    if deg1:
        if _point_segment_distance(p, q, q2) <= eps:
            return SegmentIntersectionResult(True, "endpoint", Point2D(p.x, p.y))
        return _NO_HIT
    if deg2:
        if _point_segment_distance(q, p, p2) <= eps:
            return SegmentIntersectionResult(True, "endpoint", Point2D(q.x, q.y))
        return _NO_HIT

    denom = _cross(rx, ry, sx, sy)
    qpx, qpy = q.x - p.x, q.y - p.y
    if abs(denom) <= eps * lr * ls:  # parallel (angle ~ eps)
        if abs(_cross(qpx, qpy, rx, ry)) / lr > eps:
            return _NO_HIT  # parallel, distinct lines
        r2 = lr * lr
        ta = (qpx * rx + qpy * ry) / r2
        tb = ((q2.x - p.x) * rx + (q2.y - p.y) * ry) / r2
        lo, hi = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
        tol = eps / lr
        if lo > hi + tol:
            return _NO_HIT
        if hi - lo <= tol:
            t = min(1.0, max(0.0, (lo + hi) / 2))
            return SegmentIntersectionResult(True, "endpoint", Point2D(p.x + t * rx, p.y + t * ry))
        t = (lo + hi) / 2
        return SegmentIntersectionResult(True, "collinear_overlap", Point2D(p.x + t * rx, p.y + t * ry))

    t = _cross(qpx, qpy, sx, sy) / denom
    u = _cross(qpx, qpy, rx, ry) / denom
    tt, tu = eps / lr, eps / ls
    if t < -tt or t > 1 + tt or u < -tu or u > 1 + tu:
        return _NO_HIT
    t = min(1.0, max(0.0, t))
    pt = Point2D(p.x + t * rx, p.y + t * ry)
    at_end = (t <= tt or t >= 1 - tt or u <= tu or u >= 1 - tu)
    return SegmentIntersectionResult(True, "endpoint" if at_end else "proper", pt)


# ---- topological adjacency -------------------------------------------------
class TopologicalGraph:
    """Small node/edge graph with deterministic (insertion / sorted) iteration."""

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self._adj: dict[str, dict[str, None]] = {}

    def add_node(self, node: str) -> None:
        self._adj.setdefault(node, {})

    def add_edge(self, u: str, v: str) -> None:
        self.add_node(u)
        self.add_node(v)
        self._adj[u][v] = None
        if not self.directed:
            self._adj[v][u] = None

    def nodes(self) -> list[str]:
        return list(self._adj)

    def neighbors(self, u: str) -> list[str]:
        if u not in self._adj:
            raise KeyError(f"unknown node {u!r}")
        return sorted(self._adj[u])

    def are_adjacent(self, u: str, v: str) -> bool:
        return u in self._adj and v in self._adj[u]

    def connected_components(self) -> list[list[str]]:
        """Connected components (weakly connected if directed); each sorted, list sorted."""
        undirected: dict[str, set[str]] = {n: set() for n in self._adj}
        for u, outs in self._adj.items():
            for v in outs:
                undirected[u].add(v)
                undirected[v].add(u)
        seen: set[str] = set()
        comps: list[list[str]] = []
        for n in self._adj:
            if n in seen:
                continue
            seen.add(n)
            stack, comp = [n], []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in undirected[cur]:
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            comps.append(sorted(comp))
        comps.sort(key=lambda c: c[0])
        return comps

    def shortest_path(self, src: str, dst: str) -> list[str] | None:
        """Fewest-hop path (BFS, ties broken by sorted neighbor order) or None."""
        if src not in self._adj or dst not in self._adj:
            return None
        if src == dst:
            return [src]
        prev: dict[str, str] = {}
        seen = {src}
        dq = deque([src])
        while dq:
            cur = dq.popleft()
            for nb in sorted(self._adj[cur]):
                if nb in seen:
                    continue
                seen.add(nb)
                prev[nb] = cur
                if nb == dst:
                    path = [dst]
                    while path[-1] != src:
                        path.append(prev[path[-1]])
                    return path[::-1]
                dq.append(nb)
        return None

    def adjacency_matrix(self) -> tuple[list[str], np.ndarray]:
        order = self.nodes()
        idx = {n: i for i, n in enumerate(order)}
        M = np.zeros((len(order), len(order)), dtype=int)
        for u, outs in self._adj.items():
            for v in outs:
                M[idx[u], idx[v]] = 1
        return order, M

    @classmethod
    def from_bounding_boxes(cls, boxes: dict[str, BoundingBox2D],
                            touch_is_adjacent: bool = True) -> "TopologicalGraph":
        g = cls(directed=False)
        keys = list(boxes)
        for k in keys:
            g.add_node(k)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if boxes[a].intersects(boxes[b], include_boundary=touch_is_adjacent):
                    g.add_edge(a, b)
        return g


# ---------------------------------------------------------------------------
# 3. Temporal engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeInterval:
    event_id: str
    start: float
    end: float

    def __post_init__(self) -> None:
        _require_finite(self.start, self.end)
        if self.start > self.end:
            raise ValueError(f"interval {self.event_id!r}: start > end")


class AllenRelation(str, Enum):
    BEFORE = "before"
    AFTER = "after"
    MEETS = "meets"
    MET_BY = "met_by"
    OVERLAPS = "overlaps"
    OVERLAPPED_BY = "overlapped_by"
    STARTS = "starts"
    STARTED_BY = "started_by"
    DURING = "during"
    CONTAINS = "contains"
    FINISHES = "finishes"
    FINISHED_BY = "finished_by"
    EQUALS = "equals"


_ALLEN_INVERSE = {
    AllenRelation.BEFORE: AllenRelation.AFTER,
    AllenRelation.AFTER: AllenRelation.BEFORE,
    AllenRelation.MEETS: AllenRelation.MET_BY,
    AllenRelation.MET_BY: AllenRelation.MEETS,
    AllenRelation.OVERLAPS: AllenRelation.OVERLAPPED_BY,
    AllenRelation.OVERLAPPED_BY: AllenRelation.OVERLAPS,
    AllenRelation.STARTS: AllenRelation.STARTED_BY,
    AllenRelation.STARTED_BY: AllenRelation.STARTS,
    AllenRelation.DURING: AllenRelation.CONTAINS,
    AllenRelation.CONTAINS: AllenRelation.DURING,
    AllenRelation.FINISHES: AllenRelation.FINISHED_BY,
    AllenRelation.FINISHED_BY: AllenRelation.FINISHES,
    AllenRelation.EQUALS: AllenRelation.EQUALS,
}


def invert_allen_relation(rel: AllenRelation) -> AllenRelation:
    return _ALLEN_INVERSE[AllenRelation(rel)]


def _cmp(x: float, y: float, eps: float) -> int:
    d = x - y
    if d > eps:
        return 1
    if d < -eps:
        return -1
    return 0


def classify_allen_relation(a: TimeInterval, b: TimeInterval, eps: float = 1e-9) -> AllenRelation:
    """Allen relation of ``a`` with respect to ``b`` (see module docstring for points)."""
    ss = _cmp(a.start, b.start, eps)
    ee = _cmp(a.end, b.end, eps)
    esb = _cmp(a.end, b.start, eps)    # a.end vs b.start
    seb = _cmp(a.start, b.end, eps)    # a.start vs b.end
    if esb < 0:
        return AllenRelation.BEFORE
    if seb > 0:
        return AllenRelation.AFTER
    if ss == 0 and ee == 0:
        return AllenRelation.EQUALS
    if ss == 0:
        return AllenRelation.STARTS if ee < 0 else AllenRelation.STARTED_BY
    if ee == 0:
        return AllenRelation.FINISHES if ss > 0 else AllenRelation.FINISHED_BY
    if ss < 0 and ee < 0:
        return AllenRelation.MEETS if esb == 0 else AllenRelation.OVERLAPS
    if ss > 0 and ee > 0:
        return AllenRelation.MET_BY if seb == 0 else AllenRelation.OVERLAPPED_BY
    if ss > 0 and ee < 0:
        return AllenRelation.DURING
    return AllenRelation.CONTAINS  # ss < 0 and ee > 0


def allen_relation_matrix(intervals: list[TimeInterval],
                          eps: float = 1e-9) -> dict[tuple[str, str], AllenRelation]:
    ids = [iv.event_id for iv in intervals]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate event_id in intervals")
    out: dict[tuple[str, str], AllenRelation] = {}
    for a in intervals:
        for b in intervals:
            if a is not b:
                out[(a.event_id, b.event_id)] = classify_allen_relation(a, b, eps)
    return out


@dataclass(frozen=True)
class TemporalConstraint:
    before_id: str
    after_id: str
    min_gap: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        _require_finite(self.min_gap)


@dataclass
class EventOrderResult:
    consistent: bool
    ordered_events: list[str]
    contradiction_cycle: list[str]
    evaluated_at_et: str = field(default_factory=now_et)


def topological_order_events(events: list[str],
                             constraints: list[TemporalConstraint]) -> EventOrderResult:
    """Deterministic Kahn ordering (smallest id first among ready events).

    ``min_gap`` does not affect ordering.  On a cycle (self-loops included)
    returns consistent=False, ordered_events=[] and a closed path [v0,...,v0].
    Constraints naming events outside ``events`` raise ValueError.
    """
    nodes = list(dict.fromkeys(events))
    known = set(nodes)
    succ: dict[str, set[str]] = {n: set() for n in nodes}
    pred: dict[str, set[str]] = {n: set() for n in nodes}
    for c in constraints:
        for ev in (c.before_id, c.after_id):
            if ev not in known:
                raise ValueError(f"constraint references unknown event {ev!r}")
        succ[c.before_id].add(c.after_id)
        pred[c.after_id].add(c.before_id)
    indeg = {n: len(pred[n]) for n in nodes}
    heap = [n for n in nodes if indeg[n] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        n = heapq.heappop(heap)
        order.append(n)
        for m in sorted(succ[n]):
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(heap, m)
    if len(order) == len(nodes):
        return EventOrderResult(True, order, [])
    remaining = {n for n in nodes if indeg[n] > 0}
    # every remaining node has a remaining predecessor: walk back until a repeat
    cur = min(remaining)
    walk: list[str] = []
    pos: dict[str, int] = {}
    while cur not in pos:
        pos[cur] = len(walk)
        walk.append(cur)
        cur = min(p for p in pred[cur] if p in remaining)
    back = walk[pos[cur]:]          # predecessor-ordered cycle
    fwd = back[::-1]                # forward order
    start = fwd.index(min(fwd))
    fwd = fwd[start:] + fwd[:start]
    return EventOrderResult(False, [], fwd + [fwd[0]])


def interval_duration(iv: TimeInterval) -> float:
    return iv.end - iv.start


def overlap_duration(a: TimeInterval, b: TimeInterval) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def gap_duration(a: TimeInterval, b: TimeInterval) -> float:
    """Empty time between the intervals (0.0 when they overlap or touch)."""
    return max(0.0, max(a.start, b.start) - min(a.end, b.end))


def union_coverage_duration(intervals: list[TimeInterval]) -> float:
    if not intervals:
        return 0.0
    total = 0.0
    cs, ce = None, None
    for iv in sorted(intervals, key=lambda i: (i.start, i.end)):
        if cs is None:
            cs, ce = iv.start, iv.end
        elif iv.start <= ce:
            ce = max(ce, iv.end)
        else:
            total += ce - cs
            cs, ce = iv.start, iv.end
    return total + (ce - cs)


def total_span(intervals: list[TimeInterval]) -> float:
    if not intervals:
        return 0.0
    return max(i.end for i in intervals) - min(i.start for i in intervals)


_ANCHORS = ("start_to_start", "end_to_start")


@dataclass(frozen=True)
class CausalLagRule:
    cause_id: str
    effect_id: str
    min_lag: float = 0.0
    max_lag: float | None = None
    anchor: str = "start_to_start"

    def __post_init__(self) -> None:
        if self.anchor not in _ANCHORS:
            raise ValueError(f"anchor must be one of {_ANCHORS}, got {self.anchor!r}")
        _require_finite(self.min_lag)
        if self.max_lag is not None:
            _require_finite(self.max_lag)
            if self.max_lag < self.min_lag:
                raise ValueError("max_lag must be >= min_lag")


@dataclass(frozen=True)
class CausalLagViolation:
    rule: CausalLagRule
    observed_lag: float
    message: str


@dataclass
class CausalLagReport:
    consistent: bool
    checked_rules: int
    violations: list[CausalLagViolation]
    evaluated_at_et: str = field(default_factory=now_et)


def verify_causal_lag(intervals: dict[str, TimeInterval], rules: list[CausalLagRule],
                      eps: float = 1e-9) -> CausalLagReport:
    """Check lag = effect.start - (cause.start | cause.end) against [min_lag, max_lag]."""
    violations: list[CausalLagViolation] = []
    for rule in rules:
        missing = [e for e in (rule.cause_id, rule.effect_id) if e not in intervals]
        if missing:
            violations.append(CausalLagViolation(
                rule, math.nan, f"missing event id(s): {', '.join(repr(m) for m in missing)}"))
            continue
        cause, effect = intervals[rule.cause_id], intervals[rule.effect_id]
        origin = cause.start if rule.anchor == "start_to_start" else cause.end
        lag = effect.start - origin
        if lag < rule.min_lag - eps:
            violations.append(CausalLagViolation(
                rule, lag, f"lag {lag:g} below min_lag {rule.min_lag:g} "
                           f"({rule.cause_id}->{rule.effect_id}, {rule.anchor})"))
        elif rule.max_lag is not None and lag > rule.max_lag + eps:
            violations.append(CausalLagViolation(
                rule, lag, f"lag {lag:g} above max_lag {rule.max_lag:g} "
                           f"({rule.cause_id}->{rule.effect_id}, {rule.anchor})"))
    return CausalLagReport(not violations, len(rules), violations)


# ---------------------------------------------------------------------------
# 4. Linear space-time probe evaluator
# ---------------------------------------------------------------------------
@dataclass
class SpaceTimeProbeResult:
    r2_train: float
    r2_test: float
    r2_ood: float | None
    rmse_test: float
    mae_test: float
    rmse_ood: float | None
    weights: np.ndarray      # (D,) for 1-D targets, (D, T) for 2-D targets
    intercept: np.ndarray    # (1,) for 1-D targets, (T,) for 2-D targets
    alpha: float
    generalization_gap: float  # r2_train - r2_test
    probe_domain: str
    evaluated_at_et: str = field(default_factory=now_et)


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-300:
        return 1.0 if ss_res <= 1e-300 else 0.0
    return 1.0 - ss_res / ss_tot


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y - pred) ** 2)))


def _mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y - pred)))


def fit_linear_spacetime_probe(activations: np.ndarray, targets: np.ndarray, alpha: float = 1.0,
                               test_fraction: float = 0.2, ood_mask: np.ndarray | None = None,
                               seed: int = 42, probe_domain: str = "spacetime") -> SpaceTimeProbeResult:
    """Ridge probe from activations (N, D) to space/time targets (N,) or (N, T).

    Rows flagged by ``ood_mask`` are excluded from training and from the ID
    test split and are scored separately.  X and y are centered on the train
    split so the ridge penalty never shrinks the intercept.
    """
    X = np.asarray(activations, dtype=float)
    y_raw = np.asarray(targets, dtype=float)
    if X.ndim != 2:
        raise ValueError("activations must be 2-D (N, D)")
    if y_raw.ndim not in (1, 2):
        raise ValueError("targets must be 1-D (N,) or 2-D (N, T)")
    n, d = X.shape
    if y_raw.shape[0] != n:
        raise ValueError(f"activations has {n} rows but targets has {y_raw.shape[0]}")
    if d == 0 or n == 0:
        raise ValueError("activations must be non-empty")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y_raw))):
        raise ValueError("activations and targets must be finite")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and >= 0")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    one_d = y_raw.ndim == 1
    Y = y_raw.reshape(n, 1) if one_d else y_raw
    if ood_mask is None:
        ood = np.zeros(n, dtype=bool)
    else:
        ood = np.asarray(ood_mask, dtype=bool)
        if ood.shape != (n,):
            raise ValueError(f"ood_mask must have shape ({n},)")
    id_idx = np.flatnonzero(~ood)
    ood_idx = np.flatnonzero(ood)
    n_id = len(id_idx)
    if n_id < 2:
        raise ValueError("need at least 2 in-distribution rows for train/test splits")
    perm = np.random.default_rng(seed).permutation(id_idx)
    n_test = min(n_id - 1, max(1, int(round(n_id * test_fraction))))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("empty train or test split")

    Xtr, Ytr = X[train_idx], Y[train_idx]
    x_mean, y_mean = Xtr.mean(axis=0), Ytr.mean(axis=0)
    Xc, Yc = Xtr - x_mean, Ytr - y_mean
    gram = Xc.T @ Xc + alpha * np.eye(d)
    rhs = Xc.T @ Yc
    try:
        if alpha == 0.0:
            # tiny jitter keeps exactly-singular Gram matrices solvable
            gram = gram + 1e-12 * max(1.0, float(np.trace(gram)) / d) * np.eye(d)
        W = np.linalg.solve(gram, rhs)
        if not np.all(np.isfinite(W)):
            raise np.linalg.LinAlgError("non-finite solution")
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    b = y_mean - x_mean @ W

    def predict(idx: np.ndarray) -> np.ndarray:
        return X[idx] @ W + b

    p_tr, p_te = predict(train_idx), predict(test_idx)
    r2_train, r2_test = _r2(Ytr, p_tr), _r2(Y[test_idx], p_te)
    r2_ood = rmse_ood = None
    if len(ood_idx):
        p_o = predict(ood_idx)
        r2_ood, rmse_ood = _r2(Y[ood_idx], p_o), _rmse(Y[ood_idx], p_o)
    return SpaceTimeProbeResult(
        r2_train=r2_train, r2_test=r2_test, r2_ood=r2_ood,
        rmse_test=_rmse(Y[test_idx], p_te), mae_test=_mae(Y[test_idx], p_te),
        rmse_ood=rmse_ood,
        weights=W[:, 0].copy() if one_d else W, intercept=b.copy(),
        alpha=float(alpha), generalization_gap=r2_train - r2_test,
        probe_domain=probe_domain,
    )


__all__ = [n for n in dir() if not n.startswith("_") and n not in
           {"annotations", "heapq", "math", "deque", "dataclass", "field", "fields",
            "is_dataclass", "Enum", "Any", "ZoneInfo", "np"}]
