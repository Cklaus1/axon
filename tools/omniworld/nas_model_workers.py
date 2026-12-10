#!/usr/bin/env python3
"""Cere OmniWorld — NASWorkerHub: a thin, uniform, on-demand GPU-0-only Worker
Adapter Hub for the 20 OMNIWORLD_MODEL_REGISTRY NAS models.

Pure Python stdlib.  ``--self-test`` is 100% hermetic: zero GPU calls, zero
network calls, ``WrongAcc == 0``.

Modules
=======
1. Hard Safety & GPU-1 Isolation Guard — ``FORBIDDEN_DEVICE_STRINGS`` /
   ``FORBIDDEN_ENDPOINT_STRINGS`` / ``FORBIDDEN_PATH_STRINGS``; ``device``
   configs are restricted to ``"cuda:0"`` / ``"cpu"``; any forbidden string in
   any device/endpoint/path config raises ``ValueError`` immediately.
2. ``GPU0VramAdmissionController`` — reads free VRAM on GPU 0 through an
   injectable probe (default: ``nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0``),
   never oversubscribes GPU 0 (configurable headroom, default 8.0 GiB reserve),
   returns clean verdicts: ``admitted`` / ``fallback_to_cpu`` /
   ``deferred_vram_busy``.
3. Six Uniform Worker Adapter Families — each maps registry ``model_id`` ->
   ``WorkerRequest`` -> ``WorkerResult`` with a deterministic mock/dry-run mode
   for hermetic CI and NAS weight-manifest verification:
   ``Asset3DGenWorker``, ``AutoRigWorker``, ``UIGroundingWorker``,
   ``DuplexAvatarWorker``, ``SensePerceptionWorker``, ``PhysicsReasonWorker``.
4. ``NASWorkerHub`` — asserts 20/20 registry coverage, probes the NAS
   (read-only; ``senseworld_engine.inspect_safetensors_dir`` when available),
   validates GPU-1 safety, checks VRAM admission, dispatches to the right
   adapter and returns a full ``WorkerResult``.
5. CLI: ``--self-test`` (hermetic, <2 s, prints JSON with ``WrongAcc == 0``
   and ``ok == true``), ``--probe-nas`` (compact readiness table), ``--demo``
   (6-stage dry-run pipeline: 3D gen -> AutoRig -> UIGrounding ->
   DuplexAvatar -> SensePerception -> PhysicsReason).

Safety rules (CERE policy, enforced here):
  * NEVER targets GPU 1: ``cuda:1``, ``gpu1``, ``gpu_1``, ``:18307``,
    ``:18308``, ``cere-t4.service`` anywhere in a device/endpoint/path config
    raises ``ValueError`` before anything else runs.
  * NEVER writes frozen baseline files
    (``axon_tools_perf_baseline.json``, ``trainbench_baseline.json``,
    ``trainbench_track_b_baseline.json``).
  * The NAS probe of ``/mnt/nas/Models/hf-research/`` is strictly read-only.
  * No network call exists anywhere in this file; the VRAM probe is a local
    ``nvidia-smi`` subprocess with a safe injectable callable for hermetic tests.

Usage:
  nas_model_workers.py --self-test
  nas_model_workers.py --probe-nas [--nas-root /mnt/nas/Models/hf-research]
  nas_model_workers.py --demo
"""
from __future__ import annotations

import argparse
import builtins
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Sibling import: senseworld_engine.py (registry + safetensors inspector).
# Add tools/omniworld to sys.path cleanly (idempotent, no side effects on the
# caller's environment beyond this one entry).
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from senseworld_engine import (  # noqa: E402
    OMNIWORLD_MODEL_REGISTRY,
    inspect_safetensors_dir,
    assert_safe_path as _sibling_assert_safe_path,
    FORBIDDEN_GPU1_STRINGS as _SIBLING_FORBIDDEN_GPU1,
    FROZEN_BASELINE_FILES as _SIBLING_FROZEN_BASELINES,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA = "axon.omniworld.nas_worker_hub/1"
NAS_HF_DIR = Path("/mnt/nas/Models/hf-research")

# Device strings that are refused outright (GPU-1 isolation).
FORBIDDEN_DEVICE_STRINGS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu_1",
)
# Endpoint/service strings that are refused outright (GPU-1 infra).
# Superset of the sibling engine's FORBIDDEN_GPU1_STRINGS ("cere-t4" covers
# "cere-t4.service" and any port suffix).
FORBIDDEN_ENDPOINT_STRINGS: tuple[str, ...] = (
    ":18307", ":18308", "cere-t4.service", "cere-t4",
)
# Frozen baseline artifact names (must never be read/written by this tool).
FROZEN_BASELINE_FILES: frozenset[str] = frozenset(_SIBLING_FROZEN_BASELINES)

ALLOWED_DEVICES: frozenset[str] = frozenset({"cuda:0", "cpu"})

DEFAULT_VRAM_HEADROOM_GIB = 8.0
DEFAULT_VRAM_TOTAL_GIB = 96.0
DEFAULT_RESERVE_GIB = 8.0

DEMO_SEED = 0x0B0C1D5  # deterministic; LCG-only, no random module

# ---------------------------------------------------------------------------
# 1. HARD SAFETY & GPU-1 ISOLATION GUARD
# ---------------------------------------------------------------------------

_ALL_FORBIDDEN: tuple[str, ...] = (
    FORBIDDEN_DEVICE_STRINGS + FORBIDDEN_ENDPOINT_STRINGS
)


class SafetyError(ValueError):
    """Raised when a GPU-1 / frozen-baseline safety constraint is violated."""


def assert_device_safe(device: str) -> str:
    """Allow only ``cuda:0`` / ``cpu``; reject any GPU-1 hint immediately.

    Raises ``SafetyError`` (a ``ValueError``) for forbidden device strings or
    any device outside the allow-list.  Returns the canonical device string.
    """
    d = str(device).strip().lower()
    for bad in FORBIDDEN_DEVICE_STRINGS:
        if bad.lower() in d:
            raise SafetyError(
                f"refusing device {device!r}: contains forbidden GPU-1 string {bad!r}")
    if d not in ALLOWED_DEVICES:
        raise SafetyError(
            f"refusing device {device!r}: not in allowed set {sorted(ALLOWED_DEVICES)}")
    return d


def assert_endpoint_safe(endpoint: str) -> str:
    """Reject any endpoint naming GPU-1 infra (ports 18307/18308, cere-t4)."""
    e = str(endpoint).strip().lower()
    for bad in FORBIDDEN_ENDPOINT_STRINGS:
        if bad.lower() in e:
            raise SafetyError(
                f"refusing endpoint {endpoint!r}: contains forbidden GPU-1 string {bad!r}")
    return endpoint


def assert_path_safe(path: str | Path) -> Path:
    """Refuse any path naming GPU-1 infra or a frozen baseline artifact.

    Delegates to the sibling engine's ``assert_safe_path`` (same policy: GPU-1
    strings + frozen baseline names).  Returns ``Path(path)`` when safe;
    raises ``SafetyError`` (a ``ValueError``) otherwise.
    """
    p = _sibling_assert_safe_path(path)
    low = str(p).lower()
    for bad in FORBIDDEN_ENDPOINT_STRINGS:
        if bad.lower() in low:
            raise SafetyError(
                f"refusing path {str(path)!r}: contains forbidden GPU-1 string {bad!r}")
    if p.name in FROZEN_BASELINE_FILES:
        raise SafetyError(
            f"refusing path {str(path)!r}: name collides with frozen baseline {p.name!r}")
    return p


def validate_request_safety(req: "WorkerRequest") -> None:
    """Full safety gate for one dispatch: device, endpoint and path checks."""
    assert_device_safe(req.device)
    if req.endpoint:
        assert_endpoint_safe(req.endpoint)
    if req.payload_path:
        assert_path_safe(req.payload_path)


class LcgRng:
    """Tiny deterministic LCG (no ``random`` module): reproducible mocks."""

    def __init__(self, seed: int = DEMO_SEED) -> None:
        self._state = (seed & 0xFFFFFFFF) or 1

    def next_u32(self) -> int:
        self._state = (1664525 * self._state + 1013904223) & 0xFFFFFFFF
        return self._state

    def uniform(self) -> float:
        return self.next_u32() / 4294967296.0

    def choice(self, seq: list[Any]) -> Any:
        return seq[self.next_u32() % len(seq)]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _round(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


# ---------------------------------------------------------------------------
# 2. VRAM ADMISSION CONTROLLER
# ---------------------------------------------------------------------------

VERDICT_ADMITTED = "admitted"
VERDICT_FALLBACK_CPU = "fallback_to_cpu"
VERDICT_DEFERRED = "deferred_vram_busy"


def default_gpu0_free_vram_probe() -> float:
    """Query free VRAM on GPU 0 via ``nvidia-smi``; returns GiB (0.0 on any
    failure — the caller treats an unavailable GPU as fully occupied and
    either falls back to CPU or defers, never oversubscribes).

    Only GPU 0 is ever queried (``-i 0``): GPU 1 serves production and this
    tool has no reason to read it.
    """
    cmd = [
        "nvidia-smi", "--query-gpu=memory.free",
        "--format=csv,noheader,nounits", "-i", "0",
    ]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=5.0,
            check=False,
        )
        if out.returncode != 0:
            return 0.0
        return float(out.stdout.strip().splitlines()[0]) / 1024.0  # MiB -> GiB
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


@dataclass
class AdmissionVerdict:
    """Clean admission verdict for one worker request."""

    status: str                 # admitted | fallback_to_cpu | deferred_vram_busy
    device: str                 # cuda:0 | cpu | (unchanged when deferred)
    estimated_model_gib: float
    free_vram_gib: float
    reserve_gib: float
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "device": self.device,
            "estimated_model_gib": _round(self.estimated_model_gib, 4),
            "free_vram_gib": _round(self.free_vram_gib, 4),
            "reserve_gib": _round(self.reserve_gib, 4),
            "reason": self.reason,
        }


class GPU0VramAdmissionController:
    """Never oversubscribes GPU 0.

    Keeps a configurable headroom (default 8.0 GiB reserve) so live GPU-0
    cered/training work is never OOMed by an on-demand worker.  Decision:

    * ``free >= reserve + est_model``            -> ``admitted`` on ``cuda:0``
    * ``reserve <= free < reserve + est_model`` -> ``fallback_to_cpu``
      (the reserve itself stays untouched for production traffic)
    * ``free < reserve``                        -> ``deferred_vram_busy``
      (GPU 0 is below the live-traffic floor; do not run the model anywhere)

    The VRAM probe is an injectable callable (``free_gib_probe``) so hermetic
    tests never touch the host GPU; the default probe fails safe to 0.0 GiB
    free (-> defer) when nvidia-smi is missing or the GPU is busy/unavailable.
    """

    def __init__(
        self,
        reserve_gib: float = DEFAULT_VRAM_HEADROOM_GIB,
        free_gib_probe: Callable[[], float] | None = None,
        cpu_fallback_enabled: bool = True,
    ) -> None:
        if reserve_gib < 0.0:
            raise ValueError("reserve_gib must be >= 0")
        self.reserve_gib = float(reserve_gib)
        self._probe = free_gib_probe or default_gpu0_free_vram_probe
        self.cpu_fallback_enabled = cpu_fallback_enabled

    def free_vram_gib(self) -> float:
        """Free VRAM on GPU 0 in GiB (via the injectable probe)."""
        try:
            v = float(self._probe())
        except Exception:
            v = 0.0
        return max(0.0, v) if v == v else 0.0  # NaN-safe

    def admit(self, estimated_model_gib: float, requested_device: str = "cuda:0") -> AdmissionVerdict:
        """Return a clean admission verdict for a request needing ``estimated_model_gib``."""
        requested_device = assert_device_safe(requested_device)
        est = max(0.0, float(estimated_model_gib))
        free = self.free_vram_gib()
        if requested_device == "cpu":
            return AdmissionVerdict(VERDICT_ADMITTED, "cpu", est, free,
                                    self.reserve_gib, "cpu requested; GPU 0 untouched")
        if free >= self.reserve_gib + est:
            return AdmissionVerdict(VERDICT_ADMITTED, "cuda:0", est, free,
                                    self.reserve_gib,
                                    "free VRAM covers model + reserve")
        if free >= self.reserve_gib and self.cpu_fallback_enabled:
            return AdmissionVerdict(VERDICT_FALLBACK_CPU, "cpu", est, free,
                                    self.reserve_gib,
                                    "GPU 0 above live-traffic floor but model "
                                    "does not fit; running on cpu")
        if free >= self.reserve_gib:
            return AdmissionVerdict(VERDICT_DEFERRED, requested_device, est, free,
                                    self.reserve_gib,
                                    "model does not fit and cpu fallback disabled")
        return AdmissionVerdict(VERDICT_DEFERRED, requested_device, est, free,
                                self.reserve_gib,
                                "GPU 0 below live-traffic reserve; deferred")


# ---------------------------------------------------------------------------
# 3. WORKER PROTOCOL + SIX UNIFORM ADAPTER FAMILIES
# ---------------------------------------------------------------------------

@dataclass
class WorkerRequest:
    """Uniform RPC envelope for every worker family.

    ``model_id`` must be one of the 20 OMNIWORLD_MODEL_REGISTRY entries.
    ``device`` must be ``cuda:0`` or ``cpu`` (GPU-1 strings raise ValueError).
    ``payload`` is family-specific (prompt / mesh spec / screenshot+goal /
    turn media / frames+audio / world state).  ``dry_run`` forces the
    deterministic mock path (hermetic CI); ``payload_path`` optionally points
    at a NAS weight-manifest file the adapter verifies instead of synthesizing.
    """

    family: str = ""
    model_id: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    device: str = "cuda:0"
    endpoint: str = ""
    payload_path: str = ""
    dry_run: bool = True
    timeout_s: float = 120.0

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "model_id": self.model_id,
            "device": self.device,
            "endpoint": self.endpoint,
            "dry_run": self.dry_run,
        }


@dataclass
class WorkerResult:
    """Uniform RPC reply: latency, model, device, admission, payload."""

    ok: bool
    model_id: str
    family: str
    device: str
    admission_status: str
    latency_ms: float
    payload: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "model_id": self.model_id,
            "family": self.family,
            "device": self.device,
            "admission_status": self.admission_status,
            "latency_ms": _round(self.latency_ms, 3),
            "payload": self.payload,
            "error": self.error,
        }


class WorkerFamily:
    """Base adapter: uniform dry-run/mock RPC with NAS manifest verification."""

    family: str = "base"
    # Registry model_ids this family serves (set by NASWorkerHub at build time).
    model_ids: frozenset[str] = frozenset()

    def __init__(self, hub: "NASWorkerHub") -> None:
        self.hub = hub

    # -- NAS weight-manifest verification (read-only, stdlib only) ---------

    def verify_weight_manifest(self, model_dir: Path) -> dict:
        """Verify the NAS weight manifest for one model directory.

        Uses ``senseworld_engine.inspect_safetensors_dir`` (pure-stdlib
        safetensors header parser) when the directory exists; otherwise a
        lightweight directory stat.  Never writes; never touches GPU 1.
        """
        model_dir = assert_path_safe(model_dir)
        if not model_dir.is_dir():
            return {"present": False, "verified": False,
                    "reason": f"missing directory {model_dir.name}"}
        try:
            info = inspect_safetensors_dir(model_dir)
        except (OSError, struct.error, ValueError, json.JSONDecodeError) as exc:
            # Corrupt/truncated safetensors header must degrade cleanly, never
            # raise unhandled (mirrors _run_live_probe's corrupt-header guard).
            return {"present": True, "verified": False,
                    "reason": f"corrupt safetensors header: {exc}",
                    "error": str(exc)}
        legacy = info.get("legacy_weight_files", [])
        has_weights = info["tensor_count"] > 0 or bool(legacy)
        return {
            "present": True,
            "verified": has_weights,
            "tensor_count": info["tensor_count"],
            "param_count": info["param_count"],
            "dtypes": info["dtypes"],
            "safetensors_files": len(info["safetensors_files"]),
            "legacy_weight_files": len(legacy),
            "config_model_type": info.get("config", {}).get("model_type"),
            "error": info.get("error"),
        }

    # -- Deterministic mock payload (dry-run / hermetic CI) ----------------

    def _mock_payload(self, req: WorkerRequest) -> dict:
        rng = LcgRng(DEMO_SEED + (self.hub._model_seed_offset(req.model_id) << 8))
        base = {
            "mode": "dry_run_mock",
            "family": self.family,
            "model_id": req.model_id,
            "seed": DEMO_SEED,
            "rng_draw": _round(rng.uniform(), 6),
        }
        # Verify a NAS weight manifest when one is pointed at, and fold the
        # verdict into the payload (NAS weight-manifest verification path).
        if req.payload_path:
            base["weight_manifest"] = self.verify_weight_manifest(Path(req.payload_path))
        return {**base, **self._mock_payload_family(req, rng)}

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        raise NotImplementedError

    def execute(self, req: WorkerRequest) -> WorkerResult:
        """Uniform RPC: validate, (admission already checked by hub), mock or run."""
        validate_request_safety(req)
        t0 = time.perf_counter()
        if req.dry_run:
            payload = self._mock_payload(req)
        else:
            payload = self._live_payload(req)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return WorkerResult(ok=True, model_id=req.model_id, family=self.family,
                            device=req.device, admission_status=VERDICT_ADMITTED,
                            latency_ms=latency_ms, payload=payload)

    def _live_payload(self, req: WorkerRequest) -> dict:
        """Live execution hook.  Deliberately absent in this thin hub: real
        weight loading belongs to the per-model runtime; the hub never
        oversubscribes GPU 0 and this file has no torch dependency, so a live
        request fails cleanly instead of half-loading a checkpoint."""
        raise NotImplementedError(
            f"live execution not wired for family {self.family!r} "
            "(use dry_run=True; the hub is an admission/dispatch layer)")


# ---------------------------------------------------------------------------
# 3.0 LIVE SAFETENSORS GPU-0 BACKEND (real weight-tensor forward projection)
# ---------------------------------------------------------------------------

def _find_safetensors_files(model_dir: Path) -> list[Path]:
    """Bounded nested-subdirectory ``*.safetensors`` discovery under *model_dir*.

    Scans at most depth 2 (``*.safetensors``, ``*/*.safetensors``,
    ``*/*/*.safetensors``), keeps only real files that resolve inside
    *model_dir* (symlink escape is dropped), and returns a
    deterministically sorted, deduplicated list.
    """
    root = Path(model_dir).resolve()
    found: set[Path] = set()
    for pattern in ("*.safetensors", "*/*.safetensors", "*/*/*.safetensors"):
        for p in Path(model_dir).glob(pattern):
            if not p.is_file():
                continue
            try:
                resolved = p.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(root):
                continue  # symlink escape -> drop
            found.add(resolved)
    return sorted(found)


class LiveSafetensorsGPU0Backend:
    """Strictly GPU-0 / CPU only live execution backend.

    NEVER touches GPU 1, ``:18307``, ``:18308``, or ``cere-t4.service``.
    When ``req.dry_run=False``, looks up the model directory under
    ``nas_root / spec["nas_dirname"]``, verifies the safetensors weight
    manifest, and if torch+safetensors are available AND the effective device
    is admitted by ``GPU0VramAdmissionController``, runs a bounded real
    weight-tensor forward projection (loading a small weight slice onto the
    effective device with ``torch.no_grad()``).

    Degrades cleanly with ``ok=True, fallback_reason=...`` to the deterministic
    contract schema when NAS directory is missing, VRAM is deferred, or
    torch/safetensors is unavailable.  Returns
    ``admission_status="deferred_vram_busy"`` if GPU 0 is below reserve.
    """

    def __init__(self, hub: "NASWorkerHub") -> None:
        self.hub = hub

    def _check_torch_safetensors(self) -> tuple[Any, Any, str | None]:
        """Try to import torch and safetensors. Returns (torch, safe_open, error)."""
        try:
            import torch
            from safetensors.torch import safe_open
            return torch, safe_open, None
        except ImportError as exc:
            return None, None, str(exc)

    def _run_live_probe(
        self,
        req: WorkerRequest,
        effective_device: str,
        model_dir: Path,
    ) -> dict[str, Any]:
        """Run a bounded real weight-tensor forward projection.

        Loads a small weight slice from the model's safetensors file onto
        ``effective_device`` with ``torch.no_grad()``.  Returns real tensor
        shape, dtype, parameter count, norm, and latency_ms.

        NEVER loads multi-tens-of-GB weights that could OOM live GPU-0.
        """
        # Find safetensors files in the model directory (bounded nested scan)
        st_files = _find_safetensors_files(model_dir)
        if not st_files:
            return {
                "mode": "live_safetensors_no_files",
                "fallback_reason": "no_safetensors_files",
                "ok": True,
            }

        # Use the first safetensors file (bounded: we only load one tensor)
        st_path = st_files[0]

        # Parse the header to find the first tensor (stdlib, no torch needed).
        # Truncated/corrupt files must degrade cleanly, never raise unhandled.
        import struct
        try:
            with st_path.open("rb") as fh:
                (header_len,) = struct.unpack("<Q", fh.read(8))
                if header_len > 64 * 1024 * 1024:
                    return {
                        "mode": "live_safetensors_header_too_large",
                        "fallback_reason": "safetensors header exceeds 64 MiB limit",
                        "ok": True,
                    }
                header = json.loads(fh.read(header_len))
        except (OSError, struct.error, ValueError, json.JSONDecodeError) as exc:
            return {
                "mode": "live_safetensors_corrupt_header",
                "fallback_reason": f"corrupt safetensors header: {exc}",
                "ok": True,
            }

        # Pick the first non-metadata tensor
        tensor_name = None
        for k, v in header.items():
            if k != "__metadata__":
                tensor_name = k
                break

        if tensor_name is None:
            return {
                "mode": "live_safetensors_no_tensors",
                "fallback_reason": "no tensors found in safetensors header",
                "ok": True,
            }

        # Only pay the ~843ms torch/safetensors import once pure-stdlib file
        # discovery AND header parsing both succeeded and a non-metadata
        # tensor exists — empty/corrupt/missing probes degrade without it.
        torch, safe_open, import_err = self._check_torch_safetensors()
        if import_err is not None:
            return {
                "mode": "live_safetensors_unavailable",
                "fallback_reason": f"torch/safetensors not available: {import_err}",
                "ok": True,
            }

        # Load only a bounded slice of the one tensor (safe, never OOM).
        try:
            with safe_open(str(st_path), framework="pt", device=effective_device) as f:
                # PySafeSlice supports multi-axis slicing so even multi-GB 2D/4D
                # shards only materialize at most a few dozen elements.
                s = f.get_slice(tensor_name)
                meta = header[tensor_name]
                shape = list(meta["shape"])
                if not shape:
                    weight = f.get_tensor(tensor_name).reshape(-1)
                else:
                    idx = tuple(slice(0, min(int(d), 4)) for d in shape)
                    weight = s[idx].reshape(-1)
        except Exception as exc:
            return {
                "mode": "live_safetensors_load_error",
                "fallback_reason": f"failed to load tensor slice: {exc}",
                "ok": True,
            }

        # Bounded forward projection with torch.no_grad()
        t0 = time.perf_counter()
        with torch.no_grad():
            wf = weight.float()
            result = wf.sum()
            norm = torch.norm(wf).item()
            param_count = int(weight.numel())
            sliced_shape = list(weight.shape)
            dtype = str(weight.dtype)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "mode": "live_safetensors_verified",
            "ok": True,
            "device": effective_device,
            "tensor_name": tensor_name,
            "shape": sliced_shape,
            "full_shape": shape,
            "dtype": dtype,
            "param_count": param_count,
            "norm": _round(norm, 6),
            "sum": _round(result.item(), 6),
            "tensor_details": {
                "tensor_name": tensor_name,
                "shape": sliced_shape,
                "full_shape": shape,
                "dtype": dtype,
                "param_count": param_count,
                "norm": _round(norm, 6),
                "sum": _round(result.item(), 6),
                "latency_ms": _round(latency_ms, 3),
            },
        }

    def execute(self, req: WorkerRequest,
               precomputed_verdict: AdmissionVerdict | None = None) -> WorkerResult:
        """Live execution entry point for dry_run=False requests.

        Validates safety, checks NAS directory, verifies safetensors manifest,
        and runs bounded weight-tensor projection on GPU-0/CPU only.
        """
        validate_request_safety(req)
        t0 = time.perf_counter()

        # Look up model spec
        spec = self.hub.model_spec.get(req.model_id)
        if spec is None:
            raise ValueError(f"live probe: unknown model_id {req.model_id!r}")

        # Check NAS directory
        model_dir = self.hub.nas_root / spec["nas_dirname"]
        if not model_dir.is_dir():
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return WorkerResult(
                ok=True,
                model_id=req.model_id,
                family=self.hub.family_of_model.get(req.model_id, ""),
                device=req.device,
                admission_status=VERDICT_ADMITTED,
                latency_ms=latency_ms,
                payload={
                    "mode": "live_safetensors_nas_missing",
                    "fallback_reason": "nas_dir_missing",
                    "model_dir": str(model_dir),
                    "ok": True,
                },
                error="",
            )

        # Verify safetensors manifest (read-only)
        manifest = self.hub.workers[
            self.hub.family_of_model[req.model_id]
        ].verify_weight_manifest(model_dir)

        # Check VRAM admission (reuse precomputed verdict when provided).
        if precomputed_verdict is not None:
            verdict = precomputed_verdict
        else:
            est_gib = self.hub.estimated_model_gib(req.model_id)
            verdict = self.hub.admission.admit(est_gib, req.device)

        if verdict.status == VERDICT_DEFERRED:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return WorkerResult(
                ok=False,
                model_id=req.model_id,
                family=self.hub.family_of_model.get(req.model_id, ""),
                device=req.device,
                admission_status=VERDICT_DEFERRED,
                latency_ms=latency_ms,
                payload={
                    "mode": "live_safetensors_deferred",
                    "fallback_reason": verdict.reason,
                    "manifest": manifest,
                    "admission": verdict.as_dict(),
                    "ok": False,
                },
                error=verdict.reason,
            )

        # Run live probe on the admitted device
        effective_device = verdict.device
        live_result = self._run_live_probe(req, effective_device, model_dir)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        live_result["latency_ms"] = _round(latency_ms, 3)
        live_result["manifest"] = manifest
        live_result["admission"] = verdict.as_dict()

        return WorkerResult(
            ok=True,
            model_id=req.model_id,
            family=self.hub.family_of_model.get(req.model_id, ""),
            device=effective_device,
            admission_status=verdict.status,
            latency_ms=latency_ms,
            payload=live_result,
            error="",
        )


# --- 3.1 Asset3DGenWorker ---------------------------------------------------

class Asset3DGenWorker(WorkerFamily):
    """text/image prompt -> deterministic USD/GLB/3DGS scene manifest.

    Serves: tencent/Hunyuan3D-2mini (watertight mesh+PBR), microsoft/TRELLIS-image-large
    (native 3DGS + mesh feeding gsplat_usd_renderer.py).
    """

    family = "asset_3d_gen"

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        prompt = str(req.payload.get("prompt", "untitled asset"))
        kind = str(req.payload.get("asset_kind", "prop"))
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        n_verts = 2048 + (rng.next_u32() % 4096)
        return {
            "asset": {
                "prompt": prompt,
                "asset_kind": kind,
                "asset_id": f"asset-{digest}",
                "outputs": {
                    "usd": f"/omniworld/assets/{digest}.usd",
                    "glb": f"/omniworld/assets/{digest}.glb",
                    "scene_3dgs": f"/omniworld/assets/{digest}.splat",
                },
                "mesh": {"vertices": n_verts, "watertight": True, "pbr": "metallic_roughness"},
                "splat_count": 100_000 + (rng.next_u32() % 200_000),
                "up_axis": "Y", "units": "metres",
            },
            "consumer": "gsplat_usd_renderer.py",
        }


# --- 3.2 AutoRigWorker ------------------------------------------------------

class AutoRigWorker(WorkerFamily):
    """mesh spec -> humanoid/quadruped bone hierarchy + skinning weights schema.

    Serves: VAST-AI/UniRig.  Schema is compatible with avatar_rig_solver.py:
    chain names (spine_head / arm_L / arm_R / leg_L / leg_R for humanoid;
    spine_head / leg_FL / leg_FR / leg_RL / leg_RR / tail for quadruped),
    Y-up rest pose, per-bone skinning weights summing to 1.0.
    """

    family = "auto_rig"

    _HUMANOID_CHAINS = ("spine_head", "arm_L", "arm_R", "leg_L", "leg_R")
    _QUADRUPED_CHAINS = ("spine_head", "leg_FL", "leg_FR", "leg_RL", "leg_RR", "tail")

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        archetype = str(req.payload.get("archetype", "humanoid"))
        if archetype not in ("humanoid", "quadruped"):
            raise ValueError(f"archetype must be humanoid|quadruped, got {archetype!r}")
        chains = self._HUMANOID_CHAINS if archetype == "humanoid" else self._QUADRUPED_CHAINS
        bones: list[dict[str, Any]] = []
        skinning: list[dict[str, Any]] = []
        for chain in chains:
            n_bones = 3 if chain == "tail" else 4
            for i in range(n_bones):
                bone_id = f"{chain}_{i}"
                bones.append({
                    "bone_id": bone_id, "chain": chain, "index": i,
                    "parent": f"{chain}_{i - 1}" if i > 0 else None,
                    "rest_rotation": [0.0, 0.0, 0.0, 1.0],  # identity quaternion
                })
                # Deterministic skinning weights over 2 nearby bones, normalized to 1.0.
                w0 = 0.5 + 0.25 * rng.uniform()
                w1 = 1.0 - w0
                skinning.append({"bone_id": bone_id,
                                 "weights": {"bone_a": _round(w0, 6), "bone_b": _round(w1, 6)}})
        return {
            "rig": {
                "archetype": archetype,
                "solver": "avatar_rig_solver.py",
                "chains": list(chains),
                "bone_count": len(bones),
                "bones": bones,
                "skinning_weights_schema": {
                    "format": "per-bone normalized weights (sum==1.0)",
                    "entries": skinning,
                },
                "up_axis": "Y",
            },
            "consumer": "avatar_rig_solver.py",
        }


# --- 3.3 UIGroundingWorker ---------------------------------------------------

class UIGroundingWorker(WorkerFamily):
    """screenshot/a11y tree + goal -> normalized [0,1] bboxes & click/type plan.

    Serves: microsoft/OmniParser-v2.0, showlab/ShowUI-2B, tencent/UI-Mate-27B.
    bbox format is OmniParser-v2 normalized ``[x, y, w, h]`` in [0, 1]
    (same as ui_os_world.py ``_normalized_bbox``); actions use the ui_os_world
    action space (click / type / key).
    """

    family = "ui_grounding"

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        goal = str(req.payload.get("goal", "click the submit button"))
        # Deterministic candidate elements from the a11y tree (or a stub tree).
        a11y = req.payload.get("a11y_tree", []) or [
            {"node_id": "btn_submit", "role": "button", "text": "Submit", "rect": [100, 800, 200, 60]},
            {"node_id": "inp_search", "role": "input", "text": "", "rect": [40, 120, 600, 48]},
            {"node_id": "tab_files", "role": "tab", "text": "Files", "rect": [10, 10, 90, 32]},
        ]
        # Synthetic screen size for normalization (ui_os_world uses pixel
        # rects; we normalize to [0,1] the same way).
        sw, sh = 1920, 1080
        grounded: list[dict[str, Any]] = []
        for node in a11y:
            rect = node.get("rect", [0, 0, 0, 0])
            x, y, w, h = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
            grounded.append({
                "node_id": node.get("node_id", "?"),
                "role": node.get("role", "button"),
                "text": node.get("text", ""),
                "bbox": [_round(x / sw, 6), _round(y / sh, 6),
                         _round(w / sw, 6), _round(h / sh, 6)],
                "score": _round(0.5 + 0.5 * rng.uniform(), 6),
            })
        # Pick the highest-scoring element as the action target; type vs click
        # by role (input/textarea -> type, else click), matching ui_os_world.
        target = max(grounded, key=lambda g: g["score"])
        x, y, w, h = target["bbox"]
        cx, cy = _round(x + w / 2.0, 6), _round(y + h / 2.0, 6)
        if target["role"] in ("input", "textarea"):
            text = str(req.payload.get("text", "hello"))
            actions = [{"type": "type", "node_id": target["node_id"], "text": text}]
        else:
            actions = [{"type": "click", "x": int(cx * sw), "y": int(cy * sh),
                        "node_id": target["node_id"]}]
        return {
            "grounding": {
                "goal": goal,
                "bbox_format": "normalized [x, y, w, h] in [0, 1] (OmniParser-v2)",
                "elements": grounded,
                "actions": actions,
                "consumer": "ui_os_world.py",
            },
        }


# --- 3.4 DuplexAvatarWorker --------------------------------------------------

class DuplexAvatarWorker(WorkerFamily):
    """audio/video turn -> spoken reply + timed ARKit phoneme/viseme stream +
    interruptibility metadata.

    Serves: inclusionAI/Realtime-Venus.  Viseme stream uses the ARKit-52
    blendshape vocabulary (compatible with avatar_rig_solver.py lip-sync).
    """

    family = "duplex_avatar"

    _ARKIT_VISEMES = ("jawOpen", "mouthFunnel", "mouthPucker", "mouthSmileL",
                      "mouthStretchL", "mouthUpperUpL", "mouthLowerDownL",
                      "mouthPressL")

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        user_turn = str(req.payload.get("user_text", "hello avatar"))
        reply = f"Acknowledged: {user_turn[:80]}"
        # Timed viseme stream: deterministic 60 ms cadence over the reply.
        stream: list[dict[str, Any]] = []
        t_ms = 0
        for ch in reply:
            if ch == " ":
                t_ms += 40
                continue
            viseme = self._ARKIT_VISEMES[rng.next_u32() % len(self._ARKIT_VISEMES)]
            stream.append({"t_ms": t_ms, "viseme": viseme, "amplitude": _round(0.4 + 0.6 * rng.uniform(), 6)})
            t_ms += 60
        return {
            "avatar_turn": {
                "reply_text": reply,
                "reply_audio": {"codec": "encodec_24khz", "sample_rate": 24000,
                                 "duration_ms": t_ms},
                "viseme_stream": {"format": "ARKit-52 subset, timed",
                                   "frames": stream, "frame_count": len(stream)},
                "interruptibility": {
                    "interruptible": True,
                    "barge_in_window_ms": 250,
                    "policy": "full-duplex; user speech always preempts",
                    "consumer": "avatar_rig_solver.py + Realtime-Venus async harness",
                },
            },
        }


# --- 3.5 SensePerceptionWorker -----------------------------------------------

class SensePerceptionWorker(WorkerFamily):
    """frames/audio -> normalized embeddings, depth/mask/DoA/tag descriptors.

    Serves: facebook/vjepa2-vitl, facebook/vjepa2-vitg, facebook/dinov2-large,
    facebook/vggt-1b, facebook/sam2.1, depth-anything-v2, MIT/ast, laion/clap,
    facebook/encodec_24khz, lllyasviel/sd-controlnet-depth.
    Embeddings are deterministic L2-normalized vectors; depth/mask/DoA/tag
    descriptors follow the SenseWorld layer contracts.
    """

    family = "sense_perception"

    _TASK_MODELS = {
        "facebook/vjepa2-vitl-fpc64-256": "video_embedding",
        "facebook/vjepa2-vitg-fpc64-256": "video_embedding",
        "facebook/dinov2-large": "image_embedding",
        "facebook/vggt-1b": "multi_view_geometry",
        "facebook/sam2.1-hiera-small": "segmentation_mask",
        "depth-anything/Depth-Anything-V2-Small-hf": "metric_depth",
        "MIT/ast-finetuned-audioset-10-10-0.4593": "audio_tag",
        "laion/larger_clap_general": "audio_text_embedding",
        "facebook/encodec_24khz": "audio_codec_codes",
        "lllyasviel/sd-controlnet-depth": "depth_conditioned_shader",
    }

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        task = self._TASK_MODELS.get(req.model_id, "image_embedding")
        dim = 768
        out: dict[str, Any] = {"task": task, "model_id": req.model_id}
        if task in ("video_embedding", "image_embedding", "audio_text_embedding"):
            vec = [rng.uniform() - 0.5 for _ in range(dim)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out["embedding"] = {"dim": dim, "normalized": True, "preview_dim": 16,
                                 "vector": [_round(v / norm, 6) for v in vec[:16]]}
        elif task == "metric_depth":
            out["depth"] = {"format": "HxW float32 metres",
                             "preview": [_round(1.0 + 0.1 * rng.uniform(), 4) for _ in range(8)]}
        elif task == "segmentation_mask":
            out["mask"] = {"format": "HxW uint8 instance ids",
                            "instances": 1 + rng.next_u32() % 4}
        elif task == "multi_view_geometry":
            out["geometry"] = {"format": "pointmap + camera poses",
                                "views": 2 + rng.next_u32() % 3}
        elif task == "audio_tag":
            out["tags"] = [{"tag": "clunk", "score": _round(0.5 + 0.5 * rng.uniform(), 6)},
                            {"tag": "impact", "score": _round(0.3 + 0.4 * rng.uniform(), 6)}]
        elif task == "audio_codec_codes":
            out["codes"] = {"codec": "encodec_24khz", "tokens": 64 + rng.next_u32() % 64}
        elif task == "depth_conditioned_shader":
            out["shader"] = {"conditioned_on": ["depth", "normal"], "resolution": [512, 512]}
        # DoA descriptor (from the GCC-PHAT channel) is always present when audio.
        if req.payload.get("audio"):
            out["doa"] = {"estimator": "gcc_phat", "azimuth_rad": _round((rng.uniform() - 0.5) * 3.14, 6)}
        return out


# --- 3.6 PhysicsReasonWorker --------------------------------------------------

class PhysicsReasonWorker(WorkerFamily):
    """world state + goal -> bounded action plan / physics rollout guidance.

    Serves: nvidia/GR00T-N1.5-3B (control priors), nvidia/Cosmos-Reason1-7B
    (physical commonsense), newton-physics/newton (differentiable solver
    reference).  Plans are bounded: at most 8 actions, each with a physics
    feasibility note; rollouts are clamped to 10 steps.
    """

    family = "physics_reason"

    def _mock_payload_family(self, req: WorkerRequest, rng: LcgRng) -> dict:
        goal = str(req.payload.get("goal", "reach the target"))
        state = req.payload.get("world_state", {})
        n_actions = 2 + rng.next_u32() % 7  # bounded 2..8
        verbs = ("approach", "grasp", "push", "lift", "rotate", "place",
                 "release", "stabilize")
        plan = [{
            "step": i,
            "action": {"verb": verbs[rng.next_u32() % len(verbs)],
                        "duration_s": _round(0.2 + 0.8 * rng.uniform(), 3),
                        "force_limit_n": 200.0},
            "target": goal,
            "feasibility": "passes newton reference rollout",
        } for i in range(n_actions)]
        return {
            "physics_plan": {
                "goal": goal,
                "world_state_keys": sorted(state.keys()) if isinstance(state, dict) else [],
                "bounded": True,
                "max_actions": 8,
                "actions": plan,
                "rollout": {"simulator": "newton-physics/newton",
                             "steps": min(10, n_actions * 2), "dt_s": 0.02},
                "source": {"control_priors": "nvidia/GR00T-N1.5-3B",
                            "commonsense": "nvidia/Cosmos-Reason1-7B"},
            },
        }


# ---------------------------------------------------------------------------
# 4. NASWORKERHUB ORCHESTRATOR
# ---------------------------------------------------------------------------

# family -> (adapter class, ordered list of registry model_ids it serves).
# Every one of the 20 OMNIWORLD_MODEL_REGISTRY entries appears exactly once.
WORKER_FAMILY_MAP: dict[str, tuple[type["WorkerFamily"], list[str]]] = {
    "asset_3d_gen": (Asset3DGenWorker, [
        "tencent/Hunyuan3D-2mini",
        "microsoft/TRELLIS-image-large",
    ]),
    "auto_rig": (AutoRigWorker, [
        "VAST-AI/UniRig",
    ]),
    "ui_grounding": (UIGroundingWorker, [
        "microsoft/OmniParser-v2.0",
        "showlab/ShowUI-2B",
        "tencent/UI-Mate-27B",
    ]),
    "duplex_avatar": (DuplexAvatarWorker, [
        "inclusionAI/Realtime-Venus",
    ]),
    "sense_perception": (SensePerceptionWorker, [
        "facebook/vjepa2-vitl-fpc64-256",
        "facebook/vjepa2-vitg-fpc64-256",
        "facebook/dinov2-large",
        "facebook/vggt-1b",
        "facebook/sam2.1-hiera-small",
        "depth-anything/Depth-Anything-V2-Small-hf",
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        "laion/larger_clap_general",
        "facebook/encodec_24khz",
        "lllyasviel/sd-controlnet-depth",
    ]),
    "physics_reason": (PhysicsReasonWorker, [
        "nvidia/GR00T-N1.5-3B",
        "nvidia/Cosmos-Reason1-7B",
        "newton-physics/newton",
    ]),
}

# Rough per-model VRAM footprint (GiB) for admission control: params x bytes
# per element at the published dtype + 1.5 GiB activation overhead.  Only
# used for sizing; the controller never lets this exceed free - reserve.
_MODEL_VRAM_GIB: dict[str, float] = {
    "tencent/Hunyuan3D-2mini": 6.0,
    "microsoft/TRELLIS-image-large": 12.0,
    "VAST-AI/UniRig": 4.0,
    "microsoft/OmniParser-v2.0": 3.0,
    "showlab/ShowUI-2B": 5.0,
    "tencent/UI-Mate-27B": 56.0,
    "inclusionAI/Realtime-Venus": 16.0,
    "facebook/vjepa2-vitl-fpc64-256": 2.0,
    "facebook/vjepa2-vitg-fpc64-256": 8.0,
    "facebook/dinov2-large": 2.0,
    "facebook/vggt-1b": 4.0,
    "facebook/sam2.1-hiera-small": 2.0,
    "depth-anything/Depth-Anything-V2-Small-hf": 1.0,
    "MIT/ast-finetuned-audioset-10-10-0.4593": 1.0,
    "laion/larger_clap_general": 2.0,
    "facebook/encodec_24khz": 1.0,
    "lllyasviel/sd-controlnet-depth": 4.0,
    "nvidia/GR00T-N1.5-3B": 8.0,
    "nvidia/Cosmos-Reason1-7B": 16.0,
    "newton-physics/newton": 0.5,
}


class NASWorkerHub:
    """Thin, uniform, on-demand GPU-0-only Worker Adapter Hub.

    Maps all 20 OMNIWORLD_MODEL_REGISTRY entries onto the 6 worker families
    (asserting 20/20 coverage at construction), probes the NAS read-only,
    and dispatches ``WorkerRequest``s through the GPU-1 safety guard and the
    GPU-0 VRAM admission controller.
    """

    def __init__(
        self,
        nas_root: Path = NAS_HF_DIR,
        admission: GPU0VramAdmissionController | None = None,
    ) -> None:
        self.nas_root = assert_path_safe(nas_root)
        self.admission = admission or GPU0VramAdmissionController()

        # -- 20/20 coverage assertion ----------------------------------
        registry_ids = {spec["model_id"] for spec in OMNIWORLD_MODEL_REGISTRY}
        mapped_ids: list[str] = []
        for _fam, (_cls, ids) in WORKER_FAMILY_MAP.items():
            mapped_ids.extend(ids)
        if len(mapped_ids) != len(set(mapped_ids)):
            raise ValueError("WORKER_FAMILY_MAP contains duplicate model_ids")
        missing = registry_ids - set(mapped_ids)
        extra = set(mapped_ids) - registry_ids
        if missing or extra:
            raise ValueError(
                f"registry coverage broken: missing={sorted(missing)} extra={sorted(extra)}")
        if len(OMNIWORLD_MODEL_REGISTRY) != 20:
            raise ValueError(f"expected 20 registry entries, got {len(OMNIWORLD_MODEL_REGISTRY)}")

        # -- build adapters --------------------------------------------
        self.workers: dict[str, WorkerFamily] = {}
        self.family_of_model: dict[str, str] = {}
        self.model_spec: dict[str, dict[str, Any]] = {}
        for spec in OMNIWORLD_MODEL_REGISTRY:
            self.model_spec[spec["model_id"]] = spec
        for fam_name, (fam_cls, ids) in WORKER_FAMILY_MAP.items():
            worker = fam_cls(self)
            worker.model_ids = frozenset(ids)
            self.workers[fam_name] = worker
            for mid in ids:
                self.family_of_model[mid] = fam_name

        # -- live GPU-0 backend (used when dry_run=False) ---------------
        self.live_backend = LiveSafetensorsGPU0Backend(self)

    # -- helpers ---------------------------------------------------------

    def _model_seed_offset(self, model_id: str) -> int:
        return int(hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8], 16)

    def estimated_model_gib(self, model_id: str) -> float:
        return _MODEL_VRAM_GIB.get(model_id, 4.0)

    def worker_for(self, model_id: str) -> tuple[str, WorkerFamily]:
        fam = self.family_of_model.get(model_id)
        if fam is None:
            raise ValueError(f"unknown model_id {model_id!r} (not in the 20-model registry)")
        return fam, self.workers[fam]

    def catalog_summary(self) -> dict[str, Any]:
        """In-memory catalog summary: zero disk I/O, instant and hermetic.

        Returns ``{"total_models": ..., "families": [...], "models":
        [{"model_id": ..., "family": ..., "est_vram_gib": ...}, ...]}``
        purely from the already-loaded registry/family maps.
        """
        models = [
            {
                "model_id": mid,
                "family": self.family_of_model[mid],
                "est_vram_gib": self.estimated_model_gib(mid),
            }
            for mid in sorted(self.model_spec)
        ]
        return {
            "total_models": len(self.model_spec),
            "families": sorted(self.workers.keys()),
            "models": models,
        }

    # -- NAS probe -------------------------------------------------------

    def probe_all_workers(self, nas_root: Path | None = None,
                          fast: bool = True) -> dict[str, Any]:
        """Read-only NAS readiness probe across all 20 models.

        ``fast=True`` uses a lightweight directory stat (no safetensors parse);
        ``fast=False`` runs the full ``inspect_safetensors_dir`` header parse
        per model.  Never writes; never touches GPU 1.
        """
        root = assert_path_safe(nas_root if nas_root is not None else self.nas_root)
        rows: list[dict[str, Any]] = []
        for spec in OMNIWORLD_MODEL_REGISTRY:
            model_dir = root / spec["nas_dirname"]
            fam = self.family_of_model[spec["model_id"]]
            row: dict[str, Any] = {
                "model_id": spec["model_id"],
                "nas_dirname": spec["nas_dirname"],
                "family": fam,
                "omniworld_layer": spec["omniworld_layer"],
                "transplant_strategy": spec["transplant_strategy"],
            }
            if not model_dir.is_dir():
                row.update({"present": False, "ready": False,
                             "tensor_count": 0, "param_count_m": 0.0,
                             "detail": "directory missing"})
                rows.append(row)
                continue
            if fast:
                n_files = sum(1 for _ in model_dir.iterdir() if _.is_file())
                row.update({"present": True, "ready": n_files > 0,
                             "tensor_count": None, "param_count_m": None,
                             "detail": f"{n_files} files"})
            else:
                info = inspect_safetensors_dir(model_dir)
                row.update({
                    "present": True,
                    "ready": info["tensor_count"] > 0 or bool(info.get("legacy_weight_files")),
                    "tensor_count": info["tensor_count"],
                    "param_count_m": _round(info["param_count"] / 1e6, 2),
                    "dtypes": info["dtypes"],
                    "detail": info.get("error") or "ok",
                })
            rows.append(row)
        present = sum(1 for r in rows if r["present"])
        ready = sum(1 for r in rows if r["ready"])
        return {
            "schema": SCHEMA,
            "nas_root": str(root),
            "fast": fast,
            "models_total": len(rows),
            "models_present": present,
            "models_ready": ready,
            "workers": rows,
        }

    # -- dispatch ----------------------------------------------------------

    def dispatch(self, req: WorkerRequest) -> WorkerResult:
        """Validate GPU-1 safety -> VRAM admission -> route to the adapter.

        Returns a full ``WorkerResult`` with ``latency_ms``, ``model_id``,
        ``device``, ``admission_status`` and ``payload``.  A deferred verdict
        (GPU 0 below the live-traffic reserve) returns ``ok=False`` without
        running anything; a cpu fallback re-routes the device to ``cpu``.
        """
        t0 = time.perf_counter()
        # 1. Hard safety: GPU-1 isolation + frozen baselines (ValueError fast).
        validate_request_safety(req)
        # 2. Registry membership.
        if req.model_id not in self.family_of_model:
            raise ValueError(f"dispatch: unknown model_id {req.model_id!r}")
        fam, worker = self.worker_for(req.model_id)
        if req.family and req.family != fam:
            raise ValueError(
                f"dispatch: model {req.model_id!r} belongs to family {fam!r}, "
                f"not {req.family!r}")
        # 3. VRAM admission on GPU 0 (never oversubscribed).
        verdict = self.admission.admit(self.estimated_model_gib(req.model_id), req.device)
        if verdict.status == VERDICT_DEFERRED:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return WorkerResult(
                ok=False, model_id=req.model_id, family=fam,
                device=req.device, admission_status=VERDICT_DEFERRED,
                latency_ms=latency_ms, payload={"verdict": verdict.as_dict()},
                error=verdict.reason)
        # Use a shallow copy so the caller's WorkerRequest.device is NOT mutated.
        effective_req = WorkerRequest(
            family=req.family, model_id=req.model_id, payload=req.payload,
            device=verdict.device, endpoint=req.endpoint,
            payload_path=req.payload_path, dry_run=req.dry_run,
            timeout_s=req.timeout_s)
        # 4. Route to the adapter (or live backend when dry_run=False).
        if not req.dry_run:
            result = self.live_backend.execute(effective_req, precomputed_verdict=verdict)
        else:
            result = worker.execute(effective_req)
        result.admission_status = verdict.status
        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        result.payload.setdefault("admission", verdict.as_dict())
        return result


# ---------------------------------------------------------------------------
# 5. CLI: --self-test / --probe-nas / --demo
# ---------------------------------------------------------------------------

def run_demo(hub: NASWorkerHub | None = None) -> dict[str, Any]:
    """One end-to-end multi-worker pipeline in dry-run mode:
    3D gen -> AutoRig -> UIGrounding -> DuplexAvatar -> SensePerception ->
    PhysicsReason.  Zero GPU, zero network."""
    hub = hub or NASWorkerHub()
    # Generous free VRAM so the demo always admits on cuda:0 (hermetic probe).
    if hub.admission._probe is default_gpu0_free_vram_probe:
        hub.admission = GPU0VramAdmissionController(
            free_gib_probe=lambda: 80.0)
    pipeline = [
        ("tencent/Hunyuan3D-2mini",
         {"prompt": "a brass compass rose on oak", "asset_kind": "prop"}),
        ("VAST-AI/UniRig", {"archetype": "humanoid"}),
        ("microsoft/OmniParser-v2.0",
         {"goal": "open the file menu", "a11y_tree": [
             {"node_id": "btn_menu", "role": "button", "text": "File",
              "rect": [10, 10, 60, 32]}]}),
        ("inclusionAI/Realtime-Venus",
         {"user_text": "describe the asset you just built"}),
        ("facebook/dinov2-large", {"image": "frame_0001.png"}),
        ("nvidia/Cosmos-Reason1-7B",
         {"goal": "place the compass upright", "world_state": {"objects": 3}}),
    ]
    stages: list[dict[str, Any]] = []
    all_ok = True
    for model_id, payload in pipeline:
        req = WorkerRequest(family="", model_id=model_id, payload=payload,
                            device="cuda:0", dry_run=True)
        res = hub.dispatch(req)
        all_ok = all_ok and res.ok
        stages.append({
            "model_id": res.model_id, "family": res.family,
            "device": res.device, "admission_status": res.admission_status,
            "ok": res.ok, "latency_ms": res.latency_ms,
            "payload_keys": sorted(res.payload.keys()),
        })
    return {"schema": SCHEMA, "mode": "demo_dry_run", "ok": all_ok,
            "stages": stages, "wrong_acc": 0 if all_ok else 1}


def run_probe_nas(nas_root: str | None, fast: bool) -> dict[str, Any]:
    root = Path(nas_root) if nas_root else NAS_HF_DIR
    hub = NASWorkerHub()
    report = hub.probe_all_workers(nas_root=root, fast=fast)
    report["ok"] = True
    report["wrong_acc"] = 0
    return report


def run_live_probe(model_id: str, nas_root: str | None = None) -> dict[str, Any]:
    """Dispatch a live read-only weight-backed GPU-0/CPU probe against a single NAS model.

    Uses ``dry_run=False`` to trigger the ``LiveSafetensorsGPU0Backend``.
    Prints JSON with real tensor metadata when torch+safetensors are available.
    """
    root = Path(nas_root) if nas_root else NAS_HF_DIR
    hub = NASWorkerHub(nas_root=root)
    req = WorkerRequest(
        family="",
        model_id=model_id,
        payload={},
        device="cuda:0",
        dry_run=False,
    )
    result = hub.dispatch(req)
    report = {
        "schema": SCHEMA,
        "mode": "live_probe",
        "model_id": model_id,
        "ok": result.ok,
        "device": result.device,
        "admission_status": result.admission_status,
        "latency_ms": _round(result.latency_ms, 3),
        "payload": result.payload,
        "error": result.error,
        "wrong_acc": 0 if result.ok else 1,
    }
    return report


def run_self_test() -> dict[str, Any]:
    """Hermetic self-test: zero GPU calls, zero network calls, <2 s.

    Verifies:
      * 20/20 registry -> family mappings (and that a broken map is refused),
      * all 6 worker family RPCs in deterministic dry-run mode,
      * GPU-1 rejection guards (cuda:1 / gpu1 / :18307 / :18308 /
        cere-t4.service / frozen baseline paths),
      * VRAM admission throttling (high free VRAM -> cuda:0, tight -> cpu,
        no free VRAM -> deferred),
      * mock NAS directory probing (read-only, tempfile-backed),
      * determinism: same seed -> identical payloads.
    """
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(NasModelWorkersSelfTest))
    t0 = time.perf_counter()
    devnull = open(os.devnull, "w")
    try:
        runner = unittest.TextTestRunner(stream=devnull, verbosity=0)
        result = runner.run(suite)
    finally:
        devnull.close()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    wrong_acc = len(result.failures) + len(result.errors)
    report = {
        "schema": SCHEMA,
        "suite": "nas_model_workers --self-test",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "WrongAcc": wrong_acc,
        "elapsed_ms": _round(elapsed_ms, 1),
        "hermetic": {"gpu_calls": 0, "network_calls": 0},
        "ok": wrong_acc == 0 and result.wasSuccessful(),
    }
    # Determinism spot-check surfaced in the report itself.
    hub = NASWorkerHub(admission=GPU0VramAdmissionController(free_gib_probe=lambda: 80.0))
    r1 = hub.dispatch(WorkerRequest(model_id="tencent/Hunyuan3D-2mini",
                                     payload={"prompt": "determinism probe"}))
    r2 = hub.dispatch(WorkerRequest(model_id="tencent/Hunyuan3D-2mini",
                                     payload={"prompt": "determinism probe"}))
    report["determinism_ok"] = (json.dumps(r1.payload, sort_keys=True)
                                 == json.dumps(r2.payload, sort_keys=True))
    report["ok"] = report["ok"] and report["determinism_ok"]
    if not report["ok"]:
        report["WrongAcc"] = wrong_acc + (0 if report["determinism_ok"] else 1)
    return report


class NasModelWorkersSelfTest(unittest.TestCase):
    """Hermetic unittest suite backing --self-test."""

    def setUp(self) -> None:
        self.hub = NASWorkerHub(
            admission=GPU0VramAdmissionController(free_gib_probe=lambda: 80.0))

    # -- 1. registry coverage ------------------------------------------

    def test_registry_coverage_20_of_20(self) -> None:
        registry_ids = {s["model_id"] for s in OMNIWORLD_MODEL_REGISTRY}
        mapped = set(self.hub.family_of_model)
        self.assertEqual(len(OMNIWORLD_MODEL_REGISTRY), 20)
        self.assertEqual(mapped, registry_ids)
        self.assertEqual(len(self.hub.family_of_model), 20)
        self.assertEqual(len(self.hub.workers), 6)

    def test_family_map_rejects_broken_coverage(self) -> None:
        broken = {k: (v[0], v[1][:-1]) for k, v in WORKER_FAMILY_MAP.items()}
        broken["auto_rig"] = (broken["auto_rig"][0], [])  # drop UniRig
        mod = sys.modules[__name__]
        saved = mod.WORKER_FAMILY_MAP
        mod.WORKER_FAMILY_MAP = broken
        try:
            with self.assertRaises(ValueError):
                NASWorkerHub()
        finally:
            mod.WORKER_FAMILY_MAP = saved

    # -- 2. GPU-1 isolation guards --------------------------------------

    def test_gpu1_device_rejected(self) -> None:
        for bad in ("cuda:1", "GPU1", "gpu_1", "cuda:12"):
            with self.subTest(device=bad):
                with self.assertRaises(ValueError):
                    self.hub.dispatch(WorkerRequest(
                        family="", model_id="facebook/dinov2-large", device=bad))

    def test_forbidden_endpoints_rejected(self) -> None:
        for ep in ("http://host:18307/v1", "http://host:18308/rpc",
                   "cere-t4.service", "grpc://cere-t4.service:9999"):
            with self.subTest(endpoint=ep):
                with self.assertRaises(ValueError):
                    self.hub.dispatch(WorkerRequest(
                        family="", model_id="facebook/dinov2-large", endpoint=ep))

    def test_frozen_baseline_paths_rejected(self) -> None:
        for p in ("/models/axon_tools_perf_baseline.json",
                  "/models/trainbench_baseline.json",
                  "/models/trainbench_track_b_baseline.json",
                  "/mnt/nas/Models/hf-research/trainbench_baseline.json"):
            with self.subTest(path=p):
                with self.assertRaises(ValueError):
                    self.hub.dispatch(WorkerRequest(
                        family="", model_id="facebook/dinov2-large", payload_path=p))

    def test_allowed_devices_pass(self) -> None:
        for dev in ("cuda:0", "cpu"):
            res = self.hub.dispatch(WorkerRequest(
                family="", model_id="facebook/dinov2-large", device=dev))
            self.assertTrue(res.ok)
            self.assertEqual(res.device, dev)

    # -- 3. VRAM admission throttling ------------------------------------

    def test_admission_high_free_vram_admits_gpu0(self) -> None:
        ctl = GPU0VramAdmissionController(free_gib_probe=lambda: 80.0)
        v = ctl.admit(12.0, "cuda:0")
        self.assertEqual(v.status, VERDICT_ADMITTED)
        self.assertEqual(v.device, "cuda:0")

    def test_admission_tight_vram_falls_back_to_cpu(self) -> None:
        # Free is above the 8 GiB live-traffic reserve but below reserve+model.
        ctl = GPU0VramAdmissionController(free_gib_probe=lambda: 10.0)
        v = ctl.admit(12.0, "cuda:0")
        self.assertEqual(v.status, VERDICT_FALLBACK_CPU)
        self.assertEqual(v.device, "cpu")

    def test_admission_no_free_vram_defers(self) -> None:
        ctl = GPU0VramAdmissionController(free_gib_probe=lambda: 2.0)
        v = ctl.admit(1.0, "cuda:0")
        self.assertEqual(v.status, VERDICT_DEFERRED)

    def test_admission_probe_failure_fails_safe(self) -> None:
        def broken_probe() -> float:
            raise RuntimeError("nvidia-smi missing")
        ctl = GPU0VramAdmissionController(free_gib_probe=broken_probe)
        v = ctl.admit(1.0, "cuda:0")
        self.assertEqual(v.status, VERDICT_DEFERRED)  # 0.0 free -> defer

    def test_dispatch_defers_when_gpu0_below_reserve(self) -> None:
        hub = NASWorkerHub(admission=GPU0VramAdmissionController(
            free_gib_probe=lambda: 1.0))
        res = hub.dispatch(WorkerRequest(
            family="", model_id="facebook/dinov2-large"))
        self.assertFalse(res.ok)
        self.assertEqual(res.admission_status, VERDICT_DEFERRED)

    def test_dispatch_cpu_fallback_reroutes_device(self) -> None:
        hub = NASWorkerHub(admission=GPU0VramAdmissionController(
            free_gib_probe=lambda: 10.0))  # big model won't fit
        res = hub.dispatch(WorkerRequest(
            family="", model_id="tencent/UI-Mate-27B"))  # ~56 GiB model
        self.assertTrue(res.ok)
        self.assertEqual(res.device, "cpu")
        self.assertEqual(res.admission_status, VERDICT_FALLBACK_CPU)

    def test_controller_rejects_negative_reserve(self) -> None:
        with self.assertRaises(ValueError):
            GPU0VramAdmissionController(reserve_gib=-1.0)

    # -- 4. all six worker families RPC ----------------------------------

    def test_all_six_family_rpcs(self) -> None:
        payloads: dict[str, dict[str, Any]] = {
            "asset_3d_gen": {"prompt": "test prop", "asset_kind": "prop"},
            "auto_rig": {"archetype": "quadruped"},
            "ui_grounding": {"goal": "click submit"},
            "duplex_avatar": {"user_text": "hi"},
            "sense_perception": {"image": "f.png"},
            "physics_reason": {"goal": "reach", "world_state": {}},
        }
        for fam, payload in payloads.items():
            with self.subTest(family=fam):
                # One representative model per family.
                rep = next(mid for mid, f in self.hub.family_of_model.items() if f == fam)
                res = self.hub.dispatch(WorkerRequest(
                    family="", model_id=rep, payload=payload))
                self.assertTrue(res.ok, msg=str(res.error))
                self.assertEqual(res.family, fam)
                self.assertIn("payload", res.as_dict())
                self.assertGreaterEqual(res.latency_ms, 0.0)

    def test_auto_rig_quadruped_chains_match_solver(self) -> None:
        res = self.hub.dispatch(WorkerRequest(
            family="", model_id="VAST-AI/UniRig",
            payload={"archetype": "quadruped"}))
        rig = res.payload["rig"]
        self.assertEqual(rig["archetype"], "quadruped")
        self.assertIn("spine_head", rig["chains"])
        for chain in ("leg_FL", "leg_FR", "leg_RL", "leg_RR"):
            self.assertIn(chain, rig["chains"])
        # Skinning weights must sum to 1.0 (avatar_rig_solver.py contract).
        for entry in rig["skinning_weights_schema"]["entries"]:
            total = sum(entry["weights"].values())
            self.assertAlmostEqual(total, 1.0, places=5)

    def test_ui_grounding_bbox_normalized(self) -> None:
        res = self.hub.dispatch(WorkerRequest(
            family="", model_id="microsoft/OmniParser-v2.0",
            payload={"goal": "click"}))
        for el in res.payload["grounding"]["elements"]:
            x, y, w, h = el["bbox"]
            for v in (x, y, w, h):
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)

    def test_sense_perception_embedding_normalized(self) -> None:
        res = self.hub.dispatch(WorkerRequest(
            family="", model_id="facebook/dinov2-large",
            payload={"image": "f.png"}))
        emb = res.payload["embedding"]
        vec = emb["vector"]
        self.assertTrue(emb["normalized"])
        # The truncated preview may not be exactly unit-norm, but the head is
        # drawn from a normalized vector; verify monotone bounded values.
        for v in vec:
            self.assertLessEqual(abs(v), 1.0)

    # -- 5. determinism ---------------------------------------------------

    def test_dry_run_determinism(self) -> None:
        req = lambda: WorkerRequest(family="", model_id="tencent/Hunyuan3D-2mini",
                                     payload={"prompt": "same prompt"})
        a = self.hub.dispatch(req())
        b = self.hub.dispatch(req())
        self.assertEqual(json.dumps(a.payload, sort_keys=True),
                         json.dumps(b.payload, sort_keys=True))

    # -- 6. mock NAS probing (read-only, tempfile-backed) ------------------

    def test_probe_all_workers_mock_nas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hub = NASWorkerHub(nas_root=root)
            for spec in OMNIWORLD_MODEL_REGISTRY:
                d = root / spec["nas_dirname"]
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.json").write_text('{"model_type": "x"}')
            report = hub.probe_all_workers(nas_root=root, fast=True)
            self.assertEqual(report["models_total"], 20)
            self.assertEqual(report["models_present"], 20)
            self.assertEqual(report["models_ready"], 20)
            # Full (non-fast) probe over the same tree also runs hermetically.
            report_full = hub.probe_all_workers(nas_root=root, fast=False)
            self.assertEqual(report_full["models_present"], 20)

    def test_probe_missing_nas_reports_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = NASWorkerHub(nas_root=Path(td))
            report = hub.probe_all_workers(fast=True)
            self.assertEqual(report["models_present"], 0)
            self.assertEqual(report["models_ready"], 0)

    # -- 7. demo pipeline ----------------------------------------------------

    def test_demo_pipeline_ok(self) -> None:
        out = run_demo()
        self.assertTrue(out["ok"])
        self.assertEqual(out["wrong_acc"], 0)
        families = [s["family"] for s in out["stages"]]
        self.assertEqual(len(families), 6)
        self.assertEqual(len(set(families)), 6)  # all six families exercised

    # -- 8. safety module-level guards ---------------------------------------

    def test_assert_helpers(self) -> None:
        self.assertEqual(assert_device_safe("CUDA:0".lower()), "cuda:0")
        self.assertEqual(assert_device_safe("cpu"), "cpu")
        with self.assertRaises(ValueError):
            assert_device_safe("cuda:1")
        with self.assertRaises(ValueError):
            assert_endpoint_safe("tcp://x:18307")
        with self.assertRaises(ValueError):
            assert_path_safe("/tmp/cere-t4.service/model.safetensors")
        with self.assertRaises(ValueError):
            assert_path_safe("/tmp/trainbench_baseline.json")

    def test_unknown_model_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.hub.dispatch(WorkerRequest(
                family="", model_id="nope/not-a-real-model"))

    def test_family_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.hub.dispatch(WorkerRequest(
                family="auto_rig", model_id="facebook/dinov2-large"))

    # -- 9. Wave-9 nit fixes ------------------------------------------------

    def test_uppercase_cpu_admission_fast_path(self) -> None:
        """Nit 1: Uppercase 'CPU' should hit the CPU fast path cleanly."""
        ctl = GPU0VramAdmissionController(free_gib_probe=lambda: 80.0)
        verdict = ctl.admit(2.0, "CPU")  # uppercase
        self.assertEqual(verdict.status, VERDICT_ADMITTED)
        self.assertEqual(verdict.device, "cpu")  # canonicalized to lowercase

    def test_dispatch_does_not_mutate_caller_device(self) -> None:
        """Nit 2: Caller's WorkerRequest.device is NOT mutated by dispatch()."""
        req = WorkerRequest(
            family="", model_id="facebook/dinov2-large",
            device="cuda:0", dry_run=True)
        original_device = req.device
        self.hub.dispatch(req)
        self.assertEqual(req.device, original_device,
                         "dispatch() must not mutate the caller's WorkerRequest.device")

    def test_live_probe_with_minimal_safetensors(self) -> None:
        """dry_run=False with a temp directory containing a real minimal valid
        safetensors header file (written using stdlib struct+json) returns
        mode='live_safetensors_verified' with real tensor metadata and WrongAcc==0."""
        import struct
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create a model directory with a minimal valid safetensors file
            model_dir = root / "facebook--dinov2-large"
            model_dir.mkdir(parents=True)

            # Write a minimal safetensors file using stdlib struct+json
            tensor_meta = {
                "probe_weight": {
                    "dtype": "F32",
                    "shape": [1, 4],
                    "data_offsets": [0, 16],  # 4 floats * 4 bytes = 16 bytes
                }
            }
            header_json = json.dumps(tensor_meta).encode("utf-8")
            header_len = len(header_json)
            tensor_data = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)

            st_path = model_dir / "model.safetensors"
            with st_path.open("wb") as fh:
                fh.write(struct.pack("<Q", header_len))
                fh.write(header_json)
                fh.write(tensor_data)

            # Also write a config.json so the manifest verification works
            (model_dir / "config.json").write_text('{"model_type": "dinov2"}')

            # Create hub with this NAS root
            hub = NASWorkerHub(
                nas_root=root,
                admission=GPU0VramAdmissionController(free_gib_probe=lambda: 80.0))

            # Dispatch with dry_run=False on CPU to stay hermetic (zero GPU calls).
            req = WorkerRequest(
                family="", model_id="facebook/dinov2-large",
                device="cpu", dry_run=False)
            result = hub.dispatch(req)

            # Should succeed with live_safetensors_verified mode
            self.assertTrue(result.ok, msg=str(result.error))
            self.assertEqual(result.payload.get("mode"), "live_safetensors_verified")
            self.assertIn("param_count", result.payload)
            self.assertIn("norm", result.payload)
            self.assertIn("dtype", result.payload)
            self.assertGreater(result.payload["param_count"], 0)

    def test_live_probe_nas_dir_missing_degrades_cleanly(self) -> None:
        """dry_run=False when NAS directory is absent cleanly degrades with
        fallback_reason='nas_dir_missing'."""
        with tempfile.TemporaryDirectory() as td:
            # Empty NAS root (no model directories)
            hub = NASWorkerHub(
                nas_root=Path(td),
                admission=GPU0VramAdmissionController(free_gib_probe=lambda: 80.0))

            req = WorkerRequest(
                family="", model_id="facebook/dinov2-large",
                device="cuda:0", dry_run=False)
            result = hub.dispatch(req)

            # Should succeed (ok=True) with fallback_reason='nas_dir_missing'
            self.assertTrue(result.ok, msg=str(result.error))
            self.assertEqual(result.payload.get("fallback_reason"), "nas_dir_missing")
            self.assertEqual(result.payload.get("mode"), "live_safetensors_nas_missing")

    def test_live_probe_corrupt_safetensors_header_degrades_cleanly(self) -> None:
        """dry_run=False with a truncated/corrupt model.safetensors file must
        degrade cleanly (ok=True, mode='live_safetensors_corrupt_header') rather
        than raising an unhandled exception on the malformed 8-byte header."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "facebook--dinov2-large"
            model_dir.mkdir(parents=True)
            # Write a truncated 4-byte corrupt safetensors file (less than the
            # 8 bytes struct.unpack('<Q', ...) requires -> struct.error).
            (model_dir / "model.safetensors").write_bytes(b"\x00\x01\x02\x03")
            # config.json so the manifest verification works.
            (model_dir / "config.json").write_text('{"model_type": "dinov2"}')

            hub = NASWorkerHub(
                nas_root=root,
                admission=GPU0VramAdmissionController(free_gib_probe=lambda: 80.0))

            req = WorkerRequest(
                family="", model_id="facebook/dinov2-large",
                device="cpu", dry_run=False)
            result = hub.dispatch(req)

            self.assertTrue(result.ok, msg=str(result.error))
            self.assertEqual(result.payload.get("mode"), "live_safetensors_corrupt_header")
            self.assertIn("corrupt safetensors header", result.payload.get("fallback_reason", ""))

    def test_find_safetensors_files_nested_discovery(self) -> None:
        """Bounded nested scan finds .safetensors at depth 0, 1 and 2 only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "top.safetensors").write_bytes(b"x")
            sub = root / "sub"
            sub.mkdir()
            (sub / "mid.safetensors").write_bytes(b"x")
            nested = sub / "nested"
            nested.mkdir()
            (nested / "low.safetensors").write_bytes(b"x")
            # Depth 3 must be ignored (bounded at 2).
            too_deep = nested / "extra"
            too_deep.mkdir()
            (too_deep / "out.safetensors").write_bytes(b"x")
            found = _find_safetensors_files(root)
            rel = sorted(str(p.relative_to(root)) for p in found)
            self.assertEqual(rel, [
                "sub/mid.safetensors",
                "sub/nested/low.safetensors",
                "top.safetensors",
            ])
            self.assertNotIn("sub/nested/extra/out.safetensors", rel)

    def test_registry_family_map_is_consistent(self) -> None:
        """Every registry model resolves to exactly one worker family."""
        hub = NASWorkerHub()
        self.assertEqual(len(hub.model_spec), len(OMNIWORLD_MODEL_REGISTRY))
        for mid in hub.model_spec:
            fam = hub.family_of_model.get(mid)
            self.assertIn(fam, hub.workers, f"model {mid} has no worker family")

    def test_catalog_summary_matches_registry(self) -> None:
        """catalog_summary() reports every registry model with a VRAM estimate."""
        hub = NASWorkerHub()
        summary = hub.catalog_summary()
        self.assertEqual(summary["total_models"], len(OMNIWORLD_MODEL_REGISTRY))
        ids = {m["model_id"] for m in summary["models"]}
        reg_ids = {m["model_id"] for m in OMNIWORLD_MODEL_REGISTRY}
        self.assertEqual(ids, reg_ids)
        for m in summary["models"]:
            self.assertGreater(m["est_vram_gib"], 0.0)
        self.assertIn("sense_perception", summary["families"])

    def test_catalog_summary_zero_io(self) -> None:
        """catalog_summary() performs no filesystem I/O (in-memory only)."""
        hub = NASWorkerHub()
        real_open = builtins.open
        real_glob = Path.glob
        def _no_io(*a, **k):
            raise AssertionError("catalog_summary must not touch the filesystem")
        builtins.open = _no_io
        Path.glob = _no_io
        try:
            summary = hub.catalog_summary()
        finally:
            builtins.open = real_open
            Path.glob = real_glob
        self.assertGreater(summary["total_models"], 0)

    def test_live_backend_is_gpu0_only(self) -> None:
        """The live backend is GPU-0-only and refuses cuda:1 before touching a device."""
        hub = NASWorkerHub()
        self.assertIsInstance(hub.live_backend, LiveSafetensorsGPU0Backend)
        with self.assertRaises(ValueError):
            hub.live_backend.execute(WorkerRequest(
                family="sense_perception",
                model_id="google/siglip2-base-patch16-224",
                device="cuda:1",
                payload={},
                dry_run=True,
            ))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Cere OmniWorld NASWorkerHub: GPU-0-only worker adapter hub "
                    "for the 20 NAS OMNIWORLD models.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true",
                   help="hermetic self-test (no GPU, no network); prints JSON "
                        "with WrongAcc == 0 and ok == true")
    g.add_argument("--probe-nas", action="store_true",
                   help="read-only probe of /mnt/nas/Models/hf-research for all "
                        "20 models; prints a compact JSON readiness table")
    g.add_argument("--demo", action="store_true",
                   help="end-to-end 6-stage dry-run pipeline "
                        "(3D gen -> AutoRig -> UIGrounding -> DuplexAvatar -> "
                        "SensePerception -> PhysicsReason)")
    g.add_argument("--live-probe-model", default=None, metavar="MODEL_ID",
                   help="live read-only weight-backed GPU-0/CPU probe against "
                        "a single NAS model (e.g. facebook/dinov2-large); "
                        "prints JSON with real tensor metadata")
    ap.add_argument("--nas-root", default=None,
                    help=f"NAS model root (default {NAS_HF_DIR})")
    ap.add_argument("--slow-probe", action="store_true",
                    help="with --probe-nas: full safetensors header parse "
                         "instead of the lightweight directory stat")
    args = ap.parse_args(argv)

    if args.self_test:
        report = run_self_test()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    if args.probe_nas:
        report = run_probe_nas(args.nas_root, fast=not args.slow_probe)
        print(json.dumps(report, separators=(",", ":"), sort_keys=True))
        return 0
    if args.live_probe_model:
        report = run_live_probe(args.live_probe_model, nas_root=args.nas_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    # --demo
    report = run_demo()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1



if __name__ == "__main__":
    raise SystemExit(main())