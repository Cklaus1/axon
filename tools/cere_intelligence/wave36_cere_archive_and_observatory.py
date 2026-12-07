"""Wave 36 - ``cere archive``: original-precision archive engine, 30-model observatory and NAS watchdog.

Pure Python stdlib, offline, deterministic.  Heavy storage defaults live on the UGREEN NAS.
Every timestamp is Eastern Time (``EST``/``EDT``).  The module never opens a network socket and
never writes anywhere except an explicitly requested, safety-validated report path.

Catalog parameter counts, precision tiers and sizes are approximate *planning* figures
(``figures_are_estimates=True``).  Real precision is always re-derived from a local checkpoint by
``detect_precision_tier`` / ``cere archive inspect``.

Fail-closed rules enforced here:
* original-precision checkpoints (BF16 / FP8 / NVFP4 / mixed) are never overwritten;
* the production GPU-1 endpoint (port 18307), ``cere-t4.service`` and
  ``axon_tools_perf_baseline.json`` are hard-blocked by ``validate_non_prod_endpoint`` /
  ``validate_writable_path``;
* ``MemAvailable`` must be at least 68 GiB before heavy work, and the NAS must keep a free reserve.
"""
from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote
from zoneinfo import ZoneInfo

__all__ = [
    "DEFAULT_INTELLIGENCE_LIBRARY_ROOT", "DEFAULT_HF_RESEARCH_ROOT", "DEFAULT_BIOLOGY_ARCHIVE_ROOT",
    "ET_ZONE", "now_et_str", "SafetyViolationError", "validate_non_prod_endpoint", "validate_writable_path",
    "PrecisionTier", "PrecisionPreservationPolicy", "CheckpointArtifact", "OriginalCheckpointOverwriteError",
    "detect_precision_tier", "Sha256Manifest", "ManifestVerification", "build_sha256_manifest",
    "verify_sha256_manifest", "StorageEstimate", "estimate_checkpoint_storage_gb", "MemGuardResult",
    "check_mem_available_guard", "NasCapacityGuardResult", "check_nas_capacity_guard", "ObservatoryEntry",
    "OBSERVATORY_CATALOG", "OLMO_3_1_32B_STAGES", "DEEPSEEK_V4_STAGES", "KIMI_K3_1_PRO_PROFILE",
    "BIOLOGY_NON_LLM_MODELS", "ArchaeologyStage", "MultiStageArchaeologyPlan", "build_archaeology_plan",
    "CAPABILITY_AXES", "ModelIntelligenceFingerprint", "CheckpointStatus", "WatchdogScanResult",
    "scan_completed_checkpoints", "DonorContributionRank", "rank_marginal_donor_contributions", "main",
]

# --------------------------------------------------------------------------------------
# Storage roots (UGREEN NAS) and Eastern-Time helpers
# --------------------------------------------------------------------------------------
DEFAULT_INTELLIGENCE_LIBRARY_ROOT = Path("/mnt/nas/Models/cere-intelligence-library")
DEFAULT_HF_RESEARCH_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_BIOLOGY_ARCHIVE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/biology")
NAS_MOUNT = Path("/mnt/nas")

ET_ZONE = ZoneInfo("America/New_York")
GIB = 1 << 30
TIB = 1 << 40
MIN_MEM_AVAILABLE_GIB = 68.0
MIN_NAS_FREE_RESERVE_GIB = 500.0


def now_et_str() -> str:
    """Current Eastern Time as ``YYYY-MM-DD HH:MM:SS EST|EDT``."""
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S %Z")


# --------------------------------------------------------------------------------------
# Fail-closed production safety validators
# --------------------------------------------------------------------------------------
PROD_GPU1_PORT = 18307
PROD_SERVICE_NAME = "cere-t4.service"
PROD_BASELINE_FILENAME = "axon_tools_perf_baseline.json"
_PROD_PORT_RE = re.compile(r"(?<!\d)0*%d(?!\d)" % PROD_GPU1_PORT)


class SafetyViolationError(RuntimeError):
    """Raised when an action would touch production GPU 1 or its protected files."""


def validate_non_prod_endpoint(endpoint: Any) -> str:
    """Return ``endpoint`` as text, or raise if it can address the production GPU-1 service."""
    text = str(endpoint).strip()
    normalized = unquote(unicodedata.normalize("NFKC", text))
    if _PROD_PORT_RE.search(normalized):
        raise SafetyViolationError(f"endpoint {text!r} targets production port {PROD_GPU1_PORT}; blocked")
    if PROD_SERVICE_NAME in normalized.lower():
        raise SafetyViolationError(f"endpoint {text!r} references {PROD_SERVICE_NAME}; blocked")
    return text


def validate_writable_path(path: Any) -> Path:
    """Return ``path`` as a ``Path`` or raise if writing there would touch protected prod state."""
    text = str(path)
    lowered = unquote(unicodedata.normalize("NFKC", text)).lower()
    if PROD_BASELINE_FILENAME in lowered:
        raise SafetyViolationError(f"write to {PROD_BASELINE_FILENAME} is blocked: {text!r}")
    if PROD_SERVICE_NAME in lowered:
        raise SafetyViolationError(f"write to {PROD_SERVICE_NAME} is blocked: {text!r}")
    return Path(text)


# --------------------------------------------------------------------------------------
# Original-precision preservation policy
# --------------------------------------------------------------------------------------
class OriginalCheckpointOverwriteError(RuntimeError):
    """Raised when something tries to overwrite an original-precision checkpoint."""


class PrecisionTier(enum.Enum):
    ORIGINAL_BF16 = "original_bf16"
    ORIGINAL_FP8 = "original_fp8"
    ORIGINAL_NVFP4 = "original_nvfp4"
    ORIGINAL_MIXED = "original_mixed"
    THIRD_PARTY_QUANTIZED = "third_party_quantized"

    @property
    def rank(self) -> int:
        return _TIER_RANK[self]

    @property
    def is_original(self) -> bool:
        return self is not PrecisionTier.THIRD_PARTY_QUANTIZED

    @property
    def bytes_per_param(self) -> Fraction:
        return _TIER_BYTES[self]

    @classmethod
    def parse(cls, value: "str | PrecisionTier") -> "PrecisionTier":
        if isinstance(value, PrecisionTier):
            return value
        key = str(value).strip().lower().replace("-", "_")
        for tier in cls:
            if key in (tier.value, tier.name.lower()):
                return tier
        alias = {"bf16": cls.ORIGINAL_BF16, "fp8": cls.ORIGINAL_FP8, "nvfp4": cls.ORIGINAL_NVFP4,
                 "mixed": cls.ORIGINAL_MIXED, "third_party": cls.THIRD_PARTY_QUANTIZED,
                 "quantized": cls.THIRD_PARTY_QUANTIZED, "gguf": cls.THIRD_PARTY_QUANTIZED,
                 "awq": cls.THIRD_PARTY_QUANTIZED, "gptq": cls.THIRD_PARTY_QUANTIZED,
                 "exl2": cls.THIRD_PARTY_QUANTIZED, "bnb": cls.THIRD_PARTY_QUANTIZED}
        if key in alias:
            return alias[key]
        raise ValueError(f"unknown precision tier {value!r}")


_TIER_RANK = {PrecisionTier.ORIGINAL_BF16: 100, PrecisionTier.ORIGINAL_FP8: 90,
              PrecisionTier.ORIGINAL_NVFP4: 80, PrecisionTier.ORIGINAL_MIXED: 70,
              PrecisionTier.THIRD_PARTY_QUANTIZED: 10}
# Planning bytes per parameter.  NVFP4 = 4-bit values + one FP8 scale per 16 values = 9/16 byte.
_TIER_BYTES = {PrecisionTier.ORIGINAL_BF16: Fraction(2), PrecisionTier.ORIGINAL_FP8: Fraction(1),
               PrecisionTier.ORIGINAL_NVFP4: Fraction(9, 16), PrecisionTier.ORIGINAL_MIXED: Fraction(3, 2),
               PrecisionTier.THIRD_PARTY_QUANTIZED: Fraction(9, 16)}
THIRD_PARTY_FORMATS = ("GGUF", "AWQ", "GPTQ", "EXL2", "BNB")


@dataclass(frozen=True)
class CheckpointArtifact:
    name: str
    path: str
    precision_tier: PrecisionTier

    @property
    def is_original(self) -> bool:
        return self.precision_tier.is_original

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": self.path, "precision_tier": self.precision_tier.value,
                "is_original": self.is_original, "rank": self.precision_tier.rank}


class PrecisionPreservationPolicy:
    """Always prefer the highest original precision; never overwrite an original checkpoint."""

    @staticmethod
    def select_preferred(candidates: Sequence[CheckpointArtifact]) -> CheckpointArtifact:
        if not candidates:
            raise ValueError("no candidates to select from")
        return sorted(candidates, key=lambda c: (-c.precision_tier.rank, c.name, c.path))[0]

    @staticmethod
    def check_overwrite_allowed(existing_artifact: CheckpointArtifact | None,
                                incoming_artifact: CheckpointArtifact) -> tuple[bool, str]:
        """``(allowed, reason)``.  Any existing ``original_*`` checkpoint can never be overwritten."""
        if existing_artifact is None:
            return True, "no existing artifact"
        if existing_artifact.is_original:
            return False, (f"{existing_artifact.name!r} is an original-precision checkpoint "
                           f"({existing_artifact.precision_tier.value}); overwrite forbidden")
        if incoming_artifact.precision_tier.rank < existing_artifact.precision_tier.rank:
            return False, "incoming artifact has lower precision rank than the existing artifact"
        return True, "existing artifact is a third-party quantization and incoming is not lower precision"

    can_overwrite = check_overwrite_allowed

    @classmethod
    def enforce_no_overwrite(cls, existing_artifact: CheckpointArtifact | None,
                             incoming_artifact: CheckpointArtifact) -> None:
        allowed, reason = cls.check_overwrite_allowed(existing_artifact, incoming_artifact)
        if not allowed:
            if existing_artifact is not None and existing_artifact.is_original:
                raise OriginalCheckpointOverwriteError(reason)
            raise ValueError(reason)


_THIRD_PARTY_NAME_RE = re.compile(r"(?:^|[-_.])(gguf|awq|gptq|exl2|bnb|bitsandbytes)(?:$|[-_.\d])", re.I)
_THIRD_PARTY_METHODS = {"awq", "gptq", "bitsandbytes", "bnb", "exl2", "gguf", "aqlm", "hqq", "quip", "eetq"}


def detect_precision_tier(checkpoint_dir: Path | str) -> PrecisionTier:
    """Classify a local checkpoint directory from its file names and ``config.json``."""
    d = Path(checkpoint_dir)
    if _THIRD_PARTY_NAME_RE.search(d.name):
        return PrecisionTier.THIRD_PARTY_QUANTIZED
    if d.is_dir() and any(p.suffix.lower() == ".gguf" for p in d.iterdir()):
        return PrecisionTier.THIRD_PARTY_QUANTIZED
    cfg: dict[str, Any] = {}
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            cfg = {}
    except (OSError, ValueError):
        cfg = {}
    quant = cfg.get("quantization_config")
    if isinstance(quant, dict):
        method = str(quant.get("quant_method", "")).lower()
        blob = json.dumps(quant).lower()
        if method in _THIRD_PARTY_METHODS or quant.get("load_in_4bit") or quant.get("load_in_8bit"):
            return PrecisionTier.THIRD_PARTY_QUANTIZED
        if "nvfp4" in blob or "nvfp4" in method:
            return PrecisionTier.ORIGINAL_NVFP4
        if "mxfp4" in blob:
            return PrecisionTier.ORIGINAL_MIXED
        if "fp8" in blob or "float8" in blob:
            return PrecisionTier.ORIGINAL_FP8
        return PrecisionTier.ORIGINAL_MIXED
    dtype = str(cfg.get("torch_dtype", cfg.get("dtype", ""))).lower()
    if "bfloat16" in dtype or dtype == "bf16":
        return PrecisionTier.ORIGINAL_BF16
    if "float8" in dtype or dtype == "fp8":
        return PrecisionTier.ORIGINAL_FP8
    return PrecisionTier.ORIGINAL_MIXED


# --------------------------------------------------------------------------------------
# SHA-256 manifests, storage calculator, capacity guards
# --------------------------------------------------------------------------------------
_CHUNK = 1 << 20


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _iter_files(root: Path, ignore: Iterable[str] = ()) -> list[tuple[str, Path]]:
    skip = set(ignore)
    out: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            if rel not in skip:
                out.append((rel, full))
    return out


def _manifest_digest(files: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [f"{files[k]['sha256']}  {files[k]['size_bytes']}  {k}" for k in sorted(files)]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


@dataclass
class Sha256Manifest:
    root: str
    files: dict[str, dict[str, Any]]
    file_count: int
    size_bytes: int
    manifest_sha256: str
    created_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Sha256Manifest":
        return cls(root=str(data.get("root", "")), files={k: dict(v) for k, v in data["files"].items()},
                   file_count=int(data["file_count"]), size_bytes=int(data["size_bytes"]),
                   manifest_sha256=str(data["manifest_sha256"]), created_at_et=str(data.get("created_at_et", "")))


def build_sha256_manifest(checkpoint_dir: Path | str, ignore: Iterable[str] = ()) -> Sha256Manifest:
    """Streaming SHA-256 of every file under ``checkpoint_dir`` (read-only)."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    files: dict[str, dict[str, Any]] = {}
    for rel, full in _iter_files(root, ignore):
        digest, size = _sha256_file(full)
        files[rel] = {"sha256": digest, "size_bytes": size}
    return Sha256Manifest(root=str(root), files=files, file_count=len(files),
                          size_bytes=sum(v["size_bytes"] for v in files.values()),
                          manifest_sha256=_manifest_digest(files), created_at_et=now_et_str())


@dataclass
class ManifestVerification:
    ok: bool
    files_checked: int
    missing: list[str]
    corrupted: list[str]
    size_mismatch: list[str]
    extra: list[str]
    manifest_sha256_ok: bool
    verified_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def verify_sha256_manifest(checkpoint_dir: Path | str, manifest: "Sha256Manifest | Mapping[str, Any]",
                           ignore: Iterable[str] = ()) -> ManifestVerification:
    """Check every manifest file exists with matching size and hash; report extra files too."""
    m = manifest if isinstance(manifest, Sha256Manifest) else Sha256Manifest.from_dict(manifest)
    root = Path(checkpoint_dir)
    root_resolved = root.resolve()
    missing: list[str] = []
    corrupted: list[str] = []
    sizes: list[str] = []
    for rel in sorted(m.files):
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            corrupted.append(rel)
            continue
        full = root / rel_path
        try:
            full_resolved = full.resolve()
            full_resolved.relative_to(root_resolved)
        except (OSError, ValueError):
            corrupted.append(rel)
            continue
        if not full_resolved.is_file():
            missing.append(rel)
            continue
        digest, size = _sha256_file(full_resolved)
        if size != int(m.files[rel]["size_bytes"]):
            sizes.append(rel)
            corrupted.append(rel)
        elif digest != m.files[rel]["sha256"]:
            corrupted.append(rel)
    present = {rel for rel, _ in _iter_files(root, ignore)} if root.is_dir() else set()
    extra = sorted(present - set(m.files))
    digest_ok = _manifest_digest(m.files) == m.manifest_sha256
    return ManifestVerification(ok=not (missing or corrupted or extra) and digest_ok, files_checked=len(m.files),
                                missing=missing, corrupted=corrupted, size_mismatch=sizes, extra=extra,
                                manifest_sha256_ok=digest_ok, verified_at_et=now_et_str())


@dataclass(frozen=True)
class StorageEstimate:
    total_params: int
    precision_tier: str
    bytes_per_param: float
    overhead_ratio: float
    total_bytes: int
    gib: float
    tib: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def estimate_checkpoint_storage_gb(total_params: int, precision_tier: "PrecisionTier | str",
                                   overhead_ratio: float = 1.05) -> StorageEstimate:
    """Exact bytes (ceil of ``params * bytes_per_param * overhead``) with GiB / TiB views."""
    if total_params < 0:
        raise ValueError("total_params must be non-negative")
    if overhead_ratio < 1.0:
        raise ValueError("overhead_ratio must be >= 1.0")
    tier = PrecisionTier.parse(precision_tier)
    exact = Fraction(int(total_params)) * tier.bytes_per_param * Fraction(str(overhead_ratio))
    total_bytes = math.ceil(exact)
    return StorageEstimate(int(total_params), tier.value, float(tier.bytes_per_param), float(overhead_ratio),
                           total_bytes, total_bytes / GIB, total_bytes / TIB)


@dataclass(frozen=True)
class MemGuardResult:
    passed: bool
    available_gib: float | None
    min_gib: float
    source: str
    reason: str
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_MEMAVAIL_RE = re.compile(r"^MemAvailable:\s+(\d+)\s*kB\s*$", re.M)


def check_mem_available_guard(min_gib: float = MIN_MEM_AVAILABLE_GIB, meminfo_text: str | None = None,
                              mem_available_gib: float | None = None) -> MemGuardResult:
    """Fail closed unless ``MemAvailable >= min_gib`` GiB (value, text, or real ``/proc/meminfo``)."""
    source = "injected_gib"
    available: float | None = None
    if mem_available_gib is not None:
        available = float(mem_available_gib)
    else:
        text = meminfo_text
        source = "injected_meminfo"
        if text is None:
            source = "/proc/meminfo"
            try:
                text = Path("/proc/meminfo").read_text(encoding="utf-8")
            except OSError:
                text = ""
        match = _MEMAVAIL_RE.search(text)
        if match:
            available = int(match.group(1)) * 1024 / GIB
    if available is None:
        return MemGuardResult(False, None, float(min_gib), source, "MemAvailable unreadable; failing closed",
                              now_et_str())
    passed = available >= min_gib
    reason = (f"MemAvailable {available:.2f} GiB >= {min_gib:.2f} GiB" if passed
              else f"MemAvailable {available:.2f} GiB < required {min_gib:.2f} GiB")
    return MemGuardResult(passed, available, float(min_gib), source, reason, now_et_str())


@dataclass(frozen=True)
class NasCapacityGuardResult:
    passed: bool
    target_root: str
    on_nas: bool
    free_gib: float | None
    required_gib: float
    min_free_reserve_gib: float
    free_after_gib: float | None
    reason: str
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _nearest_existing(path: Path) -> Path:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _is_nas_mounted(existing: Path) -> bool:
    """True iff ``NAS_MOUNT`` or an existing mountpoint underneath it is genuinely mounted."""
    candidates = [p for p in (existing, *existing.parents) if p == NAS_MOUNT or NAS_MOUNT in p.parents]
    if NAS_MOUNT not in candidates:
        candidates.append(NAS_MOUNT)
    return any(os.path.ismount(p) for p in candidates)


def check_nas_capacity_guard(target_root: Path | str, required_gib: float,
                             min_free_reserve_gib: float = MIN_NAS_FREE_RESERVE_GIB,
                             free_gib_override: float | None = None) -> NasCapacityGuardResult:
    """Require ``free - required >= reserve``.  Under ``/mnt/nas`` an unmounted NAS fails closed."""
    target = Path(target_root)
    on_nas = target == NAS_MOUNT or NAS_MOUNT in target.parents
    free: float | None
    if free_gib_override is not None:
        free = float(free_gib_override)
    else:
        existing = _nearest_existing(target)
        if on_nas and (
            not (existing == NAS_MOUNT or NAS_MOUNT in existing.parents)
            or not _is_nas_mounted(existing)
        ):
            return NasCapacityGuardResult(False, str(target), on_nas, None, float(required_gib),
                                          float(min_free_reserve_gib), None,
                                          "NAS is not mounted; refusing to fall back to another disk", now_et_str())
        try:
            free = shutil.disk_usage(existing).free / GIB
        except OSError:
            free = None
    if free is None:
        return NasCapacityGuardResult(False, str(target), on_nas, None, float(required_gib),
                                      float(min_free_reserve_gib), None, "free space unreadable; failing closed",
                                      now_et_str())
    after = free - required_gib
    passed = after >= min_free_reserve_gib
    reason = (f"free {free:.1f} GiB - required {required_gib:.1f} GiB leaves {after:.1f} GiB "
              f"{'>=' if passed else '<'} reserve {min_free_reserve_gib:.1f} GiB")
    return NasCapacityGuardResult(passed, str(target), on_nas, float(free), float(required_gib),
                                  float(min_free_reserve_gib), float(after), reason, now_et_str())


# --------------------------------------------------------------------------------------
# Observatory catalog (exactly 30 models) and multi-stage archaeology
# --------------------------------------------------------------------------------------
CAPABILITY_AXES: tuple[str, ...] = (
    "chat", "code", "math", "reasoning", "multilingual", "vision", "audio", "long_context", "agentic",
    "protein", "genomics", "single_cell", "knowledge_base")

OLMO_3_1_32B_STAGES: tuple[str, ...] = ("Base", "SFT", "DPO", "Instruct", "Think")
DEEPSEEK_V4_STAGES: tuple[str, ...] = ("DeepSeek-V4", "DeepSeek-V4.1", "DeepSeek-V4.1-1017")
BIOLOGY_NON_LLM_MODELS: tuple[str, ...] = ("ESM-2", "AlphaFold", "Nucleotide Transformer", "scGPT", "UniProt")


@dataclass(frozen=True)
class ObservatoryEntry:
    model_id: str
    family: str
    modality: str
    total_params: int
    active_params: int
    precision_tier: PrecisionTier
    storage_root: Path
    stages: tuple[str, ...]
    capability_tags: tuple[str, ...]
    estimated_gib: float
    domain: str = "llm"
    figures_are_estimates: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["precision_tier"] = self.precision_tier.value
        d["storage_root"] = str(self.storage_root)
        d["stages"] = list(self.stages)
        d["capability_tags"] = list(self.capability_tags)
        return d


@dataclass(frozen=True)
class KimiStructuralProfile:
    model_id: str
    total_params: int
    num_experts: int
    num_layers: int
    architecture: str
    top_k_experts: int
    shared_experts: int
    active_params: int

    @property
    def expert_active_fraction(self) -> float:
        return self.top_k_experts / self.num_experts

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["expert_active_fraction"] = self.expert_active_fraction
        return d


KIMI_K3_1_PRO_PROFILE = KimiStructuralProfile(
    model_id="Kimi-K3.1-Pro", total_params=2_800_000_000_000, num_experts=896, num_layers=93,
    architecture="Latent MoE + KDA", top_k_experts=8, shared_experts=1, active_params=70_000_000_000)

_T = PrecisionTier


def _entry(model_id: str, family: str, modality: str, total: int, active: int, tier: PrecisionTier,
           root: Path, stages: Sequence[str], tags: Sequence[str], domain: str = "llm",
           gib_override: float | None = None) -> ObservatoryEntry:
    gib = gib_override if gib_override is not None else round(estimate_checkpoint_storage_gb(total, tier).gib, 3)
    return ObservatoryEntry(model_id, family, modality, total, active, tier, root / model_id, tuple(stages),
                            tuple(tags), float(gib), domain)


def _build_catalog() -> tuple[ObservatoryEntry, ...]:
    hf, lib, bio = DEFAULT_HF_RESEARCH_ROOT, DEFAULT_INTELLIGENCE_LIBRARY_ROOT, DEFAULT_BIOLOGY_ARCHIVE_ROOT
    b = 1_000_000_000
    rows: list[ObservatoryEntry] = [
        # --- multi-stage lineages -------------------------------------------------------
        _entry("OLMo-3.1-32B", "OLMo", "text", 32 * b, 32 * b, _T.ORIGINAL_BF16, hf, OLMO_3_1_32B_STAGES,
               ("chat", "reasoning", "math", "code")),
        _entry("DeepSeek-V4", "DeepSeek", "text", 671 * b, 37 * b, _T.ORIGINAL_FP8, hf, DEEPSEEK_V4_STAGES[:1],
               ("chat", "code", "math", "long_context")),
        _entry("DeepSeek-V4.1", "DeepSeek", "text", 671 * b, 37 * b, _T.ORIGINAL_FP8, hf, DEEPSEEK_V4_STAGES[:2],
               ("chat", "code", "math", "agentic", "long_context")),
        _entry("DeepSeek-V4.1-1017", "DeepSeek", "text", 671 * b, 37 * b, _T.ORIGINAL_FP8, hf, DEEPSEEK_V4_STAGES,
               ("chat", "code", "math", "agentic", "reasoning", "long_context")),
        _entry(KIMI_K3_1_PRO_PROFILE.model_id, "Kimi", "text", KIMI_K3_1_PRO_PROFILE.total_params,
               KIMI_K3_1_PRO_PROFILE.active_params, _T.ORIGINAL_MIXED, lib / "frontier", ("Release",),
               ("chat", "code", "math", "reasoning", "agentic", "long_context")),
        # --- non-LLM scientific foundation models ---------------------------------------
        _entry("ESM-2", "ESM", "protein-sequence", 15 * b, 15 * b, _T.ORIGINAL_BF16, bio, ("Release",),
               ("protein",), "biology"),
        _entry("AlphaFold", "AlphaFold", "protein-structure", 93_000_000, 93_000_000, _T.ORIGINAL_MIXED, bio,
               ("Release",), ("protein",), "biology"),
        _entry("Nucleotide Transformer", "Nucleotide Transformer", "genomics-sequence", 2_500_000_000,
               2_500_000_000, _T.ORIGINAL_MIXED, bio, ("Release",), ("genomics",), "biology"),
        _entry("scGPT", "scGPT", "single-cell", 53_000_000, 53_000_000, _T.ORIGINAL_MIXED, bio, ("Release",),
               ("single_cell",), "biology"),
        _entry("UniProt", "UniProt", "protein-knowledge-base", 0, 0, _T.ORIGINAL_MIXED, bio, ("Snapshot",),
               ("protein", "knowledge_base"), "biology", gib_override=120.0),
        # --- frontier open-weights LLMs --------------------------------------------------
        _entry("Llama-4-Maverick", "Llama", "text+vision", 400 * b, 17 * b, _T.ORIGINAL_FP8, hf, ("Instruct",),
               ("chat", "vision", "multilingual", "code")),
        _entry("Llama-4-Scout", "Llama", "text+vision", 109 * b, 17 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("chat", "vision", "long_context")),
        _entry("Qwen3-235B-A22B", "Qwen", "text", 235 * b, 22 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("chat", "reasoning", "multilingual", "code", "math")),
        _entry("Qwen3-32B", "Qwen", "text", 32_800_000_000, 32_800_000_000, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("chat", "reasoning", "multilingual")),
        _entry("Qwen3-Coder-480B-A35B", "Qwen", "text", 480 * b, 35 * b, _T.ORIGINAL_FP8, hf, ("Instruct",),
               ("code", "agentic", "long_context")),
        _entry("Qwen3-Next-80B-A3B", "Qwen", "text", 80 * b, 3 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("chat", "long_context", "reasoning")),
        _entry("Qwen3-VL-235B-A22B", "Qwen", "text+vision", 235 * b, 22 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("vision", "chat", "multilingual")),
        _entry("Qwen3-Omni-30B-A3B", "Qwen", "omni", 30 * b, 3 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("vision", "audio", "chat")),
        _entry("gpt-oss-120b", "gpt-oss", "text", 117 * b, 5_100_000_000, _T.ORIGINAL_MIXED, hf, ("Release",),
               ("reasoning", "agentic", "code", "math")),
        _entry("gpt-oss-20b", "gpt-oss", "text", 21 * b, 3_600_000_000, _T.ORIGINAL_MIXED, hf, ("Release",),
               ("reasoning", "agentic", "code")),
        _entry("GLM-4.5", "GLM", "text", 355 * b, 32 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("agentic", "code", "reasoning", "multilingual")),
        _entry("GLM-4.5-Air", "GLM", "text", 106 * b, 12 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("agentic", "chat", "reasoning")),
        _entry("Kimi-K2-Instruct", "Kimi", "text", 1_040 * b, 32 * b, _T.ORIGINAL_FP8, hf, ("Instruct",),
               ("agentic", "code", "chat", "long_context")),
        _entry("MiniMax-M2", "MiniMax", "text", 230 * b, 10 * b, _T.ORIGINAL_FP8, hf, ("Release",),
               ("agentic", "code", "reasoning")),
        _entry("Mistral-Small-3.2-24B", "Mistral", "text+vision", 24 * b, 24 * b, _T.ORIGINAL_BF16, hf,
               ("Instruct",), ("chat", "vision", "multilingual")),
        _entry("Gemma-3-27B", "Gemma", "text+vision", 27 * b, 27 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("chat", "vision", "multilingual", "long_context")),
        _entry("Phi-4", "Phi", "text", 14 * b, 14 * b, _T.ORIGINAL_BF16, hf, ("Release",),
               ("reasoning", "math", "code")),
        _entry("DeepSeek-R1", "DeepSeek", "text", 671 * b, 37 * b, _T.ORIGINAL_FP8, hf, ("Release",),
               ("reasoning", "math", "code")),
        _entry("Whisper-large-v3", "Whisper", "audio", 1_550_000_000, 1_550_000_000, _T.ORIGINAL_MIXED, hf,
               ("Release",), ("audio", "multilingual")),
        _entry("Nemotron-Nano-9B-v2", "Nemotron", "text", 9 * b, 9 * b, _T.ORIGINAL_BF16, hf, ("Instruct",),
               ("reasoning", "chat", "code")),
    ]
    ids = [r.model_id for r in rows]
    if len(rows) != 30 or len(set(ids)) != 30:  # pragma: no cover - guards future edits
        raise RuntimeError("observatory catalog must contain exactly 30 distinct models")
    return tuple(rows)


OBSERVATORY_CATALOG: tuple[ObservatoryEntry, ...] = _build_catalog()
_CATALOG_BY_KEY = {e.model_id.lower(): e for e in OBSERVATORY_CATALOG}


def get_catalog_entry(model_id: str) -> ObservatoryEntry:
    try:
        return _CATALOG_BY_KEY[model_id.strip().lower()]
    except KeyError:
        raise KeyError(f"unknown observatory model {model_id!r}") from None


def filter_catalog(domain: str | None = None, modality: str | None = None, precision: str | None = None,
                   family: str | None = None) -> list[ObservatoryEntry]:
    tier = PrecisionTier.parse(precision) if precision else None
    out = []
    for e in OBSERVATORY_CATALOG:
        if domain and e.domain.lower() != domain.lower():
            continue
        if modality and modality.lower() not in e.modality.lower():
            continue
        if tier and e.precision_tier is not tier:
            continue
        if family and family.lower() != e.family.lower():
            continue
        out.append(e)
    return out


@dataclass(frozen=True)
class ArchaeologyStage:
    index: int
    name: str
    model_id: str
    path: str
    parent_stage: str | None
    total_params: int
    precision_tier: str
    estimated_gib: float
    objective: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MultiStageArchaeologyPlan:
    lineage: str
    family: str
    storage_root: str
    stages: tuple[ArchaeologyStage, ...]
    total_estimated_gib: float
    structural_profile: dict[str, Any] | None
    notes: tuple[str, ...]
    planned_at_et: str

    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stages)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["stages"] = [s.to_dict() for s in self.stages]
        d["stage_names"] = list(self.stage_names)
        d["notes"] = list(self.notes)
        return d


_OLMO_OBJECTIVES = {
    "Base": "pretrained base weights; diff anchor", "SFT": "supervised fine-tuning delta vs Base",
    "DPO": "preference-optimisation delta vs SFT", "Instruct": "instruct post-training delta vs DPO",
    "Think": "reasoning (think) delta vs Instruct"}
_LINEAGE_ALIASES = {
    "olmo-3.1-32b": "olmo-3.1-32b", "olmo3.1-32b": "olmo-3.1-32b",
    "deepseek-v4": "deepseek-v4", "deepseek-v4.1": "deepseek-v4", "deepseek-v4.1-1017": "deepseek-v4",
    "kimi-k3.1-pro": "kimi-k3.1-pro", "biology-non-llm": "biology-non-llm", "biology": "biology-non-llm",
}


def _stage(index: int, name: str, entry: ObservatoryEntry, root: Path, parent: str | None,
           objective: str, tier: PrecisionTier | None = None, params: int | None = None) -> ArchaeologyStage:
    t = tier or entry.precision_tier
    n = entry.total_params if params is None else params
    gib = round(estimate_checkpoint_storage_gb(n, t).gib, 3) if n else entry.estimated_gib
    return ArchaeologyStage(index, name, entry.model_id, str(root), parent, n, t.value, float(gib), objective)


def build_archaeology_plan(lineage_name: str, storage_root: Path | str | None = None) -> MultiStageArchaeologyPlan:
    key = _LINEAGE_ALIASES.get(lineage_name.strip().lower())
    if key is None:
        raise KeyError(f"unknown lineage {lineage_name!r}; supported: olmo-3.1-32b, deepseek-v4, "
                       "kimi-k3.1-pro, biology-non-llm")
    override = Path(storage_root) if storage_root is not None else None
    stages: list[ArchaeologyStage] = []
    profile: dict[str, Any] | None = None
    notes: tuple[str, ...]
    if key == "olmo-3.1-32b":
        e = get_catalog_entry("OLMo-3.1-32B")
        base = (override or e.storage_root.parent) / "OLMo-3.1-32B"
        for i, name in enumerate(OLMO_3_1_32B_STAGES):
            stages.append(_stage(i, name, e, base / name, OLMO_3_1_32B_STAGES[i - 1] if i else None,
                                 _OLMO_OBJECTIVES[name]))
        family, root = "OLMo", base
        notes = ("5-stage archaeology: Base -> SFT -> DPO -> Instruct -> Think",
                 "keep every stage in original precision; diff each stage against its parent")
    elif key == "deepseek-v4":
        base = (override or DEFAULT_HF_RESEARCH_ROOT) / "DeepSeek-V4-lineage"
        for i, name in enumerate(DEEPSEEK_V4_STAGES):
            e = get_catalog_entry(name)
            stages.append(_stage(i, name, e, base / name, DEEPSEEK_V4_STAGES[i - 1] if i else None,
                                 "diff anchor" if i == 0 else f"weight/expert diff vs {DEEPSEEK_V4_STAGES[i - 1]}"))
        family, root = "DeepSeek", base
        notes = ("3-stage diff lineage: DeepSeek-V4 -> DeepSeek-V4.1 -> DeepSeek-V4.1-1017",)
    elif key == "kimi-k3.1-pro":
        e = get_catalog_entry("Kimi-K3.1-Pro")
        base = (override or e.storage_root.parent) / "Kimi-K3.1-Pro"
        stages.append(_stage(0, "Kimi-K3.1-Pro", e, base, None, "structural profile + expert archaeology"))
        profile = KIMI_K3_1_PRO_PROFILE.to_dict()
        family, root = "Kimi", base
        notes = ("single-stage structural profile: 2.8T total, 896 experts, 93 layers, Latent MoE + KDA",)
    else:
        base = override or DEFAULT_BIOLOGY_ARCHIVE_ROOT
        for i, name in enumerate(BIOLOGY_NON_LLM_MODELS):
            e = get_catalog_entry(name)
            stages.append(_stage(i, name, e, base / name, None, f"archive original {e.modality} weights"))
        family, root = "Biology (non-LLM)", base
        notes = ("non-LLM scientific foundation models; independent archives, no parent chain",)
    total = round(sum(s.estimated_gib for s in stages), 3)
    return MultiStageArchaeologyPlan(key, family, str(root), tuple(stages), total, profile, notes, now_et_str())


# --------------------------------------------------------------------------------------
# Fingerprints, watchdog scanner, marginal donor ranking
# --------------------------------------------------------------------------------------
WEIGHT_SUFFIXES = (".safetensors",)
INCOMPLETE_SUFFIXES = (".incomplete", ".part", ".tmp")
CACHE_DIR_NAMES = {".cache", "downloads", "download"}
_CANDIDATE_MARKERS = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".incomplete", ".part", ".tmp")
_MAX_SAFETENSORS_HEADER = 64 << 20


@dataclass(frozen=True)
class ModelIntelligenceFingerprint:
    model_name: str
    path: str
    safetensors_count: int
    total_bytes: int
    structural_sha256: str
    precision_tier: str
    capability_vector: tuple[float, ...]
    scanned_at_et: str

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["capability_vector"] = list(self.capability_vector)
        d["capability_axes"] = list(CAPABILITY_AXES)
        return d


def _safetensors_structure(path: Path) -> list[Any]:
    """Tensor names/dtypes/shapes from a safetensors header; falls back to file size."""
    try:
        with path.open("rb") as fh:
            raw = fh.read(8)
            if len(raw) == 8:
                (n,) = struct.unpack("<Q", raw)
                if 0 < n <= _MAX_SAFETENSORS_HEADER:
                    header = json.loads(fh.read(n).decode("utf-8"))
                    if isinstance(header, dict):
                        return [[k, v.get("dtype"), v.get("shape")] for k, v in sorted(header.items())
                                if k != "__metadata__" and isinstance(v, dict)]
    except (OSError, ValueError, struct.error):
        pass
    try:
        return [["__size__", path.stat().st_size]]
    except OSError:
        return [["__size__", 0]]


def _structural_sha256(files: Sequence[Path], root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        rel = f.relative_to(root).as_posix()
        if f.name.lower().endswith(WEIGHT_SUFFIXES):
            body: Any = _safetensors_structure(f)
        elif f.name == "config.json":
            try:
                body = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                body = "unreadable"
        else:
            continue
        h.update(json.dumps([rel, body], sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


_KEYWORD_AXES = (("coder", "code"), ("code", "code"), ("math", "math"), ("think", "reasoning"),
                 ("reason", "reasoning"), ("-r1", "reasoning"), ("vl", "vision"), ("vision", "vision"),
                 ("whisper", "audio"), ("audio", "audio"), ("omni", "audio"), ("instruct", "chat"),
                 ("chat", "chat"), ("esm", "protein"), ("alphafold", "protein"), ("nucleotide", "genomics"),
                 ("scgpt", "single_cell"), ("uniprot", "knowledge_base"))


def _capability_vector_for(path: Path, name: str) -> tuple[float, ...]:
    weights = {a: 0.0 for a in CAPABILITY_AXES}
    sidecar = path / "cere_capabilities.json"
    data: Any = None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("vector"), dict):
        for axis, val in data["vector"].items():
            if axis in weights:
                weights[axis] = max(0.0, float(val))
    elif isinstance(data, dict) and isinstance(data.get("tags"), list):
        for tag in data["tags"]:
            if tag in weights:
                weights[tag] = 1.0
    elif isinstance(data, list):
        for tag in data:
            if tag in weights:
                weights[tag] = 1.0
    else:
        entry = _CATALOG_BY_KEY.get(name.lower())
        if entry is not None:
            for tag in entry.capability_tags:
                if tag in weights:
                    weights[tag] = 1.0
        else:
            low = name.lower()
            for kw, axis in _KEYWORD_AXES:
                if kw in low:
                    weights[axis] = 1.0
    return tuple(weights[a] for a in CAPABILITY_AXES)


@dataclass(frozen=True)
class CheckpointStatus:
    name: str
    path: str
    status: str  # COMPLETED | INCOMPLETE | NO_WEIGHTS
    safetensors_count: int
    incomplete_count: int
    total_bytes: int
    incomplete_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["incomplete_files"] = list(self.incomplete_files)
        return d


@dataclass(frozen=True)
class WatchdogScanResult:
    root: str
    scanned_at_et: str
    checkpoints: tuple[CheckpointStatus, ...]
    completed: tuple[ModelIntelligenceFingerprint, ...]
    incomplete: tuple[CheckpointStatus, ...]
    empty_dirs: tuple[str, ...]

    @property
    def completed_names(self) -> list[str]:
        return [f.model_name for f in self.completed]

    def to_dict(self) -> dict[str, Any]:
        return {"root": self.root, "scanned_at_et": self.scanned_at_et,
                "counts": {"candidates": len(self.checkpoints), "completed": len(self.completed),
                           "incomplete": len(self.incomplete), "empty_dirs": len(self.empty_dirs)},
                "checkpoints": [c.to_dict() for c in self.checkpoints],
                "completed": [f.to_dict() for f in self.completed],
                "incomplete": [c.to_dict() for c in self.incomplete], "empty_dirs": list(self.empty_dirs)}


def _owner_dir(root: Path, dirpath: Path) -> tuple[Path, bool]:
    """Directory that owns files in ``dirpath``; cache/download files belong to the parent checkpoint."""
    rel_parts = dirpath.relative_to(root).parts
    for i, part in enumerate(rel_parts):
        if part in CACHE_DIR_NAMES:
            return root.joinpath(*rel_parts[:i]), True
    return dirpath, False


def scan_completed_checkpoints(root_dir: Path | str) -> WatchdogScanResult:
    """Read-only scan.  COMPLETED iff ``safetensors_count > 0 and incomplete_count == 0``."""
    root = Path(root_dir)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    owned: dict[Path, dict[str, Any]] = {}
    empty: list[str] = []
    for dirpath_s, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        dirpath = Path(dirpath_s)
        if not dirnames and not filenames:
            empty.append(str(dirpath))
            continue
        owner, in_cache = _owner_dir(root, dirpath)
        rec = owned.setdefault(owner, {"st": [], "inc": [], "bytes": 0, "marker": False, "files": []})
        for fn in sorted(filenames):
            low = fn.lower()
            full = dirpath / fn
            if low.endswith(INCOMPLETE_SUFFIXES):
                rec["inc"].append(full.relative_to(owner).as_posix())
                rec["marker"] = True
                continue
            if in_cache:
                continue
            try:
                size = full.stat().st_size
            except OSError:
                size = 0
            rec["bytes"] += size
            rec["files"].append(full)
            if low.endswith(WEIGHT_SUFFIXES):
                rec["st"].append(full)
            if low == "config.json" or low.endswith(_CANDIDATE_MARKERS):
                rec["marker"] = True
    scanned = now_et_str()
    statuses: list[CheckpointStatus] = []
    completed: list[ModelIntelligenceFingerprint] = []
    for owner in sorted(owned):
        rec = owned[owner]
        if not rec["marker"]:
            continue
        st_n, inc_n = len(rec["st"]), len(rec["inc"])
        status = "COMPLETED" if (st_n > 0 and inc_n == 0) else ("INCOMPLETE" if inc_n else "NO_WEIGHTS")
        name = owner.name or str(owner)
        statuses.append(CheckpointStatus(name, str(owner), status, st_n, inc_n, rec["bytes"], tuple(rec["inc"])))
        if status == "COMPLETED":
            completed.append(ModelIntelligenceFingerprint(
                model_name=name, path=str(owner), safetensors_count=st_n, total_bytes=rec["bytes"],
                structural_sha256=_structural_sha256(rec["files"], owner),
                precision_tier=detect_precision_tier(owner).value,
                capability_vector=_capability_vector_for(owner, name), scanned_at_et=scanned))
    return WatchdogScanResult(str(root), scanned, tuple(statuses), tuple(completed),
                              tuple(s for s in statuses if s.status == "INCOMPLETE"), tuple(sorted(empty)))


@dataclass(frozen=True)
class DonorContributionRank:
    rank: int
    model_name: str
    path: str
    marginal_gain: float
    cumulative_coverage: float
    coverage_fraction: float
    standalone_coverage: float
    newly_covered_axes: tuple[str, ...]
    redundant: bool

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["newly_covered_axes"] = list(self.newly_covered_axes)
        return d


def rank_marginal_donor_contributions(fingerprints: Sequence[ModelIntelligenceFingerprint]
                                      ) -> list[DonorContributionRank]:
    """Greedy facility-location coverage: ``f(S) = sum_axis max_{d in S} v_d[axis]`` (monotone submodular).

    Vectors are clipped to ``[0, 1]`` after dividing by the global maximum when it exceeds 1.  Every donor
    is ranked; a donor whose capabilities are already covered has marginal gain 0.
    """
    if not fingerprints:
        return []
    n_axes = len(CAPABILITY_AXES)
    vecs = [[max(0.0, float(x)) for x in fp.capability_vector[:n_axes]] + [0.0] * (n_axes - len(fp.capability_vector))
            for fp in fingerprints]
    peak = max((max(v) for v in vecs), default=0.0)
    if peak > 1.0:
        vecs = [[x / peak for x in v] for v in vecs]
    current = [0.0] * n_axes
    remaining = list(range(len(fingerprints)))
    out: list[DonorContributionRank] = []
    eps = 1e-12
    while remaining:
        def gain(i: int) -> float:
            return sum(max(0.0, vecs[i][a] - current[a]) for a in range(n_axes))
        best = min(remaining, key=lambda i: (-round(gain(i), 12), fingerprints[i].model_name, fingerprints[i].path))
        g = gain(best)
        newly = tuple(CAPABILITY_AXES[a] for a in range(n_axes) if vecs[best][a] - current[a] > eps)
        current = [max(current[a], vecs[best][a]) for a in range(n_axes)]
        cum = sum(current)
        fp = fingerprints[best]
        out.append(DonorContributionRank(len(out) + 1, fp.model_name, fp.path, g if g > eps else 0.0, cum,
                                         cum / n_axes, sum(vecs[best]), newly, g <= eps))
        remaining.remove(best)
    return out


# --------------------------------------------------------------------------------------
# Reports and CLI (`cere archive ...`)
# --------------------------------------------------------------------------------------
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth")


def write_json_report(path: Path | str, payload: Mapping[str, Any]) -> Path:
    """Write a JSON report to a safety-validated, not-yet-existing, non-weight path."""
    target = validate_writable_path(path)
    if target.suffix.lower() in _WEIGHT_FILE_SUFFIXES:
        raise SafetyViolationError(f"refusing to write a report over a weight-file suffix: {target}")
    if target.exists():
        raise OriginalCheckpointOverwriteError(f"refusing to overwrite existing file {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _emit(payload: dict[str, Any], output: str | None) -> None:
    payload = {"generated_at_et": now_et_str(), **payload}
    if output:
        write_json_report(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


def _policy_view(tier: PrecisionTier) -> dict[str, Any]:
    return {"tier": tier.value, "rank": tier.rank, "is_original": tier.is_original,
            "overwrite_allowed": not tier.is_original,
            "rule": "never overwrite original_* checkpoints; prefer highest original precision"}


def _cmd_discover(a: argparse.Namespace) -> int:
    rows = filter_catalog(a.domain, a.modality, a.precision, a.family)
    _emit({"command": "discover", "count": len(rows), "catalog_size": len(OBSERVATORY_CATALOG),
           "models": [e.to_dict() for e in rows]}, a.output)
    return 0


def _cmd_inspect(a: argparse.Namespace) -> int:
    target = a.target
    if Path(target).is_dir():
        d = Path(target)
        tier = detect_precision_tier(d)
        files = _iter_files(d)
        total_bytes = 0
        for _, f in files:
            try:
                total_bytes += f.stat().st_size
            except OSError:
                continue
        _emit({"command": "inspect", "kind": "local_checkpoint", "path": str(d), "precision_tier": tier.value,
               "policy": _policy_view(tier), "file_count": len(files),
               "safetensors_count": sum(1 for r, _ in files if r.lower().endswith(".safetensors")),
               "total_bytes": total_bytes}, a.output)
        return 0
    entry = get_catalog_entry(target)
    profile: dict[str, Any] | None = None
    if entry.model_id == KIMI_K3_1_PRO_PROFILE.model_id:
        profile = KIMI_K3_1_PRO_PROFILE.to_dict()
    elif entry.model_id == "OLMo-3.1-32B":
        profile = {"lineage": list(OLMO_3_1_32B_STAGES)}
    elif entry.family == "DeepSeek" and entry.model_id in DEEPSEEK_V4_STAGES:
        profile = {"lineage": list(DEEPSEEK_V4_STAGES)}
    _emit({"command": "inspect", "kind": "catalog_entry", "entry": entry.to_dict(),
           "policy": _policy_view(entry.precision_tier), "structural_profile": profile}, a.output)
    return 0


def _cmd_plan(a: argparse.Namespace) -> int:
    plan = build_archaeology_plan(a.lineage, a.root)
    mem = check_mem_available_guard(a.min_mem_gib, mem_available_gib=a.mem_available_gib)
    nas = check_nas_capacity_guard(plan.storage_root, plan.total_estimated_gib, a.min_free_reserve_gib,
                                   a.free_gib)
    ok = mem.passed and nas.passed
    _emit({"command": "plan", "plan": plan.to_dict(), "mem_guard": mem.to_dict(), "nas_guard": nas.to_dict(),
           "ok": ok}, a.output)
    return 0 if ok else 1


def _cmd_inventory(a: argparse.Namespace) -> int:
    root = Path(a.root)
    scan = scan_completed_checkpoints(root)
    breakdown: dict[str, int] = {t.value: 0 for t in PrecisionTier}
    for fp in scan.completed:
        breakdown[fp.precision_tier] += 1
    manifest = None if a.skip_hash else build_sha256_manifest(root).to_dict()
    try:
        usage = shutil.disk_usage(_nearest_existing(root))
        free = usage.free / GIB if a.free_gib is None else a.free_gib
        total = usage.total / GIB
    except OSError:
        free, total = a.free_gib, None
    _emit({"command": "inventory", "root": str(root), "precision_breakdown": breakdown,
           "completed_checkpoints": len(scan.completed), "incomplete_checkpoints": len(scan.incomplete),
           "manifest": manifest, "nas_summary": {"on_nas": root == NAS_MOUNT or NAS_MOUNT in root.parents,
                                                 "free_gib": free, "total_gib": total,
                                                 "library_root": str(DEFAULT_INTELLIGENCE_LIBRARY_ROOT),
                                                 "hf_research_root": str(DEFAULT_HF_RESEARCH_ROOT)}}, a.output)
    return 0


def _cmd_fingerprint(a: argparse.Namespace) -> int:
    scan = scan_completed_checkpoints(a.root)
    ranks = rank_marginal_donor_contributions(scan.completed)
    _emit({"command": "fingerprint", "root": str(a.root), "fingerprints": [f.to_dict() for f in scan.completed],
           "donor_ranking": [r.to_dict() for r in ranks]}, a.output)
    return 0


def _cmd_watchdog(a: argparse.Namespace) -> int:
    scan = scan_completed_checkpoints(a.root)
    mem = check_mem_available_guard(a.min_mem_gib, mem_available_gib=a.mem_available_gib)
    _emit({"command": "watchdog", "scan": scan.to_dict(), "mem_guard": mem.to_dict(), "ok": mem.passed}, a.output)
    return 0 if mem.passed else 1


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cere archive", description="CERE original-precision archive engine")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Any, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--output", default=None, help="write the JSON report to this new file")
        sp.set_defaults(func=fn)
        return sp

    s = add("discover", _cmd_discover, "list the 30-model observatory catalog")
    s.add_argument("--domain")
    s.add_argument("--modality")
    s.add_argument("--precision")
    s.add_argument("--family")
    s = add("inspect", _cmd_inspect, "inspect a catalog model id or a local checkpoint directory")
    s.add_argument("target")
    s = add("plan", _cmd_plan, "multi-stage archaeology + capacity plan")
    s.add_argument("lineage")
    s.add_argument("--root", default=None)
    s.add_argument("--mem-available-gib", type=float, default=None)
    s.add_argument("--min-mem-gib", type=float, default=MIN_MEM_AVAILABLE_GIB)
    s.add_argument("--free-gib", type=float, default=None)
    s.add_argument("--min-free-reserve-gib", type=float, default=MIN_NAS_FREE_RESERVE_GIB)
    s = add("inventory", _cmd_inventory, "audit a directory tree")
    s.add_argument("root")
    s.add_argument("--skip-hash", action="store_true")
    s.add_argument("--free-gib", type=float, default=None)
    s = add("fingerprint", _cmd_fingerprint, "fingerprints + marginal donor ranking")
    s.add_argument("root")
    s = add("watchdog", _cmd_watchdog, "scan for completed checkpoints")
    s.add_argument("root")
    s.add_argument("--mem-available-gib", type=float, default=None)
    s.add_argument("--min-mem-gib", type=float, default=MIN_MEM_AVAILABLE_GIB)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (SafetyViolationError, OriginalCheckpointOverwriteError, KeyError, ValueError,
            NotADirectoryError) as exc:
        print(json.dumps({"generated_at_et": now_et_str(), "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
