"""CERE 3-Tier Hybrid Causal Mining & Library A/B/C/D Intelligence Extraction Suite.

Provides shared capability asset schemas (matching the ``CERE-MATH-0001``
YAML/JSON format) and four modular components:

1. ``tier1_local_causal_miner`` — Stages 4, 5, 7, 11 for local 40B–120B models
   (behavioral concept-gap profiling, causal mean-ablation / activation patching,
   and fail-closed truncated Procrustes ridge alignment).
2. ``tier2_layer_stream_probe`` — Stages 5 & 7 zero-OOM 1-layer-at-a-time
   SafeTensors shard streaming probe for 300B–1T+ NAS checkpoints.
3. ``tier3_verified_extractor`` — Libraries A, C, D independent verification
   and asset/RLVR-DPO extraction for donors of any scale (up to 1T–2.8T+).
4. ``cere_math_mcp_server`` — Library A live MCP (JSON-RPC 2.0 over stdio) and
   OpenAI function-calling bridge exposing CERE's verified math solvers and
   capability registry.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - fallback when PyYAML is absent
    yaml = None

__version__ = "0.1.0"

SCHEMA_CAPABILITY_ASSET = "cere.capability_asset/v1"
SCHEMA_CONCEPT_GAP_REPORT = "cere.intelligence.concept_gap_report/v1"
SCHEMA_CAUSAL_LOCALIZATION = "cere.intelligence.causal_localization/v1"
SCHEMA_PROCRUSTES_ALIGNMENT = "cere.intelligence.procrustes_alignment/v1"
SCHEMA_LAYER_STREAM_PLAN = "cere.intelligence.layer_stream_plan/v1"
SCHEMA_LAYER_STREAM_PROBE = "cere.intelligence.layer_stream_probe/v1"
SCHEMA_RLVR_DPO_PAIR = "cere.intelligence.rlvr_dpo_pair/v1"
SCHEMA_EXTRACTION_REPORT = "cere.intelligence.tier3_extraction_report/v1"

DEFAULT_CERE_MATH_BIN = Path(
    os.environ.get(
        "CERE_MATH_BIN",
        "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math",
    )
)
DEFAULT_REGISTRY_DIR = Path(
    os.environ.get(
        "CERE_REGISTRY_DIR",
        "/mnt/nas/Models/hf-research/registry",
    )
)

LIBRARY_A = "A_mathematical"
LIBRARY_B = "B_mechanistic"
LIBRARY_C = "C_cognitive"
LIBRARY_D = "D_knowledge"

LIBRARY_PREFIX_MAP: dict[str, str] = {
    LIBRARY_A: "CERE-MATH",
    LIBRARY_B: "CERE-MECH",
    LIBRARY_C: "CERE-COG",
    LIBRARY_D: "CERE-KNOW",
}

PREFIX_LIBRARY_MAP: dict[str, str] = {v: k for k, v in LIBRARY_PREFIX_MAP.items()}

VALID_VERIFICATION_STATUSES = frozenset(
    {
        "z3_proved",
        "cvc5_proved",
        "cbmc_bounded_safe",
        "compiler_and_tests_passed",
        "causal_verified",
        "empirical_verified",
        "rejected_unverified",
    }
)

ASSET_ID_RE = re.compile(r"^CERE-(MATH|MECH|COG|KNOW)-(\d{4,})$")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_content_sha256(obj: Any) -> str:
    """Compute a deterministic ``sha256:<hex>`` digest for a JSON-serializable object."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_asset_id(asset_id: str) -> bool:
    """Validate canonical CERE capability asset IDs like ``CERE-MATH-0001``."""
    return bool(ASSET_ID_RE.match(asset_id))


def next_asset_id(
    library_or_prefix: str,
    registry_dir: Path | None = None,
    existing_ids: Iterable[str] = (),
) -> str:
    """Allocate the next sequential asset ID (e.g., ``CERE-MATH-0001``)."""
    prefix = LIBRARY_PREFIX_MAP.get(library_or_prefix, library_or_prefix)
    if prefix not in PREFIX_LIBRARY_MAP:
        raise ValueError(f"Unsupported CERE library or prefix: {library_or_prefix!r}")

    max_num = 0
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")

    for item in existing_ids:
        match = pattern.match(item)
        if match:
            max_num = max(max_num, int(match.group(1)))

    if registry_dir is not None and registry_dir.exists():
        for entry in registry_dir.iterdir():
            stem = entry.stem
            match = pattern.match(stem)
            if match:
                max_num = max(max_num, int(match.group(1)))

    return f"{prefix}-{max_num + 1:04d}"


@dataclass
class CapabilityAsset:
    """Canonical capability asset schema matching ``CERE-MATH-0001`` YAML/JSON format."""

    asset_id: str
    library: str
    name: str
    domain: str
    description: str
    donor_model: str
    verification_status: str
    target_compatibility: list[str] = field(default_factory=list)
    verification_evidence: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    version: str = "1.0.0"
    schema: str = SCHEMA_CAPABILITY_ASSET

    def __post_init__(self) -> None:
        if not validate_asset_id(self.asset_id):
            raise ValueError(f"Invalid CERE asset_id: {self.asset_id!r}")
        if self.verification_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError(
                f"Invalid verification_status {self.verification_status!r}; "
                f"expected one of {sorted(VALID_VERIFICATION_STATUSES)}"
            )
        if "created_at" not in self.provenance:
            self.provenance["created_at"] = utc_now_iso()
        if "suite_version" not in self.provenance:
            self.provenance["suite_version"] = __version__
        if "content_sha256" not in self.provenance:
            self.provenance["content_sha256"] = compute_content_sha256(
                {
                    "asset_id": self.asset_id,
                    "library": self.library,
                    "name": self.name,
                    "domain": self.domain,
                    "payload": self.payload,
                }
            )

    @property
    def is_verified(self) -> bool:
        """Return True iff the asset passed independent verification."""
        return self.verification_status != "rejected_unverified"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to an ordered dictionary matching the registry schema."""
        data = asdict(self)
        return {
            "schema": data["schema"],
            "asset_id": data["asset_id"],
            "version": data["version"],
            "library": data["library"],
            "name": data["name"],
            "domain": data["domain"],
            "description": data["description"],
            "donor_model": data["donor_model"],
            "target_compatibility": data["target_compatibility"],
            "verification_status": data["verification_status"],
            "verification_evidence": data["verification_evidence"],
            "payload": data["payload"],
            "provenance": data["provenance"],
            "tags": data["tags"],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CapabilityAsset":
        """Reconstruct a ``CapabilityAsset`` from a parsed JSON/YAML mapping."""
        return cls(
            schema=str(raw.get("schema", SCHEMA_CAPABILITY_ASSET)),
            asset_id=str(raw["asset_id"]),
            version=str(raw.get("version", "1.0.0")),
            library=str(raw["library"]),
            name=str(raw["name"]),
            domain=str(raw["domain"]),
            description=str(raw.get("description", "")),
            donor_model=str(raw.get("donor_model", "unknown")),
            target_compatibility=list(raw.get("target_compatibility", [])),
            verification_status=str(raw["verification_status"]),
            verification_evidence=dict(raw.get("verification_evidence", {})),
            payload=dict(raw.get("payload", {})),
            provenance=dict(raw.get("provenance", {})),
            tags=list(raw.get("tags", [])),
        )


def serialize_asset_json(asset: CapabilityAsset) -> str:
    """Serialize a ``CapabilityAsset`` to canonical pretty-printed JSON."""
    return json.dumps(asset.to_dict(), indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def _fallback_yaml_dump(obj: Any, indent: int = 0) -> str:
    """Minimal deterministic YAML serializer when PyYAML is unavailable."""
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines: list[str] = []
        for key, value in obj.items():
            if isinstance(value, (dict, list)) and value:
                lines.append(f"{pad}{key}:")
                lines.append(_fallback_yaml_dump(value, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_fallback_yaml_dump(value, 0)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        lines = []
        for item in obj:
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}-")
                lines.append(_fallback_yaml_dump(item, indent + 2))
            else:
                lines.append(f"{pad}- {_fallback_yaml_dump(item, 0)}")
        return "\n".join(lines)
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if obj is None:
        return "null"
    if isinstance(obj, (int, float)):
        return str(obj)
    return json.dumps(str(obj), ensure_ascii=False)


def serialize_asset_yaml(asset: CapabilityAsset) -> str:
    """Serialize a ``CapabilityAsset`` to YAML."""
    data = asset.to_dict()
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return _fallback_yaml_dump(data) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_asset_pair(asset: CapabilityAsset, out_dir: Path) -> tuple[Path, Path]:
    """Atomically write both ``<asset_id>.json`` and ``<asset_id>.yaml``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{asset.asset_id}.json"
    yaml_path = out_dir / f"{asset.asset_id}.yaml"
    _atomic_write_text(json_path, serialize_asset_json(asset))
    _atomic_write_text(yaml_path, serialize_asset_yaml(asset))
    return json_path, yaml_path


def load_asset_file(path: Path) -> CapabilityAsset:
    """Load a ``CapabilityAsset`` from a ``.json``, ``.yaml``, or ``.yml`` file."""
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to load YAML asset files")
        raw = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported asset file extension: {path.suffix!r}")
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in asset file {path}")
    return CapabilityAsset.from_dict(raw)


__all__ = [
    "ASSET_ID_RE",
    "CapabilityAsset",
    "DEFAULT_CERE_MATH_BIN",
    "DEFAULT_REGISTRY_DIR",
    "LIBRARY_A",
    "LIBRARY_B",
    "LIBRARY_C",
    "LIBRARY_D",
    "LIBRARY_PREFIX_MAP",
    "PREFIX_LIBRARY_MAP",
    "SCHEMA_CAPABILITY_ASSET",
    "SCHEMA_CAUSAL_LOCALIZATION",
    "SCHEMA_CONCEPT_GAP_REPORT",
    "SCHEMA_EXTRACTION_REPORT",
    "SCHEMA_LAYER_STREAM_PLAN",
    "SCHEMA_LAYER_STREAM_PROBE",
    "SCHEMA_PROCRUSTES_ALIGNMENT",
    "SCHEMA_RLVR_DPO_PAIR",
    "VALID_VERIFICATION_STATUSES",
    "__version__",
    "compute_content_sha256",
    "load_asset_file",
    "next_asset_id",
    "serialize_asset_json",
    "serialize_asset_yaml",
    "utc_now_iso",
    "validate_asset_id",
    "write_asset_pair",
]
