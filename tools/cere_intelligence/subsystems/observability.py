"""#35 cere/observability -- Intelligence Observability.

Loopgate/AGY-compatible telemetry spans (JSONL), secret redaction, deterministic
SHA-256 artifact manifests, replay records, and best-effort NAS receipt mirroring.

Every timestamp is Eastern Time; UTC / ``Z`` timestamps are rejected.
Standalone; the spine is composed lazily.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

try:  # lazy spine composition
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:
    _spine = None

SUBSYSTEM_ID = "cere/observability"
SUBSYSTEM_NUMBER = 35
DEFAULT_NAS_RECEIPT_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/receipts")
ET_ZONE = ZoneInfo("America/New_York")

SPAN_SCHEMA = "cere.observability.span/v1"
MANIFEST_SCHEMA = "cere.observability.manifest/v1"
REPLAY_SCHEMA = "cere.observability.replay/v1"
REDACTED = "[REDACTED]"

# --------------------------------------------------------------------------- ET timestamps

_ET_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?: ?(?:EST|EDT)|-0[45]:00)$"
)


def now_et_str() -> str:
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_et_timestamp(ts: str) -> bool:
    """True only for well-formed Eastern timestamps (EST/EDT or -05:00/-04:00 offsets)."""
    if not isinstance(ts, str):
        return False
    text = ts.strip()
    if not _ET_TS_RE.match(text):
        return False
    try:
        base = text.replace("T", " ")[:19]
        datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- redaction

_SECRET_KEYS = frozenset(
    {
        "api_key", "apikey", "gemini_api_key", "openai_api_key", "anthropic_api_key", "secret", "token",
        "access_token", "auth_token", "password", "passwd", "authorization", "private_key",
        "client_secret", "cookie", "bearer", "credential",
    }
)
_SECRET_KEY_FRAGMENTS = ("api_key", "apikey", "secret", "password", "passwd", "private_key", "credential")
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
]
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9\-_.=+/]+")
_KV_RE = re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)\S+")
_URL_QUERY_RE = re.compile(r"(?i)([?&](?:key|api_key|token|secret)=)[^&\s]+")


def _is_secret_key(key: Any) -> bool:
    k = str(key).strip().lower().replace("-", "_")
    if k in _SECRET_KEYS:
        return True
    if k.endswith("_token") or k.endswith("_cookie"):
        return True
    return any(frag in k for frag in _SECRET_KEY_FRAGMENTS)


def _redact_string(text: str) -> str:
    out = _URL_QUERY_RE.sub(lambda m: m.group(1) + REDACTED, text)
    out = _BEARER_RE.sub(REDACTED, out)
    out = _KV_RE.sub(lambda m: m.group(1) + REDACTED, out)
    for pat in _SECRET_PATTERNS:
        out = pat.sub(REDACTED, out)
    return out


def redact_secrets(value: Any) -> Any:
    """Recursively redact secrets in dicts / lists / tuples / strings."""
    if isinstance(value, Mapping):
        return {k: (REDACTED if _is_secret_key(k) else redact_secrets(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v) for v in value)
    if isinstance(value, str):
        return _redact_string(value)
    return value


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- dataclasses


@dataclass
class TelemetrySpan:
    trace_id: str
    span_id: str
    subsystem: str
    operation: str
    backend: str
    model: str
    status: str
    cost_usd: float
    prompt_tokens: int
    output_tokens: int
    latency_ms: float
    emitted_at_et: str
    attributes: dict[str, Any] = field(default_factory=dict)
    schema: str = SPAN_SCHEMA


@dataclass(frozen=True)
class ArtifactManifestEntry:
    relative_path: str
    sha256: str
    size_bytes: int


def _manifest_digest(entries: Iterable[ArtifactManifestEntry]) -> str:
    rows = sorted((e.relative_path, e.sha256, e.size_bytes) for e in entries)
    return _sha256_text(_canonical_json(rows))


@dataclass
class ArtifactManifest:
    entries: list[ArtifactManifestEntry]
    manifest_sha256: str
    created_at_et: str
    schema: str = MANIFEST_SCHEMA

    @classmethod
    def from_entries(cls, entries: Iterable[ArtifactManifestEntry]) -> "ArtifactManifest":
        ordered = sorted(entries, key=lambda e: (e.relative_path, e.sha256, e.size_bytes))
        return cls(entries=ordered, manifest_sha256=_manifest_digest(ordered), created_at_et=now_et_str())

    def verify(self) -> bool:
        return self.manifest_sha256 == _manifest_digest(self.entries)


@dataclass
class ReplayRecord:
    run_id: str
    experiment_name: str
    seed: int
    git_sha: str
    config_sha256: str
    input_manifest_sha256: str
    output_manifest_sha256: str
    parameters: dict[str, Any]
    recorded_at_et: str
    replay_sha256: str
    schema: str = REPLAY_SCHEMA

    def _compute(self) -> str:
        return _sha256_text(
            _canonical_json(
                [
                    self.schema, self.run_id, self.experiment_name, self.seed, self.git_sha,
                    self.config_sha256, self.input_manifest_sha256, self.output_manifest_sha256,
                    self.parameters, self.recorded_at_et,
                ]
            )
        )

    def verify_integrity(self) -> bool:
        if self.config_sha256 != _sha256_text(_canonical_json(self.parameters)):
            return False
        return self.replay_sha256 == self._compute()


@dataclass(frozen=True)
class NasMirrorResult:
    mirrored: bool
    fallback_used: bool
    target_path: str | None
    receipt_sha256: str
    reason: str
    mirrored_at_et: str


# --------------------------------------------------------------------------- ledger


class ExperimentObservabilityLedger:
    def __init__(self, ledger_path: Path | str, replay_path: Path | str | None = None) -> None:
        self.ledger_path = Path(ledger_path)
        self.replay_path = Path(replay_path) if replay_path is not None else None

    # -- spans

    def emit_span(
        self,
        subsystem: str,
        operation: str,
        backend: str = "",
        model: str = "",
        status: str = "ok",
        cost_usd: float = 0.0,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        emitted_at_et: str | None = None,
    ) -> TelemetrySpan:
        ts = emitted_at_et if emitted_at_et is not None else now_et_str()
        if not validate_et_timestamp(ts):
            raise ValueError(f"emitted_at_et must be an Eastern Time timestamp, got {ts!r}")
        span = TelemetrySpan(
            trace_id=redact_secrets(trace_id or uuid.uuid4().hex),
            span_id=redact_secrets(span_id or uuid.uuid4().hex[:16]),
            subsystem=redact_secrets(subsystem),
            operation=redact_secrets(operation),
            backend=redact_secrets(backend),
            model=redact_secrets(model),
            status=redact_secrets(status),
            cost_usd=float(cost_usd),
            prompt_tokens=int(prompt_tokens),
            output_tokens=int(output_tokens),
            latency_ms=float(latency_ms),
            emitted_at_et=ts,
            attributes=redact_secrets(dict(attributes or {})),
        )
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(span), sort_keys=True, default=str) + "\n")
        return span

    def read_spans(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        out: list[dict[str, Any]] = []
        with open(self.ledger_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    # -- manifests

    @staticmethod
    def build_manifest_from_bytes(files: Mapping[str, bytes]) -> ArtifactManifest:
        entries = []
        for rel, data in files.items():
            raw = data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
            entries.append(
                ArtifactManifestEntry(Path(rel).as_posix(), hashlib.sha256(raw).hexdigest(), len(raw))
            )
        return ArtifactManifest.from_entries(entries)

    @staticmethod
    def build_artifact_manifest(paths: Iterable[Path | str], base_dir: Path | str | None = None) -> ArtifactManifest:
        plist = [Path(p) for p in paths]
        base = Path(base_dir) if base_dir is not None else None
        rows: list[tuple[str, Path]] = []
        for p in plist:
            if base is not None:
                full = p if p.is_absolute() else base / p
                try:
                    rel = full.resolve().relative_to(base.resolve()).as_posix()
                except ValueError:
                    rel = full.name
            else:
                full, rel = p, p.as_posix()
            rows.append((rel, full))
        entries = []
        for rel, full in sorted(rows, key=lambda r: r[0]):
            h = hashlib.sha256()
            size = 0
            with open(full, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                    size += len(chunk)
            entries.append(ArtifactManifestEntry(rel, h.hexdigest(), size))
        return ArtifactManifest.from_entries(entries)

    # -- replay

    def record_replay(
        self,
        experiment_name: str,
        seed: int,
        git_sha: str,
        parameters: Mapping[str, Any] | None = None,
        input_manifest: ArtifactManifest | str = "",
        output_manifest: ArtifactManifest | str = "",
        run_id: str | None = None,
        recorded_at_et: str | None = None,
        write: bool = True,
    ) -> ReplayRecord:
        ts = recorded_at_et if recorded_at_et is not None else now_et_str()
        if not validate_et_timestamp(ts):
            raise ValueError(f"recorded_at_et must be an Eastern Time timestamp, got {ts!r}")
        params = redact_secrets(dict(parameters or {}))
        in_sha = input_manifest.manifest_sha256 if isinstance(input_manifest, ArtifactManifest) else str(input_manifest)
        out_sha = output_manifest.manifest_sha256 if isinstance(output_manifest, ArtifactManifest) else str(output_manifest)
        record = ReplayRecord(
            run_id=redact_secrets(run_id or uuid.uuid4().hex[:16]),
            experiment_name=redact_secrets(experiment_name),
            seed=int(seed),
            git_sha=redact_secrets(git_sha),
            config_sha256=_sha256_text(_canonical_json(params)),
            input_manifest_sha256=in_sha,
            output_manifest_sha256=out_sha,
            parameters=params,
            recorded_at_et=ts,
            replay_sha256="",
        )
        record.replay_sha256 = record._compute()
        if write and self.replay_path is not None:
            self.replay_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.replay_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record), sort_keys=True, default=str) + "\n")
        return record

    @staticmethod
    def verify_replay(record: ReplayRecord) -> bool:
        return record.verify_integrity()


# --------------------------------------------------------------------------- NAS mirror


def _unsafe_filename(name: Any) -> bool:
    return (
        not isinstance(name, str)
        or not name.strip()
        or "/" in name
        or "\\" in name
        or ".." in name
        or "\x00" in name
    )


def mirror_receipt_to_nas(
    receipt: Mapping[str, Any] | Path,
    filename: str,
    nas_root: Path | str = DEFAULT_NAS_RECEIPT_ROOT,
) -> NasMirrorResult:
    """Atomically write a redacted receipt under ``nas_root``; never crash if NAS is offline.

    Raises ``ValueError`` for unsafe filenames. A missing/unwritable NAS gives
    ``mirrored=False, fallback_used=True``.
    """
    if _unsafe_filename(filename):
        raise ValueError(f"unsafe receipt filename {filename!r}")
    now = now_et_str()
    try:
        if isinstance(receipt, Path):
            payload: Any = json.loads(receipt.read_text(encoding="utf-8"))
        else:
            payload = dict(receipt)
    except (OSError, ValueError) as exc:
        return NasMirrorResult(False, True, None, "", f"receipt unreadable: {type(exc).__name__}", now)
    payload = redact_secrets(payload)
    if isinstance(payload, dict):
        for key in ("timestamp_et", "created_at_et", "emitted_at_et", "recorded_at_et"):
            if key in payload and not validate_et_timestamp(str(payload[key])):
                payload[key] = now
        if not any(k in payload for k in ("timestamp_et", "created_at_et", "emitted_at_et", "recorded_at_et")):
            payload["mirrored_at_et"] = now
    body = json.dumps(payload, sort_keys=True, indent=2, default=str)
    digest = _sha256_text(body)

    root = Path(nas_root)
    target = root / filename
    tmp_name: str | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not os.access(root, os.W_OK):
            raise PermissionError(f"{root} not writable")
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(root))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
        return NasMirrorResult(True, False, str(target), digest, "mirrored", now_et_str())
    except OSError as exc:
        return NasMirrorResult(
            False, True, None, digest, f"NAS unavailable ({type(exc).__name__}); fallback to local-only", now_et_str()
        )
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


# --------------------------------------------------------------------------- spine composition


def get_subsystem_descriptor() -> dict[str, Any]:
    return {
        "id": SUBSYSTEM_ID,
        "number": SUBSYSTEM_NUMBER,
        "name": "observability",
        "title": "Intelligence Observability",
        "division": 6,
        "capabilities": [
            "telemetry_spans_jsonl",
            "secret_redaction",
            "et_only_timestamps",
            "sha256_artifact_manifest",
            "replay_records",
            "nas_receipt_mirror",
        ],
        "entrypoints": {"ledger": "ExperimentObservabilityLedger", "mirror": "mirror_receipt_to_nas"},
        "spine_available": _spine is not None,
        "timezone": "America/New_York",
    }


def register_with_spine(registry: Any = None) -> dict[str, Any]:
    """Register the descriptor with ``registry`` (dict or object) or the spine, if present."""
    descriptor = get_subsystem_descriptor()
    if registry is not None:
        if isinstance(registry, dict):
            registry[SUBSYSTEM_ID] = descriptor
        else:
            for attr in ("register_subsystem", "register"):
                fn = getattr(registry, attr, None)
                if callable(fn):
                    fn(descriptor)
                    break
        return descriptor
    if _spine is not None:
        for attr in ("register_subsystem", "register"):
            fn = getattr(_spine, attr, None)
            if callable(fn):
                fn(descriptor)
                break
    return descriptor
