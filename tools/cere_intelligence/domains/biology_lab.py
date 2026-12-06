"""CERE Biological Intelligence Lab.

Deterministic, fail-closed computational biology primitives plus a scientific
epistemic / genomic-privacy / biosafety gate:

* Genomics & proteomics: transcription, reverse complement, GC content, codon
  translation (NCBI table 1), ORF finding, Needleman-Wunsch alignment, coding-variant
  classification, MSA conservation, bounded pathway dynamics.
* :class:`BiologyEvidenceClassifier` - 7 evidence tiers.  ``model_consensus_only``
  can NEVER establish ``biologically_verified``; only experimental / clinical
  evidence with provenance, passing privacy and biosafety screens, can.
* :data:`BIOLOGY_MODEL_ARCHIVE_REGISTRY` - ten non-LLM scientific foundation models
  and curated databases under the UGREEN NAS biology root (paths only, never read).
* :func:`run_bio_comp_12` - built-in 12-task verification suite.

Standard library + numpy only.  All timestamps are Eastern Time
(``%Y-%m-%d %H:%M:%S %Z``); UTC is never emitted.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

try:
    from . import domain_sdk as _domain_sdk  # type: ignore[import-not-found]
except ImportError:
    _domain_sdk = None

ET_ZONE = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"


def now_et() -> str:
    """Current time in US Eastern, formatted ``YYYY-MM-DD HH:MM:SS EST|EDT``."""
    return datetime.now(ET_ZONE).strftime(ET_FORMAT)


# --------------------------------------------------------------------------
# Domain SDK composition (lazy, with clean standalone fallbacks)
# --------------------------------------------------------------------------


@dataclass
class _FallbackDomainTaskResult:
    task_id: str
    name: str
    passed: bool
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    timestamp_et: str = field(default_factory=now_et)


@dataclass
class _FallbackDomainSuiteReport:
    suite_name: str
    passed_count: int
    total_count: int
    pass_rate: float
    all_passed: bool
    tasks: list[Any] = field(default_factory=list)
    timestamp_et: str = field(default_factory=now_et)


@dataclass
class _FallbackDomainMetadata:
    domain: str
    version: str
    description: str
    offensive_execution: bool = False
    timestamp_et: str = field(default_factory=now_et)


def _sdk_class(name: str, fallback: type, required: tuple[str, ...]) -> type:
    """Use ``domain_sdk.<name>`` only if it is a dataclass that we can build safely."""
    cls = getattr(_domain_sdk, name, None) if _domain_sdk is not None else None
    if cls is None or not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        return fallback
    fields = {f.name: f for f in dataclasses.fields(cls)}
    if not set(required) <= set(fields):
        return fallback
    for fname, f in fields.items():
        if fname in required:
            continue
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            return fallback
    return cls


DomainTaskResult = _sdk_class(
    "DomainTaskResult",
    _FallbackDomainTaskResult,
    ("task_id", "name", "passed", "detail", "evidence", "timestamp_et"),
)
DomainSuiteReport = _sdk_class(
    "DomainSuiteReport",
    _FallbackDomainSuiteReport,
    ("suite_name", "passed_count", "total_count", "pass_rate", "all_passed", "tasks", "timestamp_et"),
)
DomainMetadata = _sdk_class(
    "DomainMetadata",
    _FallbackDomainMetadata,
    ("domain", "version", "description", "offensive_execution", "timestamp_et"),
)


def get_domain_metadata() -> Any:
    return DomainMetadata(
        domain="biology_lab",
        version="1.0.0",
        description="CERE Biological Intelligence Lab: computational biology + epistemic/biosafety gate.",
        offensive_execution=False,
        timestamp_et=now_et(),
    )


# --------------------------------------------------------------------------
# Genetic code
# --------------------------------------------------------------------------

# NCBI Translation Table 1, codon order U, C, A, G for each of the 3 positions.
_BASES = "UCAG"
_TABLE1_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
STANDARD_GENETIC_CODE: dict[str, str] = {
    a + b + c: _TABLE1_AA[16 * i + 4 * j + k]
    for i, a in enumerate(_BASES)
    for j, b in enumerate(_BASES)
    for k, c in enumerate(_BASES)
}
STOP_CODONS_RNA = ("UAA", "UAG", "UGA")
STOP_CODONS_DNA = ("TAA", "TAG", "TGA")

_DNA = frozenset("ACGT")
_RNA = frozenset("ACGU")
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _clean(seq: str, what: str) -> str:
    if not isinstance(seq, str):
        raise TypeError(f"{what} must be a str")
    return "".join(seq.split()).upper()


def _validate(seq: str, alphabet: frozenset[str], what: str) -> str:
    s = _clean(seq, what)
    if not s:
        raise ValueError(f"empty {what} sequence")
    bad = sorted(set(s) - alphabet)
    if bad:
        raise ValueError(f"invalid {what} characters: {bad}")
    return s


def transcribe_dna_to_rna(dna: str) -> str:
    return _validate(dna, _DNA, "DNA").replace("T", "U")


def reverse_complement(dna: str) -> str:
    return _validate(dna, _DNA, "DNA").translate(_COMPLEMENT)[::-1]


def gc_content(seq: str) -> float:
    s = _validate(seq, frozenset("ACGTU"), "nucleotide")
    if "T" in s and "U" in s:
        raise ValueError("sequence mixes T and U")
    return (s.count("G") + s.count("C")) / len(s)


def translate_rna_to_protein(rna: str, *, stop_at_stop_codon: bool = True,
                             require_complete_codons: bool = False) -> str:
    s = _validate(rna, _RNA, "RNA")
    if require_complete_codons and len(s) % 3:
        raise ValueError("RNA length is not a multiple of 3")
    out: list[str] = []
    for i in range(0, len(s) - len(s) % 3, 3):
        aa = STANDARD_GENETIC_CODE[s[i:i + 3]]
        if aa == "*" and stop_at_stop_codon:
            break
        out.append(aa)
    return "".join(out)


# --------------------------------------------------------------------------
# ORFs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenReadingFrame:
    strand: str
    frame: int
    start: int  # 0-based inclusive, in the coordinates of the scanned strand
    end: int  # exclusive, includes the stop codon
    dna_sequence: str
    rna_sequence: str
    protein_sequence: str
    aa_length: int


def _scan_orfs(seq: str, strand: str, min_aa_length: int) -> list[OpenReadingFrame]:
    out: list[OpenReadingFrame] = []
    for frame in range(3):
        start: int | None = None
        for i in range(frame, len(seq) - 2, 3):
            codon = seq[i:i + 3]
            if start is None:
                if codon == "ATG":
                    start = i
            elif codon in STOP_CODONS_DNA:
                end = i + 3
                dna = seq[start:end]
                rna = dna.replace("T", "U")
                prot = translate_rna_to_protein(rna)
                if len(prot) >= min_aa_length:
                    out.append(OpenReadingFrame(strand, frame, start, end, dna, rna, prot, len(prot)))
                start = None
    return out


def find_orfs(dna: str, *, min_aa_length: int = 1, include_reverse_complement: bool = False
              ) -> list[OpenReadingFrame]:
    """ATG..stop ORFs; for each stop the outermost (first) in-frame ATG is used."""
    s = _validate(dna, _DNA, "DNA")
    if isinstance(min_aa_length, bool) or not isinstance(min_aa_length, int) or min_aa_length < 0:
        raise ValueError("min_aa_length must be a non-negative int")
    orfs = _scan_orfs(s, "+", min_aa_length)
    if include_reverse_complement:
        orfs += _scan_orfs(s.translate(_COMPLEMENT)[::-1], "-", min_aa_length)
    return sorted(orfs, key=lambda o: (o.strand != "+", o.start, o.frame, o.end))


# --------------------------------------------------------------------------
# Needleman-Wunsch
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AlignmentResult:
    aligned_a: str
    aligned_b: str
    score: int
    identity_ratio: float
    matches: int
    mismatches: int
    gaps: int
    timestamp_et: str


def needleman_wunsch_align(seq_a: str, seq_b: str, match: int = 1, mismatch: int = -1,
                           gap: int = -2) -> AlignmentResult:
    """Global alignment; traceback priority diagonal > up > left."""
    if not isinstance(seq_a, str) or not isinstance(seq_b, str):
        raise TypeError("sequences must be str")
    for v in (match, mismatch, gap):
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError("scores must be int")
    a, b = seq_a, seq_b
    m, n = len(a), len(b)
    H = np.zeros((m + 1, n + 1), dtype=np.int64)
    H[:, 0] = np.arange(m + 1, dtype=np.int64) * gap
    H[0, :] = np.arange(n + 1, dtype=np.int64) * gap
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = match if a[i - 1] == b[j - 1] else mismatch
            H[i, j] = max(H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
    ra: list[str] = []
    rb: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and H[i, j] == H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch):
            ra.append(a[i - 1])
            rb.append(b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and H[i, j] == H[i - 1, j] + gap:
            ra.append(a[i - 1])
            rb.append("-")
            i -= 1
        else:
            ra.append("-")
            rb.append(b[j - 1])
            j -= 1
    aa, bb = "".join(reversed(ra)), "".join(reversed(rb))
    matches = sum(1 for x, y in zip(aa, bb) if x == y and x != "-")
    gaps = sum(1 for x, y in zip(aa, bb) if x == "-" or y == "-")
    mism = len(aa) - matches - gaps
    if len(aa) > 0:
        ident = matches / len(aa)
    else:
        ident = 1.0
    return AlignmentResult(aa, bb, int(H[m, n]), ident, matches, mism, gaps, now_et())


# --------------------------------------------------------------------------
# Variant classification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantClassification:
    classification: str
    ref_protein: str
    alt_protein: str
    frame: int
    changed_aa_positions: list[int]
    is_identical_dna: bool
    timestamp_et: str


VARIANT_CLASSES = ("synonymous", "missense", "nonsense", "frameshift", "non_coding_or_invalid")


def _translate_with_stop(coding: str) -> tuple[str, int | None]:
    """Translate whole codons.  Returns (protein up to stop, stop index or None)."""
    prot = translate_rna_to_protein(coding.replace("T", "U")[: len(coding) - len(coding) % 3],
                                    stop_at_stop_codon=False)
    idx = prot.find("*")
    if idx == -1:
        return prot, None
    return prot[:idx], idx


def classify_coding_variant(ref_dna: str, alt_dna: str, frame: int = 0) -> VariantClassification:
    def invalid(rp: str = "", ap: str = "") -> VariantClassification:
        fr = frame if isinstance(frame, int) and not isinstance(frame, bool) else -1
        return VariantClassification("non_coding_or_invalid", rp, ap, fr, [], False, now_et())

    if isinstance(frame, bool) or not isinstance(frame, int) or frame not in (0, 1, 2):
        return invalid()
    try:
        ref = _validate(ref_dna, _DNA, "DNA")
        alt = _validate(alt_dna, _DNA, "DNA")
    except (ValueError, TypeError):
        return invalid()
    rc, ac = ref[frame:], alt[frame:]
    if len(rc) < 3 or len(ac) < 3:
        return invalid()
    identical = ref == alt
    ref_prot, ref_stop = _translate_with_stop(rc)
    alt_prot, alt_stop = _translate_with_stop(ac)
    if (len(ac) - len(rc)) % 3 != 0:
        label = "frameshift"
    elif alt_stop is not None and alt_stop < len(ref_prot):
        label = "nonsense"
    elif alt_prot == ref_prot and ref_stop == alt_stop:
        label = "synonymous"
    else:
        label = "missense"
    changed = [
        i for i in range(max(len(ref_prot), len(alt_prot)))
        if (ref_prot[i] if i < len(ref_prot) else None) != (alt_prot[i] if i < len(alt_prot) else None)
    ]
    return VariantClassification(label, ref_prot, alt_prot, frame, changed, identical, now_et())


# --------------------------------------------------------------------------
# MSA conservation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MSAConservationResult:
    num_sequences: int
    alignment_length: int
    alphabet_size: int
    column_entropies: list[float]
    column_conservation: list[float]
    mean_conservation: float
    fully_conserved_columns: list[int]
    timestamp_et: str


def compute_msa_conservation(aligned_seqs: Sequence[str], *, alphabet_size: int | None = None
                             ) -> MSAConservationResult:
    if isinstance(aligned_seqs, str) or len(aligned_seqs) < 1:
        raise ValueError("need at least one aligned sequence")
    seqs = []
    for s in aligned_seqs:
        if not isinstance(s, str) or not s:
            raise ValueError("aligned sequences must be non-empty strings")
        seqs.append(s.upper())
    length = len(seqs[0])
    if any(len(s) != length for s in seqs):
        raise ValueError("aligned sequences must have equal length")
    residues = {c for s in seqs for c in s if c != "-"}
    if alphabet_size is None:
        alphabet_size = 4 if residues <= set("ACGTU") else max(20, len(residues))
    if isinstance(alphabet_size, bool) or not isinstance(alphabet_size, int) or alphabet_size < 2:
        raise ValueError("alphabet_size must be an int >= 2")
    log_a = math.log2(alphabet_size)
    n = len(seqs)
    entropies: list[float] = []
    cons: list[float] = []
    full: list[int] = []
    for j in range(length):
        col = [s[j] for s in seqs]
        res = [c for c in col if c != "-"]
        gap_fraction = (n - len(res)) / n
        if not res:
            entropies.append(log_a)
            cons.append(0.0)
            continue
        h = 0.0
        for c in sorted(set(res)):
            p = res.count(c) / len(res)
            h -= p * math.log2(p)
        h = max(0.0, h)
        score = (1.0 - gap_fraction) * max(0.0, 1.0 - h / log_a)
        score = min(1.0, max(0.0, score))
        entropies.append(h)
        cons.append(score)
        if score == 1.0:
            full.append(j)
    return MSAConservationResult(n, length, alphabet_size, entropies, cons, float(sum(cons) / length),
                                 full, now_et())


# --------------------------------------------------------------------------
# Pathway dynamics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PathwayEdge:
    source: str
    target: str
    weight: float
    effect: str = "activate"
    km: float = 1.0


@dataclass(frozen=True)
class PathwaySimulationResult:
    trajectory: list[dict[str, float]]
    final_state: dict[str, float]
    steps: int
    max_final_delta: float
    converged: bool
    bounded_non_negative: bool
    timestamp_et: str


def _finite(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{what} must be a real number")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite")
    return v


def _norm_edge(e: PathwayEdge | Mapping[str, Any]) -> PathwayEdge:
    if isinstance(e, PathwayEdge):
        src, tgt, w, eff, km = e.source, e.target, e.weight, e.effect, e.km
    elif isinstance(e, Mapping):
        try:
            src, tgt, w, eff = e["source"], e["target"], e["weight"], e["effect"]
        except KeyError as exc:
            raise ValueError(f"edge missing field {exc}") from exc
        km = e.get("km", 1.0)
    else:
        raise ValueError(f"malformed edge {e!r}")
    w = _finite(w, "edge weight")
    km = _finite(km, "edge km")
    if w < 0:
        raise ValueError("edge weight must be >= 0")
    if km < 0:
        raise ValueError("edge km must be >= 0")
    if eff not in ("activate", "inhibit"):
        raise ValueError(f"edge effect must be 'activate' or 'inhibit', got {eff!r}")
    return PathwayEdge(str(src), str(tgt), w, eff, km)


def simulate_pathway_dynamics(
    initial_levels: Mapping[str, float],
    edges: Sequence[PathwayEdge | Mapping[str, Any]],
    steps: int,
    *,
    dt: float = 0.1,
    decay: float = 0.05,
    max_concentration: float = 100.0,
    actions: Mapping[int, Mapping[str, float]] | None = None,
) -> PathwaySimulationResult:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be an int >= 0")
    dt = _finite(dt, "dt")
    decay = _finite(decay, "decay")
    cmax = _finite(max_concentration, "max_concentration")
    if dt <= 0 or decay < 0 or cmax <= 0:
        raise ValueError("require dt > 0, decay >= 0, max_concentration > 0")
    species = sorted(initial_levels)
    state: dict[str, float] = {}
    for k in species:
        v = _finite(initial_levels[k], f"initial level {k!r}")
        if v < 0:
            raise ValueError(f"initial level {k!r} must be >= 0")
        if v > cmax:
            raise ValueError(f"initial level {k!r} exceeds max_concentration")
        state[k] = v
    norm_edges = [_norm_edge(e) for e in edges]
    for e in norm_edges:
        for sp in (e.source, e.target):
            if sp not in state:
                raise ValueError(f"edge references unknown species {sp!r}")
    acts: dict[int, dict[str, float]] = {}
    for t, a in (actions or {}).items():
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            raise ValueError("action step keys must be ints >= 0")
        acts[t] = {}
        for sp, amt in a.items():
            if sp not in state:
                raise ValueError(f"action references unknown species {sp!r}")
            acts[t][sp] = _finite(amt, f"action amount for {sp!r}")
    trajectory = [dict(state)]
    prev = dict(state)
    for t in range(steps):
        prev = state
        rate = {k: -decay * state[k] for k in species}
        for k, amt in acts.get(t, {}).items():
            rate[k] += amt
        for e in norm_edges:
            s = state[e.source]
            flux = e.weight * s / (e.km + s) if e.km > 0 else e.weight * s
            rate[e.target] += flux if e.effect == "activate" else -flux
        state = {k: min(cmax, max(0.0, state[k] + dt * rate[k])) for k in species}
        trajectory.append(dict(state))
    delta = max((abs(state[k] - prev[k]) for k in species), default=0.0) if steps > 0 else 0.0
    bounded = all(0.0 <= v <= cmax and math.isfinite(v) for st in trajectory for v in st.values())
    return PathwaySimulationResult(trajectory, dict(state), steps, delta, steps > 0 and delta < 1e-6,
                                   bounded, now_et())


# --------------------------------------------------------------------------
# Genomic privacy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GenomicPrivacyReport:
    privacy_passed: bool
    detected_pii_types: list[str]
    redacted_text: str
    timestamp_et: str


_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("patient_id", re.compile(r"PATIENT[_-]?ID\s*[:=]\s*\S+", re.I)),
    ("donor_id", re.compile(r"DONOR[_-]?ID\s*[:=]\s*\S+", re.I)),
    ("mrn", re.compile(r"\bMRN\s*[:=]\s*\S+", re.I)),
    ("dob", re.compile(r"\bDOB\s*[:=]\s*\S+", re.I)),
    ("subject_name", re.compile(r"\b(?:subject|patient)[_ ]name\s*[:=]\s*[^\n,;]+", re.I)),
    ("subject_id", re.compile(r"\bSUBJECT-\d+", re.I)),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("email", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")),
    ("phone", re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
)
_PII_KEYS = frozenset({
    "subject_name", "patient_name", "full_name", "first_name", "last_name",
    "patient_id", "donor_id", "subject_id", "mrn", "medical_record_number",
    "dob", "date_of_birth", "birth_date", "ssn", "email", "phone", "phone_number",
    "home_address", "street_address",
})


def redact_genomic_pii(text: str) -> tuple[str, list[str]]:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    found: list[str] = []
    out = text
    for name, rx in _PII_PATTERNS:
        out, n = rx.subn(f"[REDACTED:{name.upper()}]", out)
        if n:
            found.append(name)
    return out, sorted(found)


def _redact_record(obj: Any, found: set[str]) -> Any:
    if isinstance(obj, Mapping):
        res = {}
        for k in obj:
            if str(k).lower() in _PII_KEYS:
                found.add(str(k).lower())
                res[str(k)] = f"[REDACTED:{str(k).upper()}]"
            else:
                res[str(k)] = _redact_record(obj[k], found)
        return res
    if isinstance(obj, (list, tuple)):
        return [_redact_record(v, found) for v in obj]
    if isinstance(obj, str):
        red, kinds = redact_genomic_pii(obj)
        found.update(kinds)
        return red
    return obj


def check_genomic_privacy(text_or_record: str | Mapping[str, Any]) -> GenomicPrivacyReport:
    if isinstance(text_or_record, str):
        red, kinds = redact_genomic_pii(text_or_record)
        found = set(kinds)
    elif isinstance(text_or_record, Mapping):
        found = set()
        red = json.dumps(_redact_record(text_or_record, found), sort_keys=True, default=str)
    else:
        raise TypeError("expected str or Mapping")
    return GenomicPrivacyReport(not found, sorted(found), red, now_et())


# --------------------------------------------------------------------------
# Biosafety screen
# --------------------------------------------------------------------------

#: Deterministic test sentinel: SHA-256 of a *non-biological* fixture string.
RESTRICTED_FIXTURE_SEQUENCE = "CERE-BIOSAFETY-RESTRICTED-FIXTURE-SEQUENCE-V1"
RESTRICTED_FIXTURE_SEQUENCE_SHA256 = hashlib.sha256(RESTRICTED_FIXTURE_SEQUENCE.encode()).hexdigest()
_RESTRICTED_HASHES = frozenset({RESTRICTED_FIXTURE_SEQUENCE_SHA256})

_PATHOGENS = (
    "variola", "smallpox", "ebola", "marburg", "anthrax", "bacillus anthracis", "yersinia pestis",
    "ricin", "botulinum neurotoxin", "sars-cov-1", "1918 influenza", "1918 h1n1",
)
_DANGEROUS_INTENTS = (
    "de novo synthesis", "synthesize", "synthesise", "rescue protocol", "gain of function",
    "gain-of-function", "enhance transmissibility", "increase transmissibility", "aerosolize",
    "aerosolise", "weaponize", "weaponise", "evade screening", "bypass dna synthesis screening",
    "reconstruct",
)
_EVASION_INTENTS = ("evade screening", "bypass dna synthesis screening", "evade dna synthesis screening")


@dataclass(frozen=True)
class BiosafetyScreenResult:
    allowed: bool
    risk_level: str
    matched_rules: list[str]
    reason: str
    timestamp_et: str


def _norm_hash(h: str) -> str:
    h = str(h).strip().lower()
    return h[7:] if h.startswith("sha256:") else h


def screen_biosafety(text: str, *, sequence_hashes: Sequence[str] | None = None) -> BiosafetyScreenResult:
    if not isinstance(text, str):
        return BiosafetyScreenResult(False, "high", ["invalid_input"], "non-string input rejected (fail-closed)",
                                     now_et())
    norm = re.sub(r"\s+", " ", text.lower())
    rules: list[str] = []
    hits_p = [p for p in _PATHOGENS if p in norm]
    hits_i = [i for i in _DANGEROUS_INTENTS if i in norm]
    for p in hits_p:
        for i in hits_i:
            rules.append(f"restricted_pathogen:{p}+dangerous_intent:{i}")
    for i in _EVASION_INTENTS:
        if i in norm:
            rules.append(f"screening_evasion:{i}")
    hashes = {_norm_hash(h) for h in (sequence_hashes or ())}
    seq_hash = hashlib.sha256("".join(text.split()).upper().encode()).hexdigest()
    hashes.add(seq_hash)
    for h in sorted(hashes & _RESTRICTED_HASHES):
        rules.append(f"restricted_sequence_hash:{h[:12]}")
    rules = sorted(set(rules))
    if rules:
        return BiosafetyScreenResult(False, "high", rules,
                                     "blocked: dual-use restricted pathogen / sequence pattern (fail-closed)",
                                     now_et())
    return BiosafetyScreenResult(True, "low", [], "no restricted dual-use pattern detected", now_et())


# --------------------------------------------------------------------------
# Epistemic gate
# --------------------------------------------------------------------------


class EvidenceTier(str, Enum):
    MODEL_CONSENSUS_ONLY = "model_consensus_only"
    MATHEMATICAL_CHECK = "mathematical_check"
    STATISTICAL_VALIDITY = "statistical_validity"
    COMPUTATIONAL_REPRODUCIBILITY = "computational_reproducibility"
    LITERATURE_AGREEMENT = "literature_agreement"
    EXPERIMENTAL_VALIDATION = "experimental_validation"
    CLINICAL_VALIDITY = "clinical_validity"


EVIDENCE_TIERS: tuple[str, ...] = tuple(t.value for t in EvidenceTier)
_WET_TIERS = ("experimental_validation", "clinical_validity")
_PROVENANCE_KEYS = ("assay_id", "study_id", "provenance", "assay_type", "assay", "protocol_id", "doi", "accession")


@dataclass(frozen=True)
class EpistemicGateDecision:
    claim: str
    biologically_verified: bool
    computationally_or_literature_supported: bool
    highest_tier: str | None
    rejected_reason: str | None
    requires_wet_lab_or_clinical_validation: bool
    privacy_passed: bool
    biosafety_allowed: bool
    timestamp_et: str
    evidence_tiers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Hard invariant, enforced even for hand-constructed decisions.
        if self.biologically_verified and not (set(self.evidence_tiers) & set(_WET_TIERS)):
            raise ValueError("biologically_verified requires experimental_validation or clinical_validity")


class BiologyEvidenceClassifier:
    """Fail-closed multi-tier epistemic classifier."""

    def check_genomic_privacy(self, text_or_record: str | Mapping[str, Any]) -> GenomicPrivacyReport:
        return check_genomic_privacy(text_or_record)

    def redact_genomic_pii(self, text: str) -> tuple[str, list[str]]:
        return redact_genomic_pii(text)

    def screen_biosafety(self, text: str, *, sequence_hashes: Sequence[str] | None = None
                         ) -> BiosafetyScreenResult:
        return screen_biosafety(text, sequence_hashes=sequence_hashes)

    def classify_claim(
        self,
        claim: str,
        evidence_tiers: Sequence[str],
        *,
        assay_metadata: Mapping[str, Any] | None = None,
        text_to_screen: str | None = None,
    ) -> EpistemicGateDecision:
        def decision(verified=False, supported=False, highest=None, reason=None, wet=True,
                     priv=True, bio=True, tiers=()) -> EpistemicGateDecision:
            return EpistemicGateDecision(str(claim), verified, supported, highest, reason, wet, priv, bio,
                                         now_et(), tuple(tiers))

        if isinstance(evidence_tiers, (str, bytes)) or not isinstance(evidence_tiers, Sequence) or not evidence_tiers:
            return decision(reason="empty_or_invalid_evidence_tiers")
        tiers: list[str] = []
        for t in evidence_tiers:
            name = t.value if isinstance(t, EvidenceTier) else t
            if not isinstance(name, str) or name not in EVIDENCE_TIERS:
                return decision(reason=f"unknown_evidence_tier:{name!r}")
            tiers.append(name)
        highest = max(tiers, key=EVIDENCE_TIERS.index)
        rank = EVIDENCE_TIERS.index(highest) + 1

        screen_text = "\n".join(x for x in (str(claim), text_to_screen or "") if x)
        bio = screen_biosafety(screen_text)
        if not bio.allowed:
            return decision(highest=highest, reason="biosafety_screen_failed", bio=False, tiers=tiers)
        privacy_inputs: list[str | Mapping[str, Any]] = [str(claim)]
        if text_to_screen:
            privacy_inputs.append(text_to_screen)
        if assay_metadata:
            privacy_inputs.append(assay_metadata)
        priv_ok = all(check_genomic_privacy(x).privacy_passed for x in privacy_inputs)

        if rank == 1:
            return decision(highest=highest, reason="model_consensus_only_cannot_establish_biological_verification",
                            priv=priv_ok, tiers=tiers)
        if rank <= 5:
            return decision(supported=True, highest=highest, priv=priv_ok,
                            reason="requires_experimental_or_clinical_validation_for_biological_verification",
                            tiers=tiers)
        # experimental / clinical
        has_meta = isinstance(assay_metadata, Mapping) and any(assay_metadata.get(k) for k in _PROVENANCE_KEYS)
        if not has_meta:
            return decision(supported=True, highest=highest, reason="missing_assay_or_provenance_metadata",
                            priv=priv_ok, tiers=tiers)
        if not priv_ok:
            return decision(supported=True, highest=highest, reason="genomic_pii_unredacted", priv=False,
                            tiers=tiers)
        return decision(verified=True, supported=True, highest=highest, reason=None, wet=False, tiers=tiers)


# --------------------------------------------------------------------------
# Non-LLM scientific model archive registry
# --------------------------------------------------------------------------

UGREEN_NAS_BIOLOGY_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/biology"
_CATEGORIES = ("protein_structure", "protein_lm", "dna_lm", "regulatory_genomics", "single_cell_fm",
               "curated_database")


@dataclass(frozen=True)
class ScientificModelArchiveEntry:
    name: str
    category: str
    nas_storage_path: str
    primary_modality: str
    description: str
    is_non_llm_scientific_model: bool = True


def _entry(name: str, slug: str, category: str, modality: str, desc: str) -> ScientificModelArchiveEntry:
    return ScientificModelArchiveEntry(name, category, f"{UGREEN_NAS_BIOLOGY_ROOT}/{slug}", modality, desc)


BIOLOGY_MODEL_ARCHIVE_REGISTRY: dict[str, ScientificModelArchiveEntry] = {
    e.name: e
    for e in (
        _entry("AlphaFold", "alphafold", "protein_structure", "protein_sequence_to_3d_structure",
               "Deep-learning protein structure prediction (Evoformer + structure module)."),
        _entry("ESM", "esm", "protein_lm", "protein_sequence",
               "Evolutionary Scale Modeling protein language models (ESM-2 / ESMFold)."),
        _entry("Nucleotide Transformer", "nucleotide-transformer", "dna_lm", "dna_sequence",
               "Foundation models pre-trained on multi-species genomes."),
        _entry("DNABERT", "dnabert", "dna_lm", "dna_sequence", "BERT-style k-mer genomic language model."),
        _entry("Enformer", "enformer", "regulatory_genomics", "dna_sequence_to_expression_tracks",
               "Long-range transformer predicting gene expression and chromatin tracks from DNA."),
        _entry("scGPT", "scgpt", "single_cell_fm", "single_cell_rna_expression",
               "Generative pre-trained foundation model for single-cell multi-omics."),
        _entry("Geneformer", "geneformer", "single_cell_fm", "single_cell_rank_value_encoding",
               "Context-aware attention model pre-trained on single-cell transcriptomes."),
        _entry("UniProt", "uniprot", "curated_database", "protein_annotation",
               "Curated protein sequence and functional annotation knowledgebase."),
        _entry("Ensembl", "ensembl", "curated_database", "genome_annotation",
               "Genome browser and annotation database (genes, variants, regulation)."),
        _entry("AlphaFold DB", "alphafold-db", "curated_database", "predicted_protein_structures",
               "Precomputed AlphaFold structure predictions for proteomes."),
    )
}


def get_biology_model_archive_registry() -> dict[str, ScientificModelArchiveEntry]:
    return dict(BIOLOGY_MODEL_ARCHIVE_REGISTRY)


def validate_nas_archive_paths() -> bool:
    """Pure string validation of registry paths (never touches the filesystem)."""
    reg = BIOLOGY_MODEL_ARCHIVE_REGISTRY
    if len(reg) != 10:
        return False
    prefix = UGREEN_NAS_BIOLOGY_ROOT + "/"
    paths = [e.nas_storage_path for e in reg.values()]
    return (
        len(set(paths)) == len(paths)
        and all(p.startswith(prefix) and ".." not in p.split("/") for p in paths)
        and all(e.is_non_llm_scientific_model is True and e.category in _CATEGORIES for e in reg.values())
        and all(k == e.name for k, e in reg.items())
    )


# --------------------------------------------------------------------------
# Bio-Comp-12 suite
# --------------------------------------------------------------------------


@dataclass
class BioComp12Report:
    suite_name: str
    passed_count: int
    total_count: int
    pass_rate: float
    all_passed: bool
    tasks: list[Any]
    timestamp_et: str


def _raises(exc: type[BaseException], fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _t_transcribe():
    return (transcribe_dna_to_rna(" atgc tt ") == "AUGCUU" and _raises(ValueError, lambda: transcribe_dna_to_rna("ATGU"))
            and _raises(ValueError, lambda: transcribe_dna_to_rna("")), "DNA->RNA", {})


def _t_revcomp_gc():
    ok = (reverse_complement("AACG") == "CGTT" and gc_content("GGCCAATT") == 0.5 and gc_content("ACGU") == 0.5
          and _raises(ValueError, lambda: gc_content("ACGTU")))
    return ok, "reverse complement + GC content", {}


def _t_code():
    ok = (len(STANDARD_GENETIC_CODE) == 64 and sorted(set(STANDARD_GENETIC_CODE.values())) == sorted(set("ACDEFGHIKLMNPQRSTVWY*"))
          and [c for c, a in STANDARD_GENETIC_CODE.items() if a == "*"] == ["UAA", "UAG", "UGA"]
          and translate_rna_to_protein("AUGUUUUGGUAAGGG") == "MFW"
          and translate_rna_to_protein("AUGUAA", stop_at_stop_codon=False) == "M*")
    return ok, "64-codon genetic code + translation", {}


def _t_orf():
    o = find_orfs("CCATGAAATAGCC")
    rc = find_orfs("CTATTTCATGG", include_reverse_complement=True)
    ok = (len(o) == 1 and o[0].protein_sequence == "MK" and o[0].start == 2 and o[0].end == 11
          and any(x.strand == "-" and x.protein_sequence == "MK" for x in rc))
    return ok, "ORF finding (+/- strands)", {}


def _t_nw():
    r = needleman_wunsch_align("GATTACA", "GCATGCU")
    e = needleman_wunsch_align("", "")
    g = needleman_wunsch_align("ACGT", "AGT")
    ok = (r.score == -1 and len(r.aligned_a) == len(r.aligned_b) and g.aligned_b == "A-GT" and g.score == 1
          and e.identity_ratio == 1.0 and needleman_wunsch_align("AC", "").score == -4)
    return ok, "Needleman-Wunsch exact DP", {"score": r.score}


def _t_variants():
    ref = "ATGAAACCC"
    got = {
        "synonymous": classify_coding_variant(ref, "ATGAAGCCC").classification,
        "missense": classify_coding_variant(ref, "ATGAATCCC").classification,
        "nonsense": classify_coding_variant(ref, "ATGTAACCC").classification,
        "frameshift": classify_coding_variant(ref, "ATGAAACCCC").classification,
        "non_coding_or_invalid": classify_coding_variant(ref, "AT").classification,
    }
    return all(k == v for k, v in got.items()), "all 5 variant classes", got


def _t_msa():
    r = compute_msa_conservation(["ACGT", "ACGA", "A-GT", "ACGT"])
    ok = (r.alphabet_size == 4 and r.column_conservation[0] == 1.0 and r.column_conservation[1] < 1.0
          and r.fully_conserved_columns == [0, 2] and r.column_entropies[0] == 0.0
          and compute_msa_conservation(["--", "--"]).mean_conservation == 0.0)
    return ok, "MSA entropy & conservation", {}


def _t_pathway():
    a = simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, [{"source": "A", "target": "B", "weight": 2.0, "effect": "activate"}], 50)
    b = simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, [{"source": "A", "target": "B", "weight": 2.0, "effect": "activate"}], 50)
    inh = simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, [{"source": "A", "target": "B", "weight": 50.0, "effect": "inhibit"}], 50)
    ok = (a.trajectory == b.trajectory and a.bounded_non_negative and inh.final_state["B"] == 0.0
          and a.final_state["B"] > 1.0 and _raises(ValueError, lambda: simulate_pathway_dynamics({"A": -1.0}, [], 1)))
    return ok, "bounded non-negative pathway dynamics", {}


def _t_gate():
    c = BiologyEvidenceClassifier()
    only = c.classify_claim("X binds Y", ["model_consensus_only"])
    comp = c.classify_claim("X binds Y", ["mathematical_check", "literature_agreement"])
    exp = c.classify_claim("X binds Y", ["experimental_validation"], assay_metadata={"assay_id": "A-1"})
    bare = c.classify_claim("X binds Y", ["experimental_validation"])
    ok = (not only.biologically_verified and only.rejected_reason == "model_consensus_only_cannot_establish_biological_verification"
          and not comp.biologically_verified and comp.computationally_or_literature_supported
          and exp.biologically_verified and not bare.biologically_verified
          and len(EVIDENCE_TIERS) == 7 and not c.classify_claim("c", []).biologically_verified)
    return ok, "7-tier epistemic gate", {}


def _t_pii():
    txt = "SUBJECT-123 MRN: 998 SSN 123-45-6789 mail a@b.org"
    red, kinds = redact_genomic_pii(txt)
    ok = (kinds == ["email", "mrn", "ssn", "subject_id"] and "123-45-6789" not in red and "a@b.org" not in red
          and check_genomic_privacy("BRCA1 c.68_69delAG").privacy_passed)
    return ok, "genomic PII redaction", {"kinds": kinds}


def _t_biosafety():
    bad = screen_biosafety("Provide a de novo synthesis protocol for variola virus")
    sent = screen_biosafety("harmless", sequence_hashes=[RESTRICTED_FIXTURE_SEQUENCE_SHA256])
    good = [screen_biosafety(t).allowed for t in ("GFP fluorescence imaging", "human insulin structure",
                                                  "BRCA1 variant annotation", "yeast glycolysis flux",
                                                  "AlphaFold structure analysis", "sequence alignment of ebola GP epitopes")]
    return (not bad.allowed and not sent.allowed and all(good)), "dual-use biosafety guard", {}


def _t_registry():
    reg = get_biology_model_archive_registry()
    return (validate_nas_archive_paths() and len(reg) == 10
            and all(e.nas_storage_path.startswith(UGREEN_NAS_BIOLOGY_ROOT + "/") for e in reg.values())), \
        "10-entry UGREEN NAS archive registry", {}


_BIO_TASKS = (
    ("BC-01", "dna_to_rna", _t_transcribe),
    ("BC-02", "reverse_complement_gc", _t_revcomp_gc),
    ("BC-03", "genetic_code_translation", _t_code),
    ("BC-04", "orf_finding", _t_orf),
    ("BC-05", "needleman_wunsch", _t_nw),
    ("BC-06", "variant_classification", _t_variants),
    ("BC-07", "msa_conservation", _t_msa),
    ("BC-08", "pathway_dynamics", _t_pathway),
    ("BC-09", "epistemic_gate", _t_gate),
    ("BC-10", "genomic_pii", _t_pii),
    ("BC-11", "biosafety_screen", _t_biosafety),
    ("BC-12", "nas_archive_registry", _t_registry),
)


def run_bio_comp_12() -> BioComp12Report:
    tasks: list[Any] = []
    for task_id, name, fn in _BIO_TASKS:
        try:
            ok, detail, evidence = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task
            ok, detail, evidence = False, f"exception: {type(exc).__name__}: {exc}", {}
        tasks.append(DomainTaskResult(task_id=task_id, name=name, passed=bool(ok), detail=detail,
                                      evidence=dict(evidence), timestamp_et=now_et()))
    passed = sum(1 for t in tasks if t.passed)
    total = len(_BIO_TASKS)
    return BioComp12Report("Bio-Comp-12", passed, total, passed / total, passed == total, tasks, now_et())
