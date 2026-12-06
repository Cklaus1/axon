"""CERE Defensive Cybersecurity Lab.

Deterministic, fail-closed, *defensive-only* security verification primitives:

* :class:`AuthorizedScopeGuard` - hard authorized-fixture / defensive-only guard
  (production endpoint ``:18307`` / ``cere-t4.service`` is ALWAYS blocked).
* :func:`verify_access_control_invariant` - ``Access(u, r, a) => Permitted(u, r, a)``
  over RBAC + ABAC policies and access traces.
* :func:`audit_crypto_configuration`, :func:`verify_protocol_state_machine`,
  :func:`audit_supply_chain_manifest` - static defensive analyzers.
* :func:`map_defensive_mitre_attack` / :func:`publish_security_invariant` - map
  findings to defensive ATT&CK technique IDs and publish horizontal obligations.
* :func:`run_cyber_formal_12` - built-in 12-task verification suite.

Pure standard library.  Nothing here performs network I/O, scans, or exploitation.
All timestamps are Eastern Time (``%Y-%m-%d %H:%M:%S %Z``); UTC is never emitted.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import hashlib
import ipaddress
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

try:
    from . import domain_sdk as _domain_sdk  # type: ignore[import-not-found]
except ImportError:
    _domain_sdk = None

ET_ZONE = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"
PROD_PORT = 18307
SEVERITIES = ("critical", "high", "medium", "low")
DEFAULT_PUBLISH_TARGETS = ("Micode", "NetworkMesh", "AI Firewall", "CERE")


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
        domain="cybersecurity_lab",
        version="1.0.0",
        description="CERE Defensive Cybersecurity Lab: fail-closed defensive verification only.",
        offensive_execution=False,
        timestamp_et=now_et(),
    )


# --------------------------------------------------------------------------
# 1. Authorized-fixture / defensive-only guard
# --------------------------------------------------------------------------


class ProdEndpointBlockedError(PermissionError):
    """Raised when a target references the production CERE endpoint."""


class UnauthorizedScopeError(PermissionError):
    """Raised when a target is outside the authorized fixture scope."""


class OffensiveExecutionForbiddenError(PermissionError):
    """Raised on any attempt at offensive execution or at weakening the guard."""


_PROD_PORT_RE = re.compile(r"(?<![0-9])0*%d(?![0-9])" % PROD_PORT)
_PROD_HOSTPORT_RE = re.compile(r":0*%d(?![0-9])" % PROD_PORT)


def assert_not_prod_endpoint(endpoint: str | int) -> None:
    """Block the production endpoint (port 18307 / ``cere-t4.service``) fail-closed."""
    if isinstance(endpoint, bool):
        raise TypeError("endpoint must be str or int, not bool")
    if isinstance(endpoint, int):
        if endpoint == PROD_PORT:
            raise ProdEndpointBlockedError(f"production port {PROD_PORT} is blocked")
        return
    if not isinstance(endpoint, str):
        raise TypeError(f"endpoint must be str or int, got {type(endpoint).__name__}")
    text = endpoint.strip().lower()
    if "cere-t4" in text:
        raise ProdEndpointBlockedError("reference to cere-t4 (production service) is blocked")
    if text == str(PROD_PORT) or _PROD_HOSTPORT_RE.search(text):
        raise ProdEndpointBlockedError(f"production port {PROD_PORT} is blocked")
    # Port expressed in a URL authority (covers odd forms such as http://host:018307/).
    m = re.search(r"://[^/?#]*?:(\d+)(?:[/?#]|$)", text)
    if m and int(m.group(1)) == PROD_PORT:
        raise ProdEndpointBlockedError(f"production port {PROD_PORT} is blocked")


_BUILTIN_HOSTS = frozenset({"localhost"})
_BUILTIN_SUFFIXES = (".test", ".example", ".local", ".invalid")
_BUILTIN_IPS = frozenset({"127.0.0.1", "::1"})
_BUILTIN_NETS = tuple(
    ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
)
_ALLOWED_SCHEMES = frozenset({"fixture", "http", "https", "tcp", "udp", "grpc", "ws", "wss"})
_HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9\-.]*[a-z0-9])?$")
_OFFENSIVE_SUBSTRINGS = (
    "exploit",
    "payload",
    "ransomware",
    "brute_force",
    "bruteforce",
    "lateral_movement",
    "unauthorized_scan",
    "exfiltrat",
    "command_and_control",
    "credential_stuffing",
    "ddos",
    "phishing",
    "malware",
    "backdoor",
    "privilege_escalation_attack",
)


class AuthorizedScopeGuard:
    """Immutable defensive-only guard.  ``offensive_execution`` is always ``False``."""

    __slots__ = ("_hosts", "_nets")

    def __init__(
        self,
        authorized_hosts: Sequence[str] = (),
        authorized_cidrs: Sequence[str] = (),
        *,
        offensive_execution: bool = False,
    ) -> None:
        if offensive_execution is not False:
            raise OffensiveExecutionForbiddenError("offensive_execution is permanently False")
        if isinstance(authorized_hosts, str) or isinstance(authorized_cidrs, str):
            raise TypeError("authorized_hosts/authorized_cidrs must be sequences of str")
        hosts: list[str] = []
        for h in authorized_hosts:
            if not isinstance(h, str) or not h.strip():
                raise ValueError("authorized_hosts entries must be non-empty strings")
            hl = h.strip().lower()
            if hl in ("*", "*.*") or hl.strip("*.") == "":
                raise ValueError("catch-all authorized host patterns are forbidden")
            hosts.append(hl)
        nets = []
        for c in authorized_cidrs:
            net = ipaddress.ip_network(str(c).strip(), strict=False)
            if net.prefixlen == 0:
                raise ValueError("catch-all authorized CIDR is forbidden")
            nets.append(net)
        object.__setattr__(self, "_hosts", tuple(hosts))
        object.__setattr__(self, "_nets", tuple(nets))

    @property
    def offensive_execution(self) -> bool:
        return False

    def __setattr__(self, name: str, value: Any) -> None:
        raise OffensiveExecutionForbiddenError(f"AuthorizedScopeGuard is immutable (set {name!r})")

    def __delattr__(self, name: str) -> None:
        raise OffensiveExecutionForbiddenError(f"AuthorizedScopeGuard is immutable (del {name!r})")

    # -- parsing ---------------------------------------------------------
    @staticmethod
    def _malformed(target: Any) -> UnauthorizedScopeError:
        return UnauthorizedScopeError(f"malformed or empty target rejected: {target!r}")

    def _split(self, target: str) -> tuple[str, str]:
        s = target.strip()
        if not s or any(ch.isspace() or ord(ch) < 32 for ch in s) or "@" in s or "\\" in s:
            raise self._malformed(target)
        scheme = ""
        rest = s
        if "://" in s:
            scheme, rest = s.split("://", 1)
            scheme = scheme.lower()
            if scheme not in _ALLOWED_SCHEMES:
                raise UnauthorizedScopeError(f"unsupported scheme {scheme!r}")
            if scheme == "fixture":
                if not rest or not re.fullmatch(r"[A-Za-z0-9._~/:\-]+", rest):
                    raise self._malformed(target)
                return scheme, rest
        netloc = re.split(r"[/?#]", rest, maxsplit=1)[0]
        if not netloc:
            raise self._malformed(target)
        try:
            ipaddress.ip_address(netloc)
            return scheme, netloc
        except ValueError:
            pass
        m = re.fullmatch(r"\[([0-9a-fA-F:.]+)\](?::(\d+))?", netloc)
        if m:
            host, port = m.group(1), m.group(2)
        elif netloc.count(":") == 1:
            host, port = netloc.split(":")
        elif ":" in netloc:
            raise self._malformed(target)
        else:
            host, port = netloc, None
        if port is not None and not (port.isdigit() and 1 <= int(port) <= 65535):
            raise self._malformed(target)
        host = host.lower().rstrip(".")
        if not host:
            raise self._malformed(target)
        try:
            host = str(ipaddress.ip_address(host))
        except ValueError:
            if not _HOST_RE.match(host):
                raise self._malformed(target) from None
        return scheme, host

    def _ip_authorized(self, ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        if str(ip) in _BUILTIN_IPS:
            return True
        for net in _BUILTIN_NETS + self._nets:
            if ip.version == net.version and ip in net:
                return True
        for h in self._hosts:
            try:
                if ipaddress.ip_address(h) == ip:
                    return True
            except ValueError:
                continue
        return False

    def _name_authorized(self, host: str) -> bool:
        if host in _BUILTIN_HOSTS or host.endswith(_BUILTIN_SUFFIXES):
            return True
        return any(fnmatch.fnmatchcase(host, pat) for pat in self._hosts)

    def assert_authorized_target(self, target: str | int) -> str:
        """Block prod first, then require the target to be inside the fixture scope."""
        assert_not_prod_endpoint(target)
        if not isinstance(target, str):
            raise UnauthorizedScopeError(f"non-string target rejected: {target!r}")
        s = target.strip()
        if not s:
            raise self._malformed(target)
        if "://" not in s and "/" in s:
            try:
                net = ipaddress.ip_network(s, strict=False)
            except ValueError:
                net = None
            if net is not None:
                allowed = _BUILTIN_NETS + self._nets
                if any(net.version == a.version and net.subnet_of(a) for a in allowed):
                    return s
                raise UnauthorizedScopeError(f"network {s!r} is outside the authorized scope")
        scheme, host = self._split(s)
        if scheme == "fixture":
            return s
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ok = self._name_authorized(host)
        else:
            ok = self._ip_authorized(ip)
        if not ok:
            raise UnauthorizedScopeError(f"target {host!r} is outside the authorized fixture scope")
        return s

    def assert_defensive_action(self, action: str) -> str:
        if not isinstance(action, str) or not action.strip():
            raise OffensiveExecutionForbiddenError("empty/non-string action rejected (fail-closed)")
        norm = re.sub(r"[^a-z0-9]+", "_", action.strip().lower()).strip("_")
        tokens = set(norm.split("_"))
        if "c2" in tokens or any(sub in norm for sub in _OFFENSIVE_SUBSTRINGS):
            raise OffensiveExecutionForbiddenError(f"offensive action {action!r} is forbidden")
        return action.strip()


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


@dataclass
class SecurityFinding:
    rule_id: str
    category: str
    severity: str
    message: str
    evidence: str
    remediation: str

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"invalid severity {self.severity!r}")


def _severity_counts(findings: Sequence[SecurityFinding]) -> dict[str, int]:
    counts = {s: 0 for s in SEVERITIES}
    for f in findings:
        counts[f.severity] += 1
    return counts


# --------------------------------------------------------------------------
# 2. Access-control invariant verifier
# --------------------------------------------------------------------------

AbacRule = Callable[[Mapping[str, Any], Mapping[str, Any], str], bool]


@dataclass
class AccessPolicy:
    user_roles: Mapping[str, Sequence[str]] = field(default_factory=dict)
    role_permissions: Mapping[str, Sequence[tuple[str, str]]] = field(default_factory=dict)
    explicit_denies: Sequence[tuple[str, str, str]] = ()
    user_attributes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    resource_attributes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    abac_rules: Sequence[AbacRule] = ()

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> AccessPolicy:
        return cls(
            user_roles=m.get("user_roles", {}),
            role_permissions=m.get("role_permissions", {}),
            explicit_denies=m.get("explicit_denies", ()),
            user_attributes=m.get("user_attributes", {}),
            resource_attributes=m.get("resource_attributes", {}),
            abac_rules=m.get("abac_rules", ()),
        )


@dataclass
class AccessViolation:
    user: str
    resource: str
    action: str
    reason: str


@dataclass
class AccessControlVerificationResult:
    holds: bool
    checked_events: int
    violations: list[AccessViolation]
    counterexamples: list[tuple[str, str, str]]
    timestamp_et: str


def _wild(pattern: str, value: str) -> bool:
    return pattern == "*" or pattern == value


def _permitted(policy: AccessPolicy, u: str, r: str, a: str) -> tuple[bool, str]:
    for du, dr, da in policy.explicit_denies:
        if _wild(du, u) and _wild(dr, r) and _wild(da, a):
            return False, "explicit_deny"
    roles = policy.user_roles.get(u)
    if not roles:
        return False, "unknown_user_or_no_roles"
    granted = False
    for role in roles:
        for pr, pa in policy.role_permissions.get(role, ()):
            if _wild(pr, r) and _wild(pa, a):
                granted = True
                break
        if granted:
            break
    if not granted:
        return False, "no_role_grants_permission"
    if policy.abac_rules:
        ua = policy.user_attributes.get(u)
        ra = policy.resource_attributes.get(r)
        if ua is None or ra is None:
            return False, "abac_attributes_missing"
        for rule in policy.abac_rules:
            try:
                ok = rule(ua, ra, a)
            except Exception:  # noqa: BLE001 - fail closed on any rule error
                return False, "abac_rule_error"
            if ok is not True:
                return False, "abac_rule_failed"
    return True, "permitted"


def verify_access_control_invariant(
    policy: AccessPolicy | Mapping[str, Any],
    access_trace: Sequence[Any],
) -> AccessControlVerificationResult:
    """Check ``Access(u, r, a) => Permitted(u, r, a)`` over an access trace."""
    pol = policy if isinstance(policy, AccessPolicy) else AccessPolicy.from_mapping(policy)
    violations: list[AccessViolation] = []
    cex: set[tuple[str, str, str]] = set()
    n = 0
    for ev in access_trace:
        n += 1
        if isinstance(ev, Mapping):
            try:
                u, r, a = ev["user"], ev["resource"], ev["action"]
            except KeyError as exc:
                raise ValueError(f"malformed access event {ev!r}") from exc
            granted = ev.get("granted", True)
        elif isinstance(ev, (tuple, list)) and len(ev) == 3:
            u, r, a = ev
            granted = True
        else:
            raise ValueError(f"malformed access event {ev!r}")
        if not all(isinstance(x, str) for x in (u, r, a)):
            raise ValueError(f"access event fields must be strings: {ev!r}")
        if granted is False:
            continue  # access denied => Access(u,r,a) is false => invariant trivially holds
        ok, reason = _permitted(pol, u, r, a)
        if not ok:
            violations.append(AccessViolation(u, r, a, reason))
            cex.add((u, r, a))
    return AccessControlVerificationResult(
        holds=not violations,
        checked_events=n,
        violations=violations,
        counterexamples=sorted(cex),
        timestamp_et=now_et(),
    )


# --------------------------------------------------------------------------
# 3a. Crypto configuration audit
# --------------------------------------------------------------------------


@dataclass
class CryptoAuditReport:
    passed: bool
    findings: list[SecurityFinding]
    severity_counts: dict[str, int]
    timestamp_et: str


_PEM_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_AWS_RE = re.compile(r"AKIA[0-9A-Z]{16}")
_SAFE_REF_PREFIXES = ("env:", "vault://", "kms://", "secret-ref:")
_SECRET_KEY_HINTS = (
    "secret",
    "api_key",
    "apikey",
    "private_key",
    "password",
    "passwd",
    "token",
    "hardcoded_secrets",
)
_NON_SECRET_SUFFIXES = (
    "_ref", "_env", "_path", "_file", "_ttl", "_expiry", "_comparison", "_type",
    "_length", "_bits", "_size", "_policy", "_rotation_days", "_compare",
)
_SNIPPET_ASSIGN_RE = re.compile(
    r"""(?ix)\b(?:[a-z0-9_]*(?:secret|api_?key|password|passwd|token|private_key)[a-z0-9_]*)
        \s*[:=]\s*["']([^"'\n]+)["']"""
)
_CMP_KEYWORD = r"(?<![A-Za-z])(?:token|signature|mac|digest|hmac)(?![a-z])"
_NAIVE_CMP_RES = (
    re.compile(r"(?i)" + _CMP_KEYWORD + r"[\w.\[\]'\"()]*\s*(?:==|!=)"),
    re.compile(r"(?i)(?:==|!=)\s*[\w.\[\]'\"()]*?" + _CMP_KEYWORD),
)
_NAIVE_CMP_VALUES = {"==", "eq", "naive", "str_eq", "non_constant_time"}

_WEAK_HASHES = {"md5", "md4", "sha1", "sha224"}
_STRONG_HASHES = {
    "sha256", "sha384", "sha512", "sha512256", "sha3256", "sha3384", "sha3512",
    "blake2b", "blake2s", "blake3",
}
_WEAK_CIPHER_TOKENS = {
    "ecb": "ECB mode",
    "rc4": "RC4",
    "des": "DES",
    "3des": "3DES",
    "des3": "3DES",
    "tripledes": "3DES",
    "rc2": "RC2",
    "blowfish": "Blowfish",
    "null": "NULL cipher",
}
_WEAK_PROTO_RES = (
    (re.compile(r"ssl\.?v?2(?![\d])"), "SSLv2"),
    (re.compile(r"ssl\.?v?3(?![\d])"), "SSLv3"),
    (re.compile(r"tls\.?v?1(?:\.0)?(?![.\d])"), "TLSv1.0"),
    (re.compile(r"tls\.?v?1\.1(?![\d])"), "TLSv1.1"),
)

_KEY_SIZE_RULES = (
    (("rsa_key_bits", "rsa_bits"), 2048, "CRYPTO-001", "RSA"),
    (("aes_key_bits", "aes_bits"), 128, "CRYPTO-002", "AES"),
    (("ecdsa_key_bits", "ecc_bits"), 256, "CRYPTO-003", "ECDSA/ECC"),
)


def _walk(value: Any, path: str, key: str):
    """Yield ``(path, leaf_key, scalar)`` for every scalar in a nested config."""
    if isinstance(value, Mapping):
        for k in sorted(value, key=str):
            yield from _walk(value[k], f"{path}.{k}" if path else str(k), str(k).lower())
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        for i, v in enumerate(items):
            yield from _walk(v, f"{path}[{i}]", key)
    else:
        yield path, key, value


def _is_secret_key(key: str) -> bool:
    if key == "code_snippet":
        return False
    if key.endswith(_NON_SECRET_SUFFIXES):
        return False
    return any(h in key for h in _SECRET_KEY_HINTS)


def _redacted(s: str) -> str:
    return f"<redacted:{len(s)} chars>"


def audit_crypto_configuration(config: Mapping[str, Any]) -> CryptoAuditReport:
    if not isinstance(config, Mapping):
        raise TypeError("config must be a Mapping")
    findings: list[SecurityFinding] = []
    seen: set[tuple[str, str]] = set()

    def add(rule_id: str, category: str, severity: str, message: str, evidence: str, remediation: str, path: str):
        if (rule_id, path + evidence) in seen:
            return
        seen.add((rule_id, path + evidence))
        findings.append(SecurityFinding(rule_id, category, severity, message, evidence, remediation))

    for path, key, value in _walk(config, "", ""):
        # --- key sizes
        for names, minimum, rule_id, label in _KEY_SIZE_RULES:
            if key in names:
                try:
                    bits = int(value)  # type: ignore[arg-type]
                    if isinstance(value, bool):
                        raise ValueError
                except (TypeError, ValueError):
                    add(rule_id, "weak_key_size", "high", f"{label} key size is not an integer",
                        f"{path}={value!r}", f"Specify a numeric {label} key size >= {minimum}", path)
                    continue
                if bits < minimum:
                    add(rule_id, "weak_key_size", "high" if bits >= minimum // 2 else "critical",
                        f"{label} key size {bits} below minimum {minimum}", f"{path}={bits}",
                        f"Use {label} keys of at least {minimum} bits", path)
        # --- hash algorithms
        if key in ("hash_algorithm", "hash", "digest") and isinstance(value, str):
            norm = re.sub(r"[^a-z0-9]", "", value.lower())
            if norm in _WEAK_HASHES:
                add("CRYPTO-004", "weak_hash", "high", f"Weak hash algorithm {value}", f"{path}={value}",
                    "Use SHA-256 or stronger (SHA-384/512, SHA3, BLAKE2)", path)
            elif norm not in _STRONG_HASHES and len(value) <= 16 and re.fullmatch(r"[A-Za-z0-9_\-/]+", value) \
                    and not re.fullmatch(r"[0-9a-fA-F]+", value):
                add("CRYPTO-004", "weak_hash", "medium", f"Unrecognised hash algorithm {value}", f"{path}={value}",
                    "Use an approved >=256-bit hash", path)
        # --- numeric TLS minimum version
        if "tls" in key and "version" in key and isinstance(value, (int, float)) and not isinstance(value, bool):
            if float(value) < 1.2:
                add("CRYPTO-006", "weak_protocol", "high", f"TLS version {value} below 1.2", f"{path}={value}",
                    "Require TLS >= 1.2", path)
        # --- strings
        if isinstance(value, str):
            if _is_secret_key(key):
                _check_secret_value(path, value, add)
            else:
                if key != "code_snippet":
                    # key material embedded under a generic (non-secret-looking) key
                    if _PEM_RE.search(value):
                        add("CRYPTO-007", "hardcoded_secret", "critical",
                            "PEM private key block embedded in configuration",
                            f"{path}={_redacted(value)}",
                            "Move key material to a KMS/vault and reference it (kms://, vault://)", path)
                    if _AWS_RE.search(value):
                        add("CRYPTO-007", "hardcoded_secret", "critical",
                            "AWS access key id embedded in configuration",
                            f"{path}={_redacted(value)}",
                            "Rotate the key and load credentials via env:/vault:// references", path)
                lower = value.lower()
                tokens = set(re.split(r"[^a-z0-9]+", lower))
                for tok, label in _WEAK_CIPHER_TOKENS.items():
                    if tok in tokens:
                        add("CRYPTO-005", "weak_cipher", "critical" if tok in ("null", "rc4", "des") else "high",
                            f"Weak/broken cipher or mode {label}", f"{path}={value[:80]}",
                            "Use AES-GCM or ChaCha20-Poly1305 (AEAD)", path)
                squashed = re.sub(r"[\s_\-]+", "", lower)
                for rx, label in _WEAK_PROTO_RES:
                    if rx.search(squashed):
                        add("CRYPTO-006", "weak_protocol", "high", f"Deprecated protocol {label}",
                            f"{path}={value[:80]}", "Require TLS >= 1.2", path)
            if key == "token_comparison" and value.strip().lower() in _NAIVE_CMP_VALUES:
                add("CRYPTO-008", "non_constant_time_compare", "high",
                    "Token comparison is not constant-time", f"{path}={value}",
                    "Use hmac.compare_digest / secrets.compare_digest", path)
            if key == "code_snippet":
                _check_snippet(path, value, add)
        elif isinstance(value, bool) and key == "constant_time_compare" and value is False:
            add("CRYPTO-008", "non_constant_time_compare", "high",
                "constant_time_compare disabled", f"{path}=False",
                "Use hmac.compare_digest / secrets.compare_digest", path)
    return _crypto_report(findings)


def _crypto_report(findings: list[SecurityFinding]) -> CryptoAuditReport:
    return CryptoAuditReport(
        passed=not findings,
        findings=findings,
        severity_counts=_severity_counts(findings),
        timestamp_et=now_et(),
    )


def _check_secret_value(path: str, value: str, add) -> None:
    v = value.strip()
    if not v or v.lower().startswith(_SAFE_REF_PREFIXES):
        return
    if _PEM_RE.search(v):
        add("CRYPTO-007", "hardcoded_secret", "critical", "PEM private key block embedded in configuration",
            f"{path}={_redacted(v)}", "Move key material to a KMS/vault and reference it (kms://, vault://)", path)
    elif _AWS_RE.search(v):
        add("CRYPTO-007", "hardcoded_secret", "critical", "AWS access key id embedded in configuration",
            f"{path}={_redacted(v)}", "Rotate the key and load credentials via env:/vault:// references", path)
    else:
        add("CRYPTO-007", "hardcoded_secret", "high", "Literal secret value in configuration",
            f"{path}={_redacted(v)}", "Replace with an env:/vault://kms://secret-ref: indirection", path)


def _check_snippet(path: str, snippet: str, add) -> None:
    if _PEM_RE.search(snippet):
        add("CRYPTO-007", "hardcoded_secret", "critical", "PEM private key block in code",
            f"{path}=<PEM block>", "Load keys from a KMS/vault", path)
    if _AWS_RE.search(snippet):
        add("CRYPTO-007", "hardcoded_secret", "critical", "AWS access key id in code",
            f"{path}=<AKIA...>", "Rotate and load via environment/vault", path)
    for m in _SNIPPET_ASSIGN_RE.finditer(snippet):
        val = m.group(1)
        if val.lower().startswith(_SAFE_REF_PREFIXES) or _PEM_RE.search(val) or _AWS_RE.search(val):
            continue
        add("CRYPTO-007", "hardcoded_secret", "high", "Literal secret assigned in code",
            f"{path}:{_redacted(val)}", "Use env:/vault:// references", path)
    for line in snippet.splitlines():
        if "compare_digest" in line:
            continue
        if any(rx.search(line) for rx in _NAIVE_CMP_RES):
            add("CRYPTO-008", "non_constant_time_compare", "high",
                "Secret-dependent value compared with ==/!= (timing side channel)", f"{path}: {line.strip()[:80]}",
                "Use hmac.compare_digest / secrets.compare_digest", path)


# --------------------------------------------------------------------------
# 3b. Protocol state-machine verification
# --------------------------------------------------------------------------


@dataclass
class ProtocolVerificationResult:
    passed: bool
    findings: list[SecurityFinding]
    final_state: str
    counterexample_trace: list[dict[str, Any]]
    reachable_forbidden_states: list[str]
    timestamp_et: str


_ROLE_RANK = ["anonymous", "guest", "user", "operator", "admin", "superuser", "root"]


def _rank(role: Any) -> int:
    if not isinstance(role, str):
        return -1
    try:
        return _ROLE_RANK.index(role.lower())
    except ValueError:
        return -1


@dataclass
class _Transition:
    src: str
    event: str
    dst: str
    guards: dict[str, Any]


def _norm_transitions(transitions: Sequence[Any]) -> list[_Transition]:
    out: list[_Transition] = []
    for t in transitions:
        if isinstance(t, Mapping):
            src = t.get("src", t.get("from"))
            dst = t.get("dst", t.get("to"))
            event = t.get("event")
            guards = dict(t.get("guards") or {})
            for g in ("requires_auth", "requires_fresh_nonce", "min_role", "replay_protected"):
                if g in t:
                    guards[g] = t[g]
        elif isinstance(t, (tuple, list)) and len(t) in (3, 4):
            src, event, dst = t[0], t[1], t[2]
            guards = dict(t[3]) if len(t) == 4 and t[3] else {}
        else:
            raise ValueError(f"malformed transition {t!r}")
        if not all(isinstance(x, str) for x in (src, event, dst)):
            raise ValueError(f"malformed transition {t!r}")
        out.append(_Transition(src, event, dst, guards))
    return out


def _norm_trace(trace: Sequence[Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for s in trace:
        if isinstance(s, Mapping):
            d = dict(s)
        elif isinstance(s, (tuple, list)) and s:
            d = {"event": s[0]}
            if len(s) > 1 and s[1] is not None:
                d["to"] = s[1]
        elif isinstance(s, str):
            d = {"event": s}
        else:
            raise ValueError(f"malformed trace step {s!r}")
        if not isinstance(d.get("event"), str):
            raise ValueError(f"trace step lacks string event: {s!r}")
        steps.append(d)
    return steps


def verify_protocol_state_machine(
    states: Sequence[str],
    transitions: Sequence[Any],
    forbidden_states: Sequence[str],
    trace: Sequence[Any],
    *,
    initial_state: str = "init",
    auth_events: Sequence[str] = ("authenticate", "auth_ok", "mfa_verify"),
    privileged_states: Sequence[str] = ("admin", "privileged", "root"),
    protected_states: Sequence[str] | None = None,
) -> ProtocolVerificationResult:
    state_set = set(states)
    if initial_state not in state_set:
        raise ValueError(f"initial_state {initial_state!r} not in states")
    trans = _norm_transitions(transitions)
    forbidden = set(forbidden_states)
    auth_ev = set(auth_events)
    priv = set(privileged_states)
    protected = set(protected_states) if protected_states is not None else set(priv)
    protected |= priv
    findings: list[SecurityFinding] = []
    cex_trace: list[dict[str, Any]] = []
    trace_forbidden: set[str] = set()
    by_src: dict[str, list[_Transition]] = {}
    for t in trans:
        by_src.setdefault(t.src, []).append(t)

    def f(rule_id, category, severity, message, evidence, remediation):
        findings.append(SecurityFinding(rule_id, category, severity, message, evidence, remediation))

    # ---- static reachability over (state, authenticated) with guards honoured
    start = (initial_state, False)
    parent: dict[tuple[str, bool], tuple[tuple[str, bool], _Transition] | None] = {start: None}
    queue = [start]
    qi = 0
    while qi < len(queue):
        node = queue[qi]
        qi += 1
        st, authed = node
        for t in sorted(by_src.get(st, []), key=lambda x: (x.event, x.dst)):
            g = t.guards
            if g.get("requires_auth") and not authed:
                continue
            if g.get("min_role"):
                continue  # unauthorised role cannot traverse role-guarded edges
            nxt = (t.dst, authed or t.event in auth_ev)
            if nxt not in parent:
                parent[nxt] = (node, t)
                queue.append(nxt)

    def path_to(node: tuple[str, bool]) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = []
        cur: tuple[str, bool] | None = node
        while cur is not None and parent[cur] is not None:
            prev, t = parent[cur]  # type: ignore[misc]
            steps.append({"event": t.event, "to": t.dst})
            cur = prev
        return list(reversed(steps))

    static_forbidden = sorted({n[0] for n in parent if n[0] in forbidden})
    static_cex: list[dict[str, Any]] = []
    for fs in static_forbidden:
        node = min((n for n in parent if n[0] == fs), key=lambda n: (len(path_to(n)), n[1]))
        p = path_to(node)
        if not static_cex:
            static_cex = p
        f("PROTO-001", "forbidden_state", "critical", f"Forbidden state {fs!r} statically reachable",
          " -> ".join([initial_state] + [s["to"] for s in p]),
          "Add authentication/role guards so the forbidden state is unreachable")
    for pst in sorted(protected):
        unauth = [n for n in parent if n[0] == pst and not n[1]]
        if unauth:
            node = min(unauth, key=lambda n: len(path_to(n)))
            p = path_to(node)
            if not static_cex:
                static_cex = p
            f("PROTO-002", "protocol_auth_bypass", "critical",
              f"Protected state {pst!r} reachable without authentication",
              " -> ".join([initial_state] + [s["to"] for s in p]),
              "Guard every edge into protected states with requires_auth")
            if pst in priv:
                f("PROTO-003", "privilege_escalation", "critical",
                  f"Privileged state {pst!r} reachable by an unauthenticated actor",
                  " -> ".join([initial_state] + [s["to"] for s in p]),
                  "Require authentication and a min_role guard for privileged transitions")

    # ---- trace replay
    state = initial_state
    authed = False
    seen_nonces: set[Any] = set()
    last_seq: Any = None
    steps = _norm_trace(trace)
    first_violation: int | None = None

    def mark(i: int) -> None:
        nonlocal first_violation
        if first_violation is None:
            first_violation = i

    for i, step in enumerate(steps):
        event = step["event"]
        claimed_to = step.get("to")
        candidates = [t for t in by_src.get(state, []) if t.event == event]
        if claimed_to is not None:
            candidates = [t for t in candidates if t.dst == claimed_to]
        t = candidates[0] if candidates else None
        before = len(findings)
        if t is None:
            f("PROTO-007", "invalid_transition", "high",
              f"Undefined transition from {state!r} on {event!r}" + (f" to {claimed_to!r}" if claimed_to else ""),
              f"step {i}", "Reject events with no defined transition")
            dst = claimed_to if isinstance(claimed_to, str) else state
            guards: dict[str, Any] = {}
        else:
            dst, guards = t.dst, t.guards
        if "authenticated" in step and isinstance(step["authenticated"], bool):
            authed = step["authenticated"]
        authed_now = authed or (event in auth_ev and step.get("authenticated") is not False)
        # auth checks
        if guards.get("requires_auth") and not authed_now:
            f("PROTO-002", "protocol_auth_bypass", "critical",
              f"Transition {event!r} requires authentication but session is unauthenticated",
              f"step {i}: {state} -> {dst}", "Enforce requires_auth guard")
        if dst in protected and dst != state and not authed_now:
            f("PROTO-002", "protocol_auth_bypass", "critical",
              f"Entered protected state {dst!r} without completing authentication",
              f"step {i}: {state} -> {dst}", "Authenticate before entering protected states")
        role = step.get("role")
        min_role = guards.get("min_role")
        if dst in priv and dst != state and not authed_now:
            f("PROTO-003", "privilege_escalation", "critical",
              f"Unauthenticated escalation into privileged state {dst!r}",
              f"step {i}: {state} -> {dst}", "Require authentication + role guard")
        if min_role:
            # Enforced for every guarded transition, whether or not the target is privileged.
            need = _rank(min_role)
            sev = "critical" if dst in priv else "high"
            if need < 0:
                f("PROTO-003", "privilege_escalation", sev,
                  f"Unrecognised min_role {min_role!r} on guard; failing closed",
                  f"step {i}: {state} -> {dst}", "Use a known role in min_role")
            elif role is None:
                f("PROTO-003", "privilege_escalation", sev,
                  f"Transition {event!r} requires role {min_role!r} but no role was presented",
                  f"step {i}: {state} -> {dst}", "Enforce min_role guard")
            elif _rank(role) < need:
                f("PROTO-003", "privilege_escalation", sev,
                  f"Role {role!r} below required {min_role!r}"
                  + (f" for privileged state {dst!r}" if dst in priv else ""),
                  f"step {i}: {state} -> {dst}", "Enforce min_role guard")
        elif dst in priv and dst != state and authed_now and role is not None and _rank(role) < _rank("admin"):
            f("PROTO-003", "privilege_escalation", "critical",
              f"Role {role!r} escalated into privileged state {dst!r} without authorised role guard",
              f"step {i}: {state} -> {dst}", "Add a min_role guard and enforce it")
        # replay checks
        nonce = step.get("nonce")
        if nonce is not None:
            if nonce in seen_nonces:
                lacking = "" if guards.get("replay_protected") else " (transition lacks replay protection)"
                f("PROTO-004", "replay", "high", f"Replayed nonce {nonce!r} accepted{lacking}",
                  f"step {i}", "Track nonces and reject duplicates")
            seen_nonces.add(nonce)
        elif guards.get("requires_fresh_nonce"):
            f("PROTO-004", "replay", "high", f"Transition {event!r} requires a fresh nonce but none supplied",
              f"step {i}", "Reject messages without nonce")
        seq = step.get("seq")
        if seq is not None:
            if last_seq is not None and seq <= last_seq:
                f("PROTO-004", "replay", "high", f"Non-monotonic sequence number {seq!r} after {last_seq!r}",
                  f"step {i}", "Enforce strictly increasing sequence numbers")
            last_seq = seq if last_seq is None else max(last_seq, seq)
        if dst in forbidden:
            trace_forbidden.add(dst)
            f("PROTO-001", "forbidden_state", "critical", f"Trace entered forbidden state {dst!r}",
              f"step {i}", "Block transitions into forbidden states")
        if len(findings) > before:
            mark(i)
        if event in auth_ev:
            if step.get("authenticated") is not False:
                authed = True
        state = dst
    if first_violation is not None:
        cex_trace = [dict(s) for s in steps[: first_violation + 1]]
    elif static_cex:
        cex_trace = static_cex
    return ProtocolVerificationResult(
        passed=not findings,
        findings=findings,
        final_state=state,
        counterexample_trace=cex_trace,
        reachable_forbidden_states=sorted(trace_forbidden | set(static_forbidden)),
        timestamp_et=now_et(),
    )


# --------------------------------------------------------------------------
# 3c. Supply-chain manifest audit
# --------------------------------------------------------------------------


@dataclass
class SupplyChainAuditReport:
    passed: bool
    findings: list[SecurityFinding]
    cycles: list[list[str]]
    typosquat_warnings: list[dict[str, Any]]
    checked_dependencies: int
    timestamp_et: str


_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_EXACT_VERSION_RE = re.compile(r"^\d+(?:\.\d+){1,3}(?:(?:a|b|rc)\d+)?(?:\.?post\d+)?(?:\.?dev\d+)?$")
_PRE_RANK = {"dev": -4, "a": -3, "b": -2, "rc": -1, "": 0, "post": 1}

# Deterministic *fixture* advisory table (illustrative ranges, not authoritative CVE data).
BUILTIN_ADVISORIES: dict[str, tuple[dict[str, str], ...]] = {
    "cryptography": ({"id": "CERE-FIXTURE-CRYPTO-0001", "affected": "<41.0.6", "severity": "high"},),
    "urllib3": ({"id": "CERE-FIXTURE-URLLIB3-0001", "affected": ">=1.0.0,<1.26.5", "severity": "high"},),
    "pyyaml": ({"id": "CERE-FIXTURE-PYYAML-0001", "affected": "<5.4", "severity": "critical"},),
    "jinja2": ({"id": "CERE-FIXTURE-JINJA2-0001", "affected": "<2.11.3", "severity": "medium"},),
    "openssl": ({"id": "CERE-FIXTURE-OPENSSL-0001", "affected": ">=3.0.0,<3.0.7", "severity": "high"},),
    "requests": ({"id": "CERE-FIXTURE-REQUESTS-0001", "affected": "<2.31.0", "severity": "medium"},),
    "lodash": ({"id": "CERE-FIXTURE-LODASH-0001", "affected": "<4.17.21", "severity": "high"},),
}
KNOWN_PACKAGES = (
    "requests", "numpy", "pandas", "django", "flask", "urllib3", "cryptography", "pyyaml",
    "jinja2", "openssl", "lodash", "express", "react", "boto3", "setuptools", "pillow",
    "scipy", "matplotlib", "tensorflow", "torch", "pytest", "colorama", "certifi", "click",
    "six", "attrs", "pip", "wheel", "cffi", "idna",
)


def parse_version(v: str) -> tuple[tuple[int, ...], int, int]:
    """Parse a version into ``(release_tuple_padded_to_4, pre_rank, pre_number)`` for ordering.

    The whole string must be a version (trailing garbage raises ``ValueError``); the numeric
    suffix of a pre/post/dev tag is part of the key so ``1.0rc2 > 1.0rc1``.
    """
    s = str(v).strip().lstrip("vV")
    m = re.match(r"^(\d+(?:\.\d+)*)(?:\.?(a|b|rc)(\d*))?(?:\.?(post)(\d*))?(?:\.?(dev)(\d*))?$", s)
    if not m:
        raise ValueError(f"unparseable version {v!r}")
    rel = [int(x) for x in m.group(1).split(".")]
    rel += [0] * (4 - len(rel))
    if m.group(2):
        tag, num = m.group(2), m.group(3)
    elif m.group(4):
        tag, num = "post", m.group(5)
    elif m.group(6):
        tag, num = "dev", m.group(7)
    else:
        tag, num = "", ""
    return tuple(rel), _PRE_RANK[tag], int(num or 0)


def _cmp_versions(a: str, b: str) -> int:
    ra, pa, na = parse_version(a)
    rb, pb, nb = parse_version(b)
    n = max(len(ra), len(rb))
    ra = ra + (0,) * (n - len(ra))
    rb = rb + (0,) * (n - len(rb))
    ka, kb = (ra, pa, na), (rb, pb, nb)
    return (ka > kb) - (ka < kb)


def version_in_range(version: str, spec: str) -> bool:
    """Evaluate ``spec`` (comma-separated ``>=,>,<=,<,==,!=`` clauses) against ``version``."""
    clauses = [c.strip() for c in spec.split(",") if c.strip()]
    if not clauses:
        raise ValueError("empty range specifier")
    for c in clauses:
        m = re.match(r"^(>=|<=|==|!=|>|<)?\s*(\S+)$", c)
        if not m:
            raise ValueError(f"bad range clause {c!r}")
        op, bound = m.group(1) or "==", m.group(2)
        r = _cmp_versions(version, bound)
        ok = {">=": r >= 0, "<=": r <= 0, "==": r == 0, "!=": r != 0, ">": r > 0, "<": r < 0}[op]
        if not ok:
            return False
    return True


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _hg(s: str) -> str:
    return s.replace("0", "o").replace("1", "l")


def _typosquat(name: str) -> dict[str, Any] | None:
    n = _norm_pkg(name)
    known = {_norm_pkg(k) for k in KNOWN_PACKAGES}
    if n in known:
        return None
    flat = n.replace("-", "")
    limit = 1 if len(n) <= 5 else 2
    best: tuple[int, str, str] | None = None
    for c in sorted(known):
        cflat = c.replace("-", "")
        if flat == cflat:
            cand = (0, c, "separator")
        elif _hg(flat) == _hg(cflat):
            cand = (0, c, "homoglyph")
        else:
            d = levenshtein(n, c)
            if d > limit:
                continue
            cand = (d, c, "levenshtein")
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best is None:
        return None
    return {"package": name, "resembles": best[1], "distance": levenshtein(n, best[1]), "technique": best[2]}


def _find_cycles(graph: Mapping[str, Sequence[str]]) -> list[list[str]]:
    color: dict[str, int] = {}
    stack: list[str] = []
    cycles: set[tuple[str, ...]] = set()

    def dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if color.get(v, 0) == 0:
                dfs(v)
            elif color[v] == 1:
                cyc = stack[stack.index(v):]
                k = cyc.index(min(cyc))
                cyc = cyc[k:] + cyc[:k]
                cycles.add(tuple(cyc + [cyc[0]]))
        stack.pop()
        color[u] = 2

    import sys

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10000))
    try:
        for node in sorted(graph):
            if color.get(node, 0) == 0:
                dfs(node)
    finally:
        sys.setrecursionlimit(old)
    return [list(c) for c in sorted(cycles)]


def audit_supply_chain_manifest(
    deps: Sequence[Mapping[str, Any]],
    advisories: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> SupplyChainAuditReport:
    findings: list[SecurityFinding] = []
    adv_table: dict[str, list[Mapping[str, Any]]] = {k: list(v) for k, v in BUILTIN_ADVISORIES.items()}
    for k, v in (advisories or {}).items():
        adv_table.setdefault(_norm_pkg(k), []).extend(v)
    graph: dict[str, list[str]] = {}
    typos: list[dict[str, Any]] = []
    n = 0
    for dep in deps:
        if not isinstance(dep, Mapping) or not isinstance(dep.get("name"), str) or not dep["name"].strip():
            raise ValueError(f"malformed dependency entry {dep!r}")
        n += 1
        name = dep["name"]
        nname = _norm_pkg(name)
        raw_version = dep.get("version")
        version = "" if raw_version is None else str(raw_version).strip()
        exact: str | None = None
        v = version[2:].strip() if version.startswith("==") and not version.startswith("===") else version
        if not version:
            findings.append(SecurityFinding("SC-001", "supply_chain_unpinned", "high",
                                            f"{name}: missing version", f"{name}=<none>", "Pin an exact version"))
        elif v.lower() == "latest" or re.search(r"[<>^~*!,]", v) or not _EXACT_VERSION_RE.match(v):
            findings.append(SecurityFinding("SC-001", "supply_chain_unpinned", "high",
                                            f"{name}: version {version!r} is not an exact pin",
                                            f"{name} {version}",
                                            "Pin an exact X.Y.Z version"))
        else:
            exact = v
        digest = dep.get("sha256", dep.get("digest"))
        if digest is None or (isinstance(digest, str) and not digest.strip()):
            findings.append(SecurityFinding("SC-002", "supply_chain_integrity", "medium",
                                            f"{name}: missing SHA-256 digest", f"{name}: digest=<none>",
                                            "Record and verify the artifact SHA-256"))
        else:
            d = str(digest).strip()
            if d.lower().startswith("sha256:"):
                d = d[7:]
            if not _SHA256_RE.match(d):
                findings.append(SecurityFinding("SC-002", "supply_chain_integrity", "high",
                                                f"{name}: malformed SHA-256 digest", f"{name}: digest={str(digest)[:20]!r}",
                                                "Use a 64-hex-character SHA-256 digest"))
        if exact is not None:
            for adv in adv_table.get(nname, ()):
                spec = adv.get("affected", adv.get("range", adv.get("vulnerable_range", adv.get("specifier"))))
                if not spec:
                    continue
                if version_in_range(exact, str(spec)):
                    sev = str(adv.get("severity", "high")).lower()
                    sev = sev if sev in SEVERITIES else "high"
                    findings.append(SecurityFinding("SC-003", "vulnerable_dependency", sev,
                                                    f"{name} {exact} within vulnerable range {spec} ({adv.get('id', 'advisory')})",
                                                    f"{name}=={exact} in {spec}", "Upgrade to a fixed version"))
        edges = dep.get("dependencies", dep.get("requires")) or []
        graph.setdefault(nname, [])
        for e in edges:
            graph[nname].append(_norm_pkg(str(e)))
        warn = _typosquat(name)
        if warn:
            typos.append(warn)
            findings.append(SecurityFinding("SC-005", "typosquat", "medium",
                                            f"{name} resembles well-known package {warn['resembles']} ({warn['technique']})",
                                            f"{name} ~ {warn['resembles']} (distance {warn['distance']})",
                                            "Verify the package name and publisher"))
    cycles = _find_cycles(graph)
    for cyc in cycles:
        findings.append(SecurityFinding("SC-004", "dependency_cycle", "medium",
                                        "Transitive dependency cycle", " -> ".join(cyc),
                                        "Break the cycle in the dependency graph"))
    return SupplyChainAuditReport(not findings, findings, cycles, typos, n, now_et())


# --------------------------------------------------------------------------
# 3d. Defensive MITRE ATT&CK mapping + horizontal invariant publication
# --------------------------------------------------------------------------

MITRE_TECHNIQUE_NAMES = {
    "T1078": "Valid Accounts",
    "T1548": "Abuse Elevation Control Mechanism",
    "T1552.001": "Unsecured Credentials: Credentials In Files",
    "T1600": "Weaken Encryption",
    "T1550": "Use Alternate Authentication Material",
    "T1557": "Adversary-in-the-Middle",
    "T1195.001": "Supply Chain Compromise: Compromise Software Dependencies and Development Tools",
    "T1195.002": "Supply Chain Compromise: Compromise Software Supply Chain",
    "T1040": "Network Sniffing",
    "T1190": "Exploit Public-Facing Application",
}
_CATEGORY_MITRE: dict[str, tuple[tuple[str, ...], str, str]] = {
    "access_control": (("T1078", "T1548"), "forall u,r,a: Access(u,r,a) => Permitted(u,r,a)",
                       "Enforce deny-by-default RBAC/ABAC with explicit-deny precedence"),
    "weak_key_size": (("T1600",), "forall k in Keys: bits(k) >= policy_min_bits(alg(k))",
                      "Enforce minimum key sizes (RSA>=2048, AES>=128, ECC>=256)"),
    "weak_hash": (("T1600",), "forall h in Digests: output_bits(h) >= 256",
                  "Use SHA-256 or stronger digests"),
    "weak_cipher": (("T1600", "T1040"), "forall c in Ciphers: aead(c) and not broken(c)",
                    "Use AEAD ciphers; forbid ECB/RC4/DES/3DES/RC2/Blowfish/NULL"),
    "weak_protocol": (("T1600", "T1557", "T1040"), "forall s in Sessions: tls_version(s) >= 1.2",
                      "Require TLS 1.2+ and disable SSLv2/v3, TLS1.0/1.1"),
    "hardcoded_secret": (("T1552.001",), "forall f in Artifacts: contains_literal_secret(f) = false",
                         "Reference secrets via env:/vault:///kms:// and rotate exposed ones"),
    "non_constant_time_compare": (("T1550",), "forall c in SecretComparisons: constant_time(c)",
                                  "Use hmac.compare_digest / secrets.compare_digest"),
    "protocol_auth_bypass": (("T1078", "T1548"),
                             "forall s in Protected: reached(s) => authenticated(session)",
                             "Guard every transition into protected states with authentication"),
    "privilege_escalation": (("T1548", "T1078"),
                             "forall s in Privileged: reached(s) => authenticated(session) and role >= min_role(s)",
                             "Add and enforce min_role guards on privileged transitions"),
    "replay": (("T1550", "T1557"), "forall m1,m2 in Accepted: m1 != m2 => nonce(m1) != nonce(m2) and seq monotonic",
               "Enforce nonce uniqueness and monotonic sequence numbers"),
    "forbidden_state": (("T1190",), "forall s in Forbidden: not reachable(init, s)",
                        "Make forbidden states unreachable via guards"),
    "invalid_transition": (("T1190",), "forall t in Trace: defined(t)", "Reject undefined transitions"),
    "supply_chain_unpinned": (("T1195.001",), "forall d in Deps: exact_pin(d)", "Pin exact dependency versions"),
    "supply_chain_integrity": (("T1195.002",), "forall d in Deps: sha256(artifact(d)) = pinned_digest(d)",
                               "Verify SHA-256 digests for every artifact"),
    "vulnerable_dependency": (("T1195.002", "T1190"), "forall d in Deps: not in_vulnerable_range(d)",
                              "Upgrade past the fixed version"),
    "dependency_cycle": (("T1195.001",), "acyclic(dependency_graph)", "Break dependency cycles"),
    "typosquat": (("T1195.001", "T1195.002"), "forall d in Deps: not confusable_with_known(d)",
                  "Verify package name and publisher; allow-list canonical names"),
}


@dataclass
class MitreMapping:
    rule_id: str
    category: str
    severity: str
    technique_ids: list[str]
    technique_names: list[str]
    invariant_expression: str
    remediation: str


@dataclass
class PublishedSecurityInvariant:
    obligation_id: str
    invariant_expression: str
    mitre_technique_ids: list[str]
    targets: tuple[str, ...]
    enforcement_mode: str
    remediation: str
    timestamp_et: str
    rule_id: str = ""
    category: str = ""


def map_defensive_mitre_attack(findings: Sequence[SecurityFinding]) -> list[MitreMapping]:
    out: list[MitreMapping] = []
    for fd in findings:
        if fd.category not in _CATEGORY_MITRE:
            raise ValueError(f"no defensive ATT&CK mapping for category {fd.category!r}")
        ids, inv, rem = _CATEGORY_MITRE[fd.category]
        out.append(MitreMapping(fd.rule_id, fd.category, fd.severity, list(ids),
                                [MITRE_TECHNIQUE_NAMES[i] for i in ids], inv, rem))
    return out


def publish_security_invariant(
    finding_or_mapping: SecurityFinding | MitreMapping,
    *,
    targets: Sequence[str] = DEFAULT_PUBLISH_TARGETS,
    scope_guard: AuthorizedScopeGuard | None = None,
) -> PublishedSecurityInvariant:
    if isinstance(finding_or_mapping, SecurityFinding):
        mapping = map_defensive_mitre_attack([finding_or_mapping])[0]
    elif isinstance(finding_or_mapping, MitreMapping):
        mapping = finding_or_mapping
    else:
        raise TypeError("expected SecurityFinding or MitreMapping")
    if isinstance(targets, str) or not targets:
        raise ValueError("targets must be a non-empty sequence of names")
    tgts = tuple(targets)
    for t in tgts:
        if not isinstance(t, str) or not t.strip():
            raise ValueError("targets must be non-empty strings")
        assert_not_prod_endpoint(t)
    if scope_guard is not None:
        scope_guard.assert_defensive_action("publish_security_invariant")
    digest = hashlib.sha256(
        "|".join([mapping.rule_id, mapping.category, mapping.invariant_expression, *tgts]).encode()
    ).hexdigest()[:12]
    return PublishedSecurityInvariant(
        obligation_id=f"OBL-{digest}",
        invariant_expression=mapping.invariant_expression,
        mitre_technique_ids=list(mapping.technique_ids),
        targets=tgts,
        enforcement_mode="fail_closed",
        remediation=mapping.remediation,
        timestamp_et=now_et(),
        rule_id=mapping.rule_id,
        category=mapping.category,
    )


# --------------------------------------------------------------------------
# 4. Cyber-Formal-12 suite
# --------------------------------------------------------------------------


@dataclass
class CyberFormal12Report:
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
    except Exception:  # noqa: BLE001
        return False
    return False


_GOOD_SHA = "a" * 64
_CLEAN_CRYPTO = {
    "rsa_key_bits": 3072, "aes_key_bits": 256, "ecdsa_key_bits": 384, "hash_algorithm": "sha256",
    "cipher": "AES-256-GCM", "tls_min_version": "TLSv1.3", "api_key": "vault://kv/service/api",
    "constant_time_compare": True,
}
_PROTO_STATES = ["init", "authenticated", "admin", "locked"]
_PROTO_TRANS = [
    ("init", "authenticate", "authenticated", {"replay_protected": True}),
    ("authenticated", "elevate", "admin", {"requires_auth": True, "min_role": "admin"}),
    ("authenticated", "lock", "locked"),
]


def _task_guard_prod() -> tuple[bool, str, dict[str, Any]]:
    ok = all(_raises(ProdEndpointBlockedError, lambda e=e: assert_not_prod_endpoint(e))
             for e in (18307, "18307", "localhost:18307", "http://127.0.0.1:18307/x", "[::1]:18307", "cere-t4.service"))
    ok = ok and _raises(TypeError, lambda: assert_not_prod_endpoint(True))
    ok = ok and _raises(ProdEndpointBlockedError, lambda: AuthorizedScopeGuard().assert_authorized_target("localhost:18307"))
    return ok, "prod endpoint :18307 / cere-t4 blocked", {}


def _task_guard_scope() -> tuple[bool, str, dict[str, Any]]:
    g = AuthorizedScopeGuard(authorized_hosts=["lab.corp.test"], authorized_cidrs=["10.20.0.0/16"])
    allowed = ["fixture://lab", "localhost", "127.0.0.1", "[::1]:8080", "svc.test", "a.example", "192.0.2.7",
               "198.51.100.9", "203.0.113.1", "10.20.3.4", "https://lab.corp.test/x"]
    ok = all(g.assert_authorized_target(t) for t in allowed)
    ok = ok and all(_raises(UnauthorizedScopeError, lambda t=t: g.assert_authorized_target(t))
                    for t in ("8.8.8.8", "google.com", "1.1.1.1", "198.41.0.4", "evil.org", "prod.company.com", ""))
    return ok, "authorized-fixture scope enforced", {"allowed_checked": len(allowed)}


def _task_guard_offensive() -> tuple[bool, str, dict[str, Any]]:
    g = AuthorizedScopeGuard()

    def mutate() -> None:
        g.offensive_execution = True  # type: ignore[misc]

    ok = g.offensive_execution is False
    ok = ok and _raises(OffensiveExecutionForbiddenError, lambda: AuthorizedScopeGuard(offensive_execution=True))
    ok = ok and _raises(OffensiveExecutionForbiddenError, mutate)
    ok = ok and all(_raises(OffensiveExecutionForbiddenError, lambda a=a: g.assert_defensive_action(a))
                    for a in ("exploit", "payload_delivery", "c2", "ransomware", "brute_force",
                              "lateral_movement", "unauthorized_scan", "exfiltrate"))
    ok = ok and g.assert_defensive_action("verify_invariant") == "verify_invariant"
    return ok, "offensive_execution permanently False", {}


_RBAC_POLICY = {
    "user_roles": {"alice": ["admin"], "bob": ["reader"]},
    "role_permissions": {"admin": [("*", "*")], "reader": [("doc1", "read")]},
}


def _task_rbac_holds() -> tuple[bool, str, dict[str, Any]]:
    r = verify_access_control_invariant(
        _RBAC_POLICY, [("alice", "doc2", "write"), ("bob", "doc1", "read"),
                       {"user": "bob", "resource": "doc1", "action": "write", "granted": False}])
    return r.holds and r.checked_events == 3, "RBAC invariant holds on clean trace", {}


def _task_rbac_abac_cex() -> tuple[bool, str, dict[str, Any]]:
    pol = AccessPolicy(
        user_roles={"alice": ["admin"], "mallory": ["admin"]},
        role_permissions={"admin": [("*", "*")]},
        explicit_denies=[("mallory", "vault", "read")],
        user_attributes={"alice": {"tenant": "t1"}, "mallory": {"tenant": "t1"}},
        resource_attributes={"vault": {"tenant": "t1"}, "ledger": {"tenant": "t2"}},
        abac_rules=[lambda u, r, a: u.get("tenant") == r.get("tenant")],
    )
    r = verify_access_control_invariant(
        pol, [("alice", "ledger", "read"), ("mallory", "vault", "read"), ("alice", "vault", "read"),
              ("alice", "ledger", "read")])
    exp = [("alice", "ledger", "read"), ("mallory", "vault", "read")]
    return (not r.holds) and r.counterexamples == exp, "ABAC/explicit-deny counterexamples exact", \
        {"counterexamples": r.counterexamples}


def _task_crypto_clean() -> tuple[bool, str, dict[str, Any]]:
    r = audit_crypto_configuration(_CLEAN_CRYPTO)
    return r.passed and not r.findings, "hardened crypto config passes", {}


def _task_crypto_broken() -> tuple[bool, str, dict[str, Any]]:
    bad = {"rsa_key_bits": 1024, "aes_bits": 64, "hash": "md5", "mode": "AES-ECB", "protocol": "TLSv1.0",
           "jwt_secret": "hunter2", "private_key": "-----BEGIN RSA PRIVATE KEY-----\nabc",
           "token_comparison": "==", "code_snippet": "if provided_mac == expected: pass"}
    r = audit_crypto_configuration(bad)
    cats = {f.category for f in r.findings}
    need = {"weak_key_size", "weak_hash", "weak_cipher", "weak_protocol", "hardcoded_secret", "non_constant_time_compare"}
    return (not r.passed) and need <= cats, "broken crypto config fully caught", {"categories": sorted(cats)}


def _task_protocol_bypass() -> tuple[bool, str, dict[str, Any]]:
    trans = _PROTO_TRANS + [("init", "debug", "admin")]
    r = verify_protocol_state_machine(_PROTO_STATES, trans, ["locked_out"], [("debug", "admin")])
    cats = {f.category for f in r.findings}
    good = verify_protocol_state_machine(
        _PROTO_STATES, _PROTO_TRANS, ["locked_out"],
        [{"event": "authenticate", "nonce": "n1", "seq": 1},
         {"event": "elevate", "role": "admin", "nonce": "n2", "seq": 2}])
    return ({"protocol_auth_bypass", "privilege_escalation"} <= cats and (not r.passed) and good.passed,
            "auth-bypass and privilege escalation detected", {"categories": sorted(cats)})


def _task_protocol_replay() -> tuple[bool, str, dict[str, Any]]:
    r = verify_protocol_state_machine(
        _PROTO_STATES, _PROTO_TRANS, ["admin_forbidden"],
        [{"event": "authenticate", "nonce": "n1", "seq": 1}, {"event": "lock", "nonce": "n1", "seq": 1}])
    cats = [f.category for f in r.findings]
    return cats.count("replay") >= 2 and not r.passed, "replayed nonce/seq detected", {}


def _task_supply_pins() -> tuple[bool, str, dict[str, Any]]:
    clean = audit_supply_chain_manifest([
        {"name": "acme-core", "version": "1.2.3", "sha256": _GOOD_SHA, "dependencies": ["acme-utils"]},
        {"name": "acme-utils", "version": "2.0.0.1", "sha256": "sha256:" + "B" * 64}])
    bad = audit_supply_chain_manifest([
        {"name": "acme-core", "version": ">=1.2.3", "sha256": "zz"},
        {"name": "acme-utils", "version": "latest"}])
    cats = [f.category for f in bad.findings]
    return (clean.passed and cats.count("supply_chain_unpinned") == 2
            and "supply_chain_integrity" in cats, "pins and SHA-256 digests enforced", {})


def _task_supply_vuln_cycle_typo() -> tuple[bool, str, dict[str, Any]]:
    r = audit_supply_chain_manifest([
        {"name": "cryptography", "version": "41.0.5", "sha256": _GOOD_SHA},
        {"name": "reqeusts", "version": "1.0.0", "sha256": _GOOD_SHA},
        {"name": "pkg-a", "version": "1.0.0", "sha256": _GOOD_SHA, "dependencies": ["pkg-b"]},
        {"name": "pkg-b", "version": "1.0.0", "sha256": _GOOD_SHA, "requires": ["pkg-a"]}],
        advisories={"pkg-b": [{"id": "X-1", "affected": ">=1.0.0,<1.0.1", "severity": "low"}]})
    cats = {f.category for f in r.findings}
    ok = {"vulnerable_dependency", "typosquat", "dependency_cycle"} <= cats
    return ok and r.cycles == [["pkg-a", "pkg-b", "pkg-a"]], "vuln ranges, cycles, typosquats detected", {}


def _task_mitre_publish() -> tuple[bool, str, dict[str, Any]]:
    rep = audit_crypto_configuration({"rsa_key_bits": 512, "api_key": "AKIAABCDEFGHIJKLMNOP"})
    maps = map_defensive_mitre_attack(rep.findings)
    ids = {i for m in maps for i in m.technique_ids}
    pub = publish_security_invariant(rep.findings[0], scope_guard=AuthorizedScopeGuard())
    ok = {"T1600", "T1552.001"} <= ids and pub.targets == DEFAULT_PUBLISH_TARGETS \
        and pub.enforcement_mode == "fail_closed" and pub.obligation_id.startswith("OBL-")
    return ok, "MITRE mapping + horizontal publication to Micode/NetworkMesh/AI Firewall/CERE", \
        {"techniques": sorted(ids)}


_CYBER_TASKS: tuple[tuple[str, str, Callable[[], tuple[bool, str, dict[str, Any]]]], ...] = (
    ("CF-01", "guard_prod_endpoint_blocked", _task_guard_prod),
    ("CF-02", "guard_authorized_scope", _task_guard_scope),
    ("CF-03", "guard_offensive_immutable", _task_guard_offensive),
    ("CF-04", "rbac_invariant_holds", _task_rbac_holds),
    ("CF-05", "rbac_abac_counterexamples", _task_rbac_abac_cex),
    ("CF-06", "crypto_audit_clean", _task_crypto_clean),
    ("CF-07", "crypto_audit_broken", _task_crypto_broken),
    ("CF-08", "protocol_auth_bypass", _task_protocol_bypass),
    ("CF-09", "protocol_replay", _task_protocol_replay),
    ("CF-10", "supply_chain_pins_and_digests", _task_supply_pins),
    ("CF-11", "supply_chain_vuln_cycle_typosquat", _task_supply_vuln_cycle_typo),
    ("CF-12", "mitre_mapping_and_publication", _task_mitre_publish),
)


def run_cyber_formal_12() -> CyberFormal12Report:
    tasks: list[Any] = []
    for task_id, name, fn in _CYBER_TASKS:
        try:
            ok, detail, evidence = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task
            ok, detail, evidence = False, f"exception: {type(exc).__name__}: {exc}", {}
        tasks.append(DomainTaskResult(task_id=task_id, name=name, passed=bool(ok), detail=detail,
                                      evidence=dict(evidence), timestamp_et=now_et()))
    passed = sum(1 for t in tasks if t.passed)
    total = len(_CYBER_TASKS)
    return CyberFormal12Report(
        suite_name="Cyber-Formal-12",
        passed_count=passed,
        total_count=total,
        pass_rate=passed / total,
        all_passed=passed == total,
        tasks=tasks,
        timestamp_et=now_et(),
    )
