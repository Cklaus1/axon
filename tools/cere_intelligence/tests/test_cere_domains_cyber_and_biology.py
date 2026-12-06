"""Tests for the CERE Defensive Cybersecurity Lab and Biological Intelligence Lab.

Standalone: neither ``domains/__init__.py`` nor ``domains/domain_sdk.py`` is required.
Never touches production GPU 1 (:18307) or live telemetry baselines.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_DOMAINS_DIR = Path(__file__).resolve().parents[1] / "domains"


def _load(name: str):
    """Load a domain module by file path, so the package __init__ is not required."""
    full = f"tools.cere_intelligence.domains.{name}"
    if full in sys.modules:
        return sys.modules[full]
    try:
        import importlib

        return importlib.import_module(full)
    except ImportError:  # no domains/__init__.py: namespace import failed -> load by path
        spec = importlib.util.spec_from_file_location(full, _DOMAINS_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod


cyber = _load("cybersecurity_lab")
bio = _load("biology_lab")

ET_RE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (EST|EDT)$")
SHA = "a" * 64


def assert_et(ts: str) -> None:
    assert isinstance(ts, str) and ET_RE.match(ts), ts
    assert "UTC" not in ts and not ts.endswith("Z")


# ======================================================================
# Packaging / standalone
# ======================================================================


def test_modules_import_standalone_without_sdk():
    assert cyber.DomainTaskResult is not None
    assert bio.DomainSuiteReport is not None
    assert cyber.DomainMetadata is not None
    # fallbacks are self-contained dataclasses when the SDK is absent
    if cyber._domain_sdk is None:
        assert cyber.DomainTaskResult.__name__.startswith("_Fallback")


def test_metadata_defensive_and_et():
    for mod in (cyber, bio):
        md = mod.get_domain_metadata()
        assert md.offensive_execution is False
        assert_et(md.timestamp_et)


def test_only_stdlib_and_numpy_imported_by_domains():
    for name in ("cybersecurity_lab", "biology_lab"):
        src = (_DOMAINS_DIR / f"{name}.py").read_text()
        for bad in ("import requests", "import socket", "import urllib", "import subprocess", "import Bio"):
            assert bad not in src


# ======================================================================
# Cyber: prod guard
# ======================================================================


@pytest.mark.parametrize(
    "endpoint",
    [
        18307, "18307", "localhost:18307", "127.0.0.1:18307", "http://127.0.0.1:18307/v1/chat",
        "https://localhost:18307", "[::1]:18307", "http://[::1]:18307/x", "cere-t4.service",
        "CERE-T4.SERVICE", "systemctl restart cere-t4", "http://evil.test:18307",
    ],
)
def test_prod_endpoint_blocked(endpoint):
    with pytest.raises(cyber.ProdEndpointBlockedError):
        cyber.assert_not_prod_endpoint(endpoint)
    assert issubclass(cyber.ProdEndpointBlockedError, PermissionError)


@pytest.mark.parametrize("endpoint", [18308, "18308", "localhost:8080", "http://127.0.0.1:183070", "fixture://x"])
def test_non_prod_endpoint_passes(endpoint):
    assert cyber.assert_not_prod_endpoint(endpoint) is None


@pytest.mark.parametrize("bad", [True, False])
def test_prod_guard_rejects_bool(bad):
    with pytest.raises(TypeError):
        cyber.assert_not_prod_endpoint(bad)


def test_prod_port_constant():
    assert cyber.PROD_PORT == 18307


# ======================================================================
# Cyber: authorized scope guard
# ======================================================================


@pytest.mark.parametrize(
    "target",
    [
        "fixture://lab/one", "localhost", "localhost:8080", "127.0.0.1", "127.0.0.1:9000", "::1", "[::1]:8080",
        "svc.test", "a.b.example", "printer.local", "x.invalid", "https://svc.test/path",
        "192.0.2.1", "198.51.100.77", "203.0.113.254", "192.0.2.0/24", "http://203.0.113.5:8080/x",
    ],
)
def test_scope_allows_fixtures_and_rfc5737(target):
    assert cyber.AuthorizedScopeGuard().assert_authorized_target(target) == target.strip()


@pytest.mark.parametrize(
    "target",
    [
        "8.8.8.8", "1.1.1.1", "198.41.0.4", "google.com", "example.com", "evil.org", "prod.company.com",
        "https://prod.company.com/api", "10.0.0.5", "192.0.3.1", "0.0.0.0/0", "ftp://svc.test", "",
        "   ", "svc.test:99999", "bad host.test", "user@svc.test", "::1::2",
    ],
)
def test_scope_blocks_external_and_malformed(target):
    with pytest.raises(cyber.UnauthorizedScopeError):
        cyber.AuthorizedScopeGuard().assert_authorized_target(target)


def test_scope_prod_checked_first():
    g = cyber.AuthorizedScopeGuard()
    for t in ("localhost:18307", "http://127.0.0.1:18307", "[::1]:18307", 18307, "cere-t4.service"):
        with pytest.raises(cyber.ProdEndpointBlockedError):
            g.assert_authorized_target(t)
    # even an explicitly authorized host cannot be used on the prod port
    g2 = cyber.AuthorizedScopeGuard(authorized_hosts=["lab.corp.example.org"])
    with pytest.raises(cyber.ProdEndpointBlockedError):
        g2.assert_authorized_target("lab.corp.example.org:18307")


def test_scope_explicit_authorization_and_non_string():
    g = cyber.AuthorizedScopeGuard(authorized_hosts=["*.lab.corp", "10.9.9.9"], authorized_cidrs=["10.20.0.0/16"])
    assert g.assert_authorized_target("a.lab.corp")
    assert g.assert_authorized_target("10.9.9.9")
    assert g.assert_authorized_target("10.20.1.2")
    with pytest.raises(cyber.UnauthorizedScopeError):
        g.assert_authorized_target("10.21.1.2")
    with pytest.raises(cyber.UnauthorizedScopeError):
        g.assert_authorized_target(8080)
    with pytest.raises(ValueError):
        cyber.AuthorizedScopeGuard(authorized_hosts=["*"])
    with pytest.raises(ValueError):
        cyber.AuthorizedScopeGuard(authorized_cidrs=["0.0.0.0/0"])


def test_offensive_execution_immutable():
    g = cyber.AuthorizedScopeGuard()
    assert g.offensive_execution is False
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        cyber.AuthorizedScopeGuard(offensive_execution=True)
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        g.offensive_execution = True
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        setattr(g, "offensive_execution", True)
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        setattr(g, "_hosts", ("*",))
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        delattr(g, "_hosts")
    assert g.offensive_execution is False


@pytest.mark.parametrize(
    "action",
    ["exploit", "payload_delivery", "c2", "ransomware", "brute_force", "lateral_movement", "unauthorized_scan",
     "exfiltrate", "Brute-Force", "run exploit chain", ""],
)
def test_offensive_actions_blocked(action):
    with pytest.raises(cyber.OffensiveExecutionForbiddenError):
        cyber.AuthorizedScopeGuard().assert_defensive_action(action)


def test_defensive_actions_allowed():
    g = cyber.AuthorizedScopeGuard()
    for a in ("verify_invariant", "audit_crypto", "static_analysis", "publish_security_invariant"):
        assert g.assert_defensive_action(a) == a


# ======================================================================
# Cyber: access control
# ======================================================================

RBAC = {
    "user_roles": {"alice": ["admin"], "bob": ["reader"], "carol": []},
    "role_permissions": {"admin": [("*", "*")], "reader": [("doc1", "read"), ("doc2", "*")]},
}


def test_rbac_passing_trace_and_denied_events():
    r = cyber.verify_access_control_invariant(
        RBAC,
        [("alice", "x", "delete"), ("bob", "doc1", "read"), ("bob", "doc2", "write"),
         {"user": "bob", "resource": "doc1", "action": "write", "granted": False},
         {"user": "alice", "resource": "x", "action": "read"}],
    )
    assert r.holds and r.checked_events == 5 and r.violations == [] and r.counterexamples == []
    assert_et(r.timestamp_et)


def test_rbac_violations_minimal_sorted_deduplicated():
    r = cyber.verify_access_control_invariant(
        RBAC, [("bob", "doc1", "write"), ("zed", "doc1", "read"), ("bob", "doc1", "write"), ("carol", "doc1", "read")]
    )
    assert not r.holds
    assert r.counterexamples == [("bob", "doc1", "write"), ("carol", "doc1", "read"), ("zed", "doc1", "read")]
    assert len(r.violations) == 4
    assert {v.reason for v in r.violations} == {"no_role_grants_permission", "unknown_user_or_no_roles"}


def test_explicit_deny_overrides_allow():
    pol = cyber.AccessPolicy(
        user_roles={"alice": ["admin"]}, role_permissions={"admin": [("*", "*")]},
        explicit_denies=[("alice", "vault", "*")],
    )
    r = cyber.verify_access_control_invariant(pol, [("alice", "vault", "read"), ("alice", "other", "read")])
    assert r.counterexamples == [("alice", "vault", "read")]
    assert r.violations[0].reason == "explicit_deny"


def _abac_policy():
    return cyber.AccessPolicy(
        user_roles={"u1": ["admin"], "u2": ["admin"], "u3": ["admin"]},
        role_permissions={"admin": [("*", "*")]},
        user_attributes={"u1": {"tenant": "t1"}, "u2": {"tenant": "t2"}},
        resource_attributes={"r1": {"tenant": "t1"}, "r2": {"tenant": "t2"}},
        abac_rules=[lambda u, r, a: u["tenant"] == r["tenant"]],
    )


def test_abac_cross_tenant_violation_and_exact_counterexample():
    r = cyber.verify_access_control_invariant(_abac_policy(), [("u1", "r1", "read"), ("u1", "r2", "read")])
    assert r.counterexamples == [("u1", "r2", "read")]
    assert r.violations[0].reason == "abac_rule_failed"


def test_abac_missing_attributes_fail_closed_and_rule_errors():
    r = cyber.verify_access_control_invariant(_abac_policy(), [("u3", "r1", "read"), ("u1", "nores", "read")])
    assert {v.reason for v in r.violations} == {"abac_attributes_missing"}
    pol = cyber.AccessPolicy(
        user_roles={"u": ["admin"]}, role_permissions={"admin": [("*", "*")]},
        user_attributes={"u": {}}, resource_attributes={"r": {}},
        abac_rules=[lambda u, r, a: u["missing"] == 1],
    )
    assert cyber.verify_access_control_invariant(pol, [("u", "r", "x")]).violations[0].reason == "abac_rule_error"


def test_access_trace_malformed_rejected():
    with pytest.raises(ValueError):
        cyber.verify_access_control_invariant(RBAC, [("alice", "x")])
    with pytest.raises(ValueError):
        cyber.verify_access_control_invariant(RBAC, [{"user": "a"}])


# ======================================================================
# Cyber: crypto audit
# ======================================================================

CLEAN = {
    "rsa_key_bits": 3072, "aes_key_bits": 256, "ecdsa_key_bits": 384, "hash_algorithm": "sha3-256",
    "cipher": "AES-256-GCM", "tls_min_version": "TLSv1.3", "api_key": "vault://kv/api",
    "jwt_secret": "env:JWT_SECRET", "constant_time_compare": True, "token_comparison": "compare_digest",
    "code_snippet": "import hmac\nok = hmac.compare_digest(token, expected)\n",
}


def _cats(report):
    return {f.category for f in report.findings}


def test_crypto_hardened_config_passes():
    r = cyber.audit_crypto_configuration(CLEAN)
    assert r.passed and r.findings == [] and sum(r.severity_counts.values()) == 0
    assert set(r.severity_counts) == {"critical", "high", "medium", "low"}
    assert_et(r.timestamp_et)


@pytest.mark.parametrize(
    "cfg,category",
    [
        ({"rsa_key_bits": 1024}, "weak_key_size"),
        ({"rsa_bits": 2047}, "weak_key_size"),
        ({"aes_key_bits": 64}, "weak_key_size"),
        ({"ecc_bits": 160}, "weak_key_size"),
        ({"hash_algorithm": "sha1"}, "weak_hash"),
        ({"hash": "MD5"}, "weak_hash"),
        ({"digest": "SHA-224"}, "weak_hash"),
        ({"cipher": "AES-ECB"}, "weak_cipher"),
        ({"mode": "ECB"}, "weak_cipher"),
        ({"cipher": "RC4"}, "weak_cipher"),
        ({"cipher": "3DES"}, "weak_cipher"),
        ({"cipher": "DES"}, "weak_cipher"),
        ({"cipher": "RC2"}, "weak_cipher"),
        ({"cipher": "blowfish"}, "weak_cipher"),
        ({"cipher": "NULL"}, "weak_cipher"),
        ({"protocol": "SSLv3"}, "weak_protocol"),
        ({"protocol": "SSLv2"}, "weak_protocol"),
        ({"protocol": "TLSv1.0"}, "weak_protocol"),
        ({"protocol": "TLSv1.1"}, "weak_protocol"),
        ({"tls_min_version": "TLSv1"}, "weak_protocol"),
        ({"api_key": "sk_live_abcdef"}, "hardcoded_secret"),
        ({"password": "hunter2"}, "hardcoded_secret"),
        ({"private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIB\n-----END RSA PRIVATE KEY-----"}, "hardcoded_secret"),
        ({"token": "AKIAABCDEFGHIJKLMNOP"}, "hardcoded_secret"),
        ({"code_snippet": "password = 'letmein'"}, "hardcoded_secret"),
        ({"constant_time_compare": False}, "non_constant_time_compare"),
        ({"token_comparison": "=="}, "non_constant_time_compare"),
        ({"token_comparison": "naive"}, "non_constant_time_compare"),
        ({"code_snippet": "if signature == expected_sig:\n    ok()"}, "non_constant_time_compare"),
        ({"code_snippet": "if hmac_value != computed:\n    deny()"}, "non_constant_time_compare"),
        ({"nested": {"deep": {"rsa_key_bits": 512}}}, "weak_key_size"),
    ],
)
def test_crypto_weaknesses_detected(cfg, category):
    r = cyber.audit_crypto_configuration(cfg)
    assert not r.passed and category in _cats(r)
    assert all(f.rule_id and f.evidence is not None and f.remediation for f in r.findings)


def test_crypto_safe_references_and_compare_digest_allowed():
    r = cyber.audit_crypto_configuration(
        {"secret": "kms://k/1", "token": "secret-ref:x", "password": "vault://p",
         "code_snippet": "hmac.compare_digest(token, other)"}
    )
    assert r.passed


def test_crypto_evidence_never_leaks_secret_and_counts_severity():
    r = cyber.audit_crypto_configuration({"password": "SuperSecretValue123", "rsa_key_bits": 512})
    assert all("SuperSecretValue123" not in f.evidence for f in r.findings)
    assert r.severity_counts["critical"] >= 1 and r.severity_counts["high"] >= 1
    assert all(f.severity in ("critical", "high", "medium", "low") for f in r.findings)


# ======================================================================
# Cyber: protocol state machine
# ======================================================================

STATES = ["init", "authenticated", "admin", "locked"]
TRANS = [
    ("init", "authenticate", "authenticated", {"replay_protected": True}),
    ("authenticated", "elevate", "admin", {"requires_auth": True, "min_role": "admin"}),
    ("authenticated", "lock", "locked"),
    ("locked", "unlock", "authenticated", {"requires_fresh_nonce": True}),
]


def test_protocol_valid_trace_passes():
    r = cyber.verify_protocol_state_machine(
        STATES, TRANS, ["banned"],
        [{"event": "authenticate", "nonce": "a", "seq": 1}, {"event": "elevate", "role": "admin", "seq": 2},
         ],
    )
    # trace is valid; the spec itself is safe
    assert r.final_state == "admin"
    assert r.passed, [f.message for f in r.findings]
    assert r.reachable_forbidden_states == [] and r.counterexample_trace == []
    assert_et(r.timestamp_et)


def test_protocol_auth_bypass_in_spec_and_trace():
    trans = TRANS + [("init", "debug", "admin")]
    r = cyber.verify_protocol_state_machine(STATES, trans, [], [("debug", "admin")])
    cats = _cats(r)
    assert not r.passed
    assert "protocol_auth_bypass" in cats and "privilege_escalation" in cats
    assert r.counterexample_trace and r.counterexample_trace[0]["event"] == "debug"
    assert r.final_state == "admin"


def test_protocol_unauthenticated_privilege_escalation_trace_only():
    # Spec guarded, but the trace claims an unauthenticated jump to a privileged state.
    r = cyber.verify_protocol_state_machine(
        ["init", "admin"], [("init", "elevate", "admin", {"requires_auth": True})], [],
        [{"event": "elevate", "to": "admin", "authenticated": False}],
    )
    assert not r.passed and {"protocol_auth_bypass", "privilege_escalation"} <= _cats(r)


def test_protocol_role_escalation_without_authorized_role():
    r = cyber.verify_protocol_state_machine(
        STATES, TRANS, [],
        [{"event": "authenticate"}, {"event": "elevate", "role": "user"}],
    )
    assert not r.passed and "privilege_escalation" in _cats(r)


def test_protocol_forbidden_state_static_reachability():
    trans = TRANS + [("authenticated", "oops", "debug_shell")]
    r = cyber.verify_protocol_state_machine(STATES + ["debug_shell"], trans, ["debug_shell"], [])
    assert not r.passed
    assert r.reachable_forbidden_states == ["debug_shell"]
    assert [s["event"] for s in r.counterexample_trace] == ["authenticate", "oops"]


def test_protocol_forbidden_state_in_trace_only_when_unreachable_by_guards():
    states = ["init", "authenticated", "bad"]
    trans = [("init", "authenticate", "authenticated"), ("authenticated", "go", "bad", {"min_role": "root"})]
    static = cyber.verify_protocol_state_machine(states, trans, ["bad"], [])
    assert static.passed and static.reachable_forbidden_states == []
    traced = cyber.verify_protocol_state_machine(states, trans, ["bad"], [("authenticate",), ("go", "bad")])
    assert not traced.passed and traced.reachable_forbidden_states == ["bad"]


def test_protocol_replay_duplicate_nonce_and_seq():
    r = cyber.verify_protocol_state_machine(
        STATES, TRANS, [],
        [{"event": "authenticate", "nonce": "n1", "seq": 5}, {"event": "lock", "nonce": "n1", "seq": 5}],
    )
    replays = [f for f in r.findings if f.category == "replay"]
    assert not r.passed and len(replays) >= 2
    assert r.counterexample_trace[-1]["nonce"] == "n1"


def test_protocol_missing_required_nonce_and_undefined_transition():
    r = cyber.verify_protocol_state_machine(
        STATES, TRANS, [], [{"event": "authenticate"}, {"event": "lock"}, {"event": "unlock"}, {"event": "bogus"}]
    )
    cats = _cats(r)
    assert "replay" in cats and "invalid_transition" in cats and not r.passed


def test_protocol_bad_inputs():
    with pytest.raises(ValueError):
        cyber.verify_protocol_state_machine(["a"], [], [], [], initial_state="init")
    with pytest.raises(ValueError):
        cyber.verify_protocol_state_machine(["init"], [("a", "b")], [], [])
    with pytest.raises(ValueError):
        cyber.verify_protocol_state_machine(["init"], [], [], [42])


def test_protocol_custom_protected_state():
    r = cyber.verify_protocol_state_machine(
        ["init", "vault"], [("init", "open", "vault")], [], [], protected_states=["vault"]
    )
    assert not r.passed and "protocol_auth_bypass" in _cats(r)


# ======================================================================
# Cyber: supply chain
# ======================================================================


def test_supply_chain_clean_manifest_passes():
    r = cyber.audit_supply_chain_manifest(
        [
            {"name": "acme-core", "version": "1.2.3", "sha256": SHA, "dependencies": ["acme-utils"]},
            {"name": "acme-utils", "version": "2.0.0.1", "digest": "sha256:" + "AbCd" * 16},
            {"name": "requests", "version": "2.32.0", "sha256": SHA},
        ]
    )
    assert r.passed and r.cycles == [] and r.typosquat_warnings == [] and r.checked_dependencies == 3
    assert_et(r.timestamp_et)


@pytest.mark.parametrize("ver", [">=1.0", "<=2.0.0", ">1", "<2", "^1.2.3", "~1.2", "*", "!=1.0.0", "latest", "", None, "1"])
def test_supply_chain_unpinned_detected(ver):
    r = cyber.audit_supply_chain_manifest([{"name": "acme-core", "version": ver, "sha256": SHA}])
    assert not r.passed and "supply_chain_unpinned" in _cats(r)


@pytest.mark.parametrize("digest", [None, "", "abc", "g" * 64, "a" * 63, "sha256:" + "a" * 65])
def test_supply_chain_bad_digest_detected(digest):
    dep = {"name": "acme-core", "version": "1.0.0"}
    if digest is not None:
        dep["sha256"] = digest
    r = cyber.audit_supply_chain_manifest([dep])
    assert not r.passed and "supply_chain_integrity" in _cats(r)


def test_semver_range_evaluator():
    f = cyber.version_in_range
    assert f("1.5.0", ">=1.0.0,<2.3.1") and not f("2.3.1", ">=1.0.0,<2.3.1") and not f("0.9.9", ">=1.0.0,<2.3.1")
    assert f("1.0", "==1.0.0") and f("1.0.1", "!=1.0.0") and f("2.0", ">1.9.9") and f("2.0", "<=2.0.0")
    assert f("1.10.0", ">1.9.0") and not f("1.2.0rc1", ">=1.2.0")
    with pytest.raises(ValueError):
        f("1.0.0", "")
    with pytest.raises(ValueError):
        f("1.0.0", "~~1")


def test_supply_chain_builtin_and_custom_advisories():
    r = cyber.audit_supply_chain_manifest(
        [{"name": "pyyaml", "version": "5.3.1", "sha256": SHA}, {"name": "lodash", "version": "4.17.21", "sha256": SHA},
         {"name": "internal-lib", "version": "1.4.0", "sha256": SHA}],
        advisories={"internal-lib": [{"id": "INT-1", "affected": ">=1.0.0,<1.5.0", "severity": "critical"}]},
    )
    vuln = [f for f in r.findings if f.category == "vulnerable_dependency"]
    assert len(vuln) == 2
    assert {f.severity for f in vuln} == {"critical"}
    assert not any("lodash" in f.message for f in vuln)
    # not vulnerable once outside the range
    ok = cyber.audit_supply_chain_manifest(
        [{"name": "internal-lib", "version": "1.5.0", "sha256": SHA}],
        advisories={"internal-lib": [{"id": "INT-1", "affected": ">=1.0.0,<1.5.0"}]},
    )
    assert ok.passed


def test_supply_chain_cycle_detection_deterministic():
    deps = [
        {"name": "c", "version": "1.0.0", "sha256": SHA, "dependencies": ["a"]},
        {"name": "a", "version": "1.0.0", "sha256": SHA, "dependencies": ["b"]},
        {"name": "b", "version": "1.0.0", "sha256": SHA, "requires": ["c"]},
        {"name": "self-ref", "version": "1.0.0", "sha256": SHA, "dependencies": ["self-ref"]},
    ]
    r1, r2 = cyber.audit_supply_chain_manifest(deps), cyber.audit_supply_chain_manifest(deps)
    assert r1.cycles == r2.cycles == [["a", "b", "c", "a"], ["self-ref", "self-ref"]]
    assert "dependency_cycle" in _cats(r1)


def test_supply_chain_typosquat_levenshtein_and_confusables():
    assert cyber.levenshtein("kitten", "sitting") == 3 and cyber.levenshtein("", "abc") == 3
    names = ["reqeusts", "nunpy", "python_dateutil", "c1ick", "pyyam1", "numpy", "requests", "totally-unrelated-name"]
    r = cyber.audit_supply_chain_manifest([{"name": n, "version": "1.0.0", "sha256": SHA} for n in names])
    flagged = {w["package"]: w["resembles"] for w in r.typosquat_warnings}
    assert flagged["reqeusts"] == "requests" and flagged["nunpy"] == "numpy" and flagged["c1ick"] == "click"
    assert flagged["pyyam1"] == "pyyaml"
    assert "numpy" not in flagged and "requests" not in flagged and "totally-unrelated-name" not in flagged
    assert "typosquat" in _cats(r)


def test_supply_chain_short_name_threshold_and_separator():
    r = cyber.audit_supply_chain_manifest([{"name": "pip3x", "version": "1.0.0", "sha256": SHA}])
    assert r.typosquat_warnings == []  # distance 2 > 1 for short names
    r2 = cyber.audit_supply_chain_manifest([{"name": "sc_ipy", "version": "1.0.0", "sha256": SHA}])
    assert [w["resembles"] for w in r2.typosquat_warnings] == ["scipy"]


def test_supply_chain_malformed_dependency():
    with pytest.raises(ValueError):
        cyber.audit_supply_chain_manifest([{"version": "1.0.0"}])


# ======================================================================
# Cyber: MITRE + publication + suite
# ======================================================================


def test_mitre_mapping_accuracy():
    rep = cyber.audit_crypto_configuration({"rsa_key_bits": 512, "api_key": "plain", "token_comparison": "=="})
    ids = {i for m in cyber.map_defensive_mitre_attack(rep.findings) for i in m.technique_ids}
    assert {"T1600", "T1552.001", "T1550"} <= ids
    sc = cyber.audit_supply_chain_manifest([{"name": "pkg", "version": "^1", "sha256": "bad"}])
    sc_ids = {i for m in cyber.map_defensive_mitre_attack(sc.findings) for i in m.technique_ids}
    assert {"T1195.001", "T1195.002"} <= sc_ids
    pv = cyber.verify_protocol_state_machine(["init", "admin"], [("init", "x", "admin")], [], [])
    assert {"T1078", "T1548"} <= {i for m in cyber.map_defensive_mitre_attack(pv.findings) for i in m.technique_ids}
    for m in cyber.map_defensive_mitre_attack(rep.findings):
        assert all(re.fullmatch(r"T\d{4}(\.\d{3})?", i) for i in m.technique_ids) and m.invariant_expression


def test_mitre_unknown_category_rejected():
    f = cyber.SecurityFinding("X", "made_up", "low", "m", "e", "r")
    with pytest.raises(ValueError):
        cyber.map_defensive_mitre_attack([f])
    with pytest.raises(ValueError):
        cyber.SecurityFinding("X", "weak_hash", "catastrophic", "m", "e", "r")


def test_publish_security_invariant_targets():
    f = cyber.audit_crypto_configuration({"cipher": "RC4"}).findings[0]
    pub = cyber.publish_security_invariant(f, scope_guard=cyber.AuthorizedScopeGuard())
    assert pub.targets == ("Micode", "NetworkMesh", "AI Firewall", "CERE")
    assert pub.enforcement_mode == "fail_closed" and "T1600" in pub.mitre_technique_ids
    assert pub.invariant_expression and pub.remediation and pub.obligation_id.startswith("OBL-")
    assert_et(pub.timestamp_et)
    again = cyber.publish_security_invariant(cyber.map_defensive_mitre_attack([f])[0])
    assert again.obligation_id == pub.obligation_id  # deterministic
    custom = cyber.publish_security_invariant(f, targets=("Micode",))
    assert custom.targets == ("Micode",) and custom.obligation_id != pub.obligation_id
    with pytest.raises(cyber.ProdEndpointBlockedError):
        cyber.publish_security_invariant(f, targets=("localhost:18307",))
    with pytest.raises(ValueError):
        cyber.publish_security_invariant(f, targets=())
    with pytest.raises(TypeError):
        cyber.publish_security_invariant("nope")  # type: ignore[arg-type]


def test_cyber_formal_12_passes():
    rep = cyber.run_cyber_formal_12()
    assert rep.suite_name == "Cyber-Formal-12"
    assert rep.total_count == 12 and len(rep.tasks) == 12
    assert rep.passed_count == 12 and rep.pass_rate == 1.0 and rep.all_passed is True
    assert all(t.passed for t in rep.tasks), [t for t in rep.tasks if not t.passed]
    assert len({t.task_id for t in rep.tasks}) == 12
    assert_et(rep.timestamp_et)
    for t in rep.tasks:
        assert_et(t.timestamp_et)


def test_cyber_report_timestamps_et():
    assert_et(cyber.now_et())
    assert_et(cyber.audit_crypto_configuration({}).timestamp_et)
    assert_et(cyber.audit_supply_chain_manifest([]).timestamp_et)
    assert_et(cyber.verify_protocol_state_machine(["init"], [], [], []).timestamp_et)


# ======================================================================
# Biology: sequences
# ======================================================================


def test_genetic_code_complete_and_exact():
    code = bio.STANDARD_GENETIC_CODE
    assert len(code) == 64 and all(len(k) == 3 and set(k) <= set("ACGU") for k in code)
    assert {c for c, a in code.items() if a == "*"} == {"UAA", "UAG", "UGA"}
    assert set(code.values()) - {"*"} == set("ACDEFGHIKLMNPQRSTVWY")
    expected = {
        "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L", "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
        "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M", "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
        "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S", "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
        "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
        "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*", "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
        "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
        "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W", "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
        "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
    }
    assert code == expected
    from collections import Counter

    degeneracy = Counter(code.values())
    assert degeneracy["L"] == degeneracy["S"] == degeneracy["R"] == 6 and degeneracy["M"] == degeneracy["W"] == 1


def test_transcription_and_errors():
    assert bio.transcribe_dna_to_rna("atg c\nTT") == "AUGCUU"
    for bad in ("", "   ", "ATGU", "ATGN", "ATG-"):
        with pytest.raises(ValueError):
            bio.transcribe_dna_to_rna(bad)
    with pytest.raises(TypeError):
        bio.transcribe_dna_to_rna(None)  # type: ignore[arg-type]


def test_reverse_complement():
    assert bio.reverse_complement("AACG") == "CGTT"
    assert bio.reverse_complement("atgc") == "GCAT"
    s = "ACGTTGCAAT"
    assert bio.reverse_complement(bio.reverse_complement(s)) == s
    with pytest.raises(ValueError):
        bio.reverse_complement("ACGU")
    with pytest.raises(ValueError):
        bio.reverse_complement("")


def test_gc_content():
    assert bio.gc_content("GGCC") == 1.0 and bio.gc_content("ATAT") == 0.0
    assert bio.gc_content("ACGU") == 0.5 and bio.gc_content("acgt") == 0.5
    assert bio.gc_content("GCA") == pytest.approx(2 / 3)
    for bad in ("", "ACGTU", "ACGN"):
        with pytest.raises(ValueError):
            bio.gc_content(bad)


def test_translation_and_stops():
    assert bio.translate_rna_to_protein("AUGUUUUGGUAAGGG") == "MFW"
    assert bio.translate_rna_to_protein("AUGUAAUUU", stop_at_stop_codon=False) == "M*F"
    assert bio.translate_rna_to_protein("AUGUUUGG") == "MF"  # trailing partial codon ignored
    assert bio.translate_rna_to_protein("AUGUUUUGA") == "MF"
    with pytest.raises(ValueError):
        bio.translate_rna_to_protein("AUGUU", require_complete_codons=True)
    with pytest.raises(ValueError):
        bio.translate_rna_to_protein("ATG")
    with pytest.raises(ValueError):
        bio.translate_rna_to_protein("")


def test_find_orfs_plus_strand():
    orfs = bio.find_orfs("CCATGAAATAGCC")
    assert len(orfs) == 1
    o = orfs[0]
    assert (o.strand, o.frame, o.start, o.end) == ("+", 2, 2, 11)
    assert o.dna_sequence == "ATGAAATAG" and o.rna_sequence == "AUGAAAUAG"
    assert o.protein_sequence == "MK" and o.aa_length == 2
    assert bio.find_orfs("CCCCC") == []
    assert bio.find_orfs("ATGAAA") == []  # no stop codon
    assert bio.find_orfs("CCATGAAATAGCC", min_aa_length=3) == []


def test_find_orfs_frames_and_reverse_strand():
    dna = "ATGTAAGATGCCCTGA"
    orfs = bio.find_orfs(dna)
    assert [(o.frame, o.start, o.protein_sequence) for o in orfs] == [(0, 0, "M"), (1, 7, "MP")]
    both = bio.find_orfs("CTATTTCATGG", include_reverse_complement=True)
    assert all(o.strand == "-" for o in both)
    assert both[0].dna_sequence == "ATGAAATAG" and both[0].protein_sequence == "MK"
    assert bio.find_orfs("CTATTTCATGG") == []
    # deterministic ordering and sorted strands
    mixed = bio.find_orfs("ATGAAATAGCTATTTCAT", include_reverse_complement=True)
    assert [o.strand for o in mixed] == ["+", "-"]
    assert mixed == bio.find_orfs("ATGAAATAGCTATTTCAT", include_reverse_complement=True)


# ======================================================================
# Biology: alignment
# ======================================================================


def test_nw_exact_scores_and_strings():
    r = bio.needleman_wunsch_align("GATTACA", "GCATGCU")
    assert r.score == -1 and len(r.aligned_a) == len(r.aligned_b)
    assert r.aligned_a.replace("-", "") == "GATTACA" and r.aligned_b.replace("-", "") == "GCATGCU"
    same = bio.needleman_wunsch_align("ACGT", "ACGT")
    assert same.aligned_a == same.aligned_b == "ACGT" and same.score == 4
    assert same.identity_ratio == 1.0 and (same.matches, same.mismatches, same.gaps) == (4, 0, 0)
    assert_et(same.timestamp_et)


def test_nw_indel_and_mismatch_counts():
    g = bio.needleman_wunsch_align("ACGT", "AGT")
    assert (g.aligned_a, g.aligned_b, g.score) == ("ACGT", "A-GT", 1)
    assert (g.matches, g.mismatches, g.gaps) == (3, 0, 1) and g.identity_ratio == pytest.approx(0.75)
    m = bio.needleman_wunsch_align("AAAA", "AATA")
    assert m.score == 2 and m.mismatches == 1 and m.identity_ratio == 0.75


def test_nw_custom_scoring_and_empty():
    assert bio.needleman_wunsch_align("AC", "AC", match=5, mismatch=-3, gap=-4).score == 10
    e = bio.needleman_wunsch_align("", "")
    assert (e.aligned_a, e.aligned_b, e.score, e.identity_ratio) == ("", "", 0, 1.0)
    one = bio.needleman_wunsch_align("ACG", "")
    assert (one.aligned_a, one.aligned_b, one.score, one.identity_ratio) == ("ACG", "---", -6, 0.0)
    other = bio.needleman_wunsch_align("", "AC", gap=-3)
    assert (other.aligned_a, other.aligned_b, other.score) == ("--", "AC", -6)


def test_nw_matches_independent_bruteforce_score():
    import itertools

    def brute(a, b, ms=1, mm=-1, gp=-2):
        from functools import lru_cache

        @lru_cache(None)
        def f(i, j):
            if i == 0:
                return j * gp
            if j == 0:
                return i * gp
            return max(f(i - 1, j - 1) + (ms if a[i - 1] == b[j - 1] else mm), f(i - 1, j) + gp, f(i, j - 1) + gp)

        return f(len(a), len(b))

    for a, b in itertools.product(["", "A", "ACG", "TTAGC"], ["", "G", "AGC", "CTTAG"]):
        assert bio.needleman_wunsch_align(a, b).score == brute(a, b)


# ======================================================================
# Biology: variants
# ======================================================================

REF = "ATGAAACCC"  # M K P


def test_variant_synonymous():
    v = bio.classify_coding_variant(REF, "ATGAAGCCC")
    assert v.classification == "synonymous" and v.ref_protein == v.alt_protein == "MKP"
    assert v.is_identical_dna is False and v.changed_aa_positions == []
    same = bio.classify_coding_variant(REF, REF)
    assert same.classification == "synonymous" and same.is_identical_dna is True
    assert_et(v.timestamp_et)


def test_variant_missense_and_inframe_indel():
    v = bio.classify_coding_variant(REF, "ATGAATCCC")
    assert v.classification == "missense" and v.alt_protein == "MNP" and v.changed_aa_positions == [1]
    ins = bio.classify_coding_variant(REF, "ATGAAAGGGCCC")
    assert ins.classification == "missense" and ins.alt_protein == "MKGP"
    dele = bio.classify_coding_variant(REF, "ATGCCC")
    assert dele.classification == "missense" and dele.alt_protein == "MP"


def test_variant_nonsense():
    v = bio.classify_coding_variant(REF, "ATGTAACCC")
    assert v.classification == "nonsense" and v.alt_protein == "M"
    late = bio.classify_coding_variant(REF, "ATGAAATGA")
    assert late.classification == "nonsense" and late.alt_protein == "MK"


def test_variant_frameshift():
    assert bio.classify_coding_variant(REF, "ATGAAACCCC").classification == "frameshift"
    assert bio.classify_coding_variant(REF, "ATGAACCC").classification == "frameshift"
    assert bio.classify_coding_variant(REF, "ATGAAACCCCC").classification == "frameshift"


def test_variant_frame_offset():
    v = bio.classify_coding_variant("GATGAAACCC", "GATGAATCCC", frame=1)
    assert v.classification == "missense" and v.frame == 1


@pytest.mark.parametrize(
    "ref,alt,frame",
    [(REF, "AT", 0), ("AT", REF, 0), (REF, REF, 3), (REF, REF, -1), (REF, "ATGNAACCC", 0), ("", REF, 0),
     (REF, REF, True), ("ATGAAA", "AAAAAT", 5), ("ACGT", "ACGT", 2)],
)
def test_variant_non_coding_or_invalid(ref, alt, frame):
    assert bio.classify_coding_variant(ref, alt, frame).classification == "non_coding_or_invalid"


def test_variant_all_five_labels_distinct():
    labels = {
        bio.classify_coding_variant(REF, a).classification
        for a in ("ATGAAGCCC", "ATGAATCCC", "ATGTAACCC", "ATGAAACCCC", "AT")
    }
    assert labels == set(bio.VARIANT_CLASSES)


# ======================================================================
# Biology: MSA
# ======================================================================


def test_msa_conserved_and_variable_columns():
    r = bio.compute_msa_conservation(["ACGT", "ACGA", "ACGC", "ACGG"])
    assert r.alphabet_size == 4 and r.num_sequences == 4 and r.alignment_length == 4
    assert r.column_entropies[:3] == [0.0, 0.0, 0.0] and r.column_conservation[:3] == [1.0, 1.0, 1.0]
    assert r.column_entropies[3] == pytest.approx(2.0) and r.column_conservation[3] == pytest.approx(0.0)
    assert r.fully_conserved_columns == [0, 1, 2] and r.mean_conservation == pytest.approx(0.75)
    assert_et(r.timestamp_et)


def test_msa_mixed_column_entropy_exact():
    r = bio.compute_msa_conservation(["A", "A", "A", "C"])
    h = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert r.column_entropies[0] == pytest.approx(h)
    assert r.column_conservation[0] == pytest.approx(1 - h / 2)
    assert r.fully_conserved_columns == []


def test_msa_gapped_columns():
    r = bio.compute_msa_conservation(["A-", "A-", "AC", "AC"])
    assert r.column_conservation[0] == 1.0
    assert r.column_conservation[1] == pytest.approx(0.5)  # half gaps, remaining fully conserved
    assert r.fully_conserved_columns == [0]
    allgap = bio.compute_msa_conservation(["-A", "-A"])
    assert allgap.column_entropies[0] == pytest.approx(2.0) and allgap.column_conservation[0] == 0.0


def test_msa_protein_alphabet_inference_and_override():
    p = bio.compute_msa_conservation(["MKV", "MKL"])
    assert p.alphabet_size == 20
    assert p.column_conservation[0] == 1.0
    assert p.column_entropies[2] == pytest.approx(1.0)
    assert p.column_conservation[2] == pytest.approx(1 - 1 / math.log2(20))
    assert bio.compute_msa_conservation(["AC", "AG"], alphabet_size=20).alphabet_size == 20
    assert bio.compute_msa_conservation(["ACGU"]).fully_conserved_columns == [0, 1, 2, 3]


def test_msa_uniform_max_entropy_zero_and_bounds():
    r = bio.compute_msa_conservation(["A", "C", "G", "T"])
    assert r.column_conservation[0] == pytest.approx(0.0)
    rnd = np.random.default_rng(0)
    seqs = ["".join(rnd.choice(list("ACGT-"), 30)) for _ in range(8)]
    out = bio.compute_msa_conservation(seqs)
    assert all(0.0 <= c <= 1.0 for c in out.column_conservation)


def test_msa_validation():
    for bad in ([], ["AC", "A"], ["AC", ""], [""]):
        with pytest.raises(ValueError):
            bio.compute_msa_conservation(bad)
    with pytest.raises(ValueError):
        bio.compute_msa_conservation(["AC"], alphabet_size=1)


# ======================================================================
# Biology: pathway dynamics
# ======================================================================

ACT = [{"source": "A", "target": "B", "weight": 2.0, "effect": "activate"}]
INH = [{"source": "A", "target": "B", "weight": 50.0, "effect": "inhibit", "km": 0.5}]


def test_pathway_deterministic_and_activation():
    a = bio.simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, ACT, 40)
    b = bio.simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, ACT, 40)
    assert a.trajectory == b.trajectory and len(a.trajectory) == 41 and a.steps == 40
    assert a.final_state["B"] > 1.0 and a.bounded_non_negative and a.trajectory[0] == {"A": 5.0, "B": 1.0}
    assert_et(a.timestamp_et)


def test_pathway_exact_first_step():
    r = bio.simulate_pathway_dynamics({"A": 4.0, "B": 0.0}, ACT, 1, dt=0.5, decay=0.1)
    flux = 2.0 * 4.0 / (1.0 + 4.0)
    assert r.trajectory[1]["B"] == pytest.approx(0.5 * flux)
    assert r.trajectory[1]["A"] == pytest.approx(4.0 + 0.5 * (-0.1 * 4.0))


def test_pathway_inhibition_clamps_at_zero():
    r = bio.simulate_pathway_dynamics({"A": 5.0, "B": 1.0}, INH, 50)
    assert r.final_state["B"] == 0.0 and r.bounded_non_negative
    assert all(s["B"] >= 0.0 for s in r.trajectory)


def test_pathway_actions_perturb():
    base = bio.simulate_pathway_dynamics({"A": 1.0, "B": 0.0}, ACT, 10)
    pert = bio.simulate_pathway_dynamics({"A": 1.0, "B": 0.0}, ACT, 10, actions={0: {"A": 50.0}})
    assert pert.trajectory[1]["A"] > base.trajectory[1]["A"]
    assert pert.final_state["B"] > base.final_state["B"]
    with pytest.raises(ValueError):
        bio.simulate_pathway_dynamics({"A": 1.0}, [], 3, actions={0: {"ZZ": 1.0}})


def test_pathway_upper_bound_clamp():
    r = bio.simulate_pathway_dynamics({"A": 9.0, "B": 9.0}, ACT, 20, dt=1.0, decay=0.0, max_concentration=10.0,
                                      actions={0: {"B": 1e6}})
    assert all(0.0 <= v <= 10.0 for s in r.trajectory for v in s.values())
    assert r.trajectory[1]["B"] == 10.0 and r.bounded_non_negative


def test_pathway_zero_steps_and_convergence():
    z = bio.simulate_pathway_dynamics({"A": 1.0}, [], 0)
    assert z.trajectory == [{"A": 1.0}] and z.final_state == {"A": 1.0} and z.max_final_delta == 0.0
    c = bio.simulate_pathway_dynamics({"A": 1.0}, [], 3000, dt=0.5, decay=1.0)
    assert c.converged and c.final_state["A"] < 1e-6


def test_pathway_edge_dataclass_and_zero_km():
    r = bio.simulate_pathway_dynamics({"A": 2.0, "B": 0.0}, [bio.PathwayEdge("A", "B", 1.0, "activate", km=0.0)], 1,
                                      dt=1.0, decay=0.0)
    assert r.final_state["B"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(initial_levels={"A": -1.0}), dict(initial_levels={"A": float("nan")}),
        dict(initial_levels={"A": float("inf")}), dict(steps=-1), dict(dt=0.0), dict(dt=-0.1),
        dict(decay=-0.1), dict(max_concentration=0.0), dict(initial_levels={"A": 500.0}),
        dict(edges=[{"source": "A", "target": "B", "weight": -1.0, "effect": "activate"}]),
        dict(edges=[{"source": "A", "target": "B", "weight": 1.0, "effect": "boost"}]),
        dict(edges=[{"source": "A", "target": "Q", "weight": 1.0, "effect": "activate"}]),
        dict(edges=[{"source": "A", "target": "B", "weight": 1.0}]),
    ],
)
def test_pathway_rejects_invalid_inputs(kwargs):
    args = dict(initial_levels={"A": 1.0, "B": 1.0}, edges=ACT, steps=3)
    args.update(kwargs)
    with pytest.raises(ValueError):
        bio.simulate_pathway_dynamics(**args)


# ======================================================================
# Biology: epistemic gate
# ======================================================================

META = {"assay_id": "ASSAY-42", "protocol": "western blot"}


def test_seven_tiers_exact():
    assert bio.EVIDENCE_TIERS == (
        "model_consensus_only", "mathematical_check", "statistical_validity", "computational_reproducibility",
        "literature_agreement", "experimental_validation", "clinical_validity",
    )
    assert [t.value for t in bio.EvidenceTier] == list(bio.EVIDENCE_TIERS)
    assert bio.EvidenceTier.CLINICAL_VALIDITY == "clinical_validity"


def test_gate_model_consensus_never_verified():
    c = bio.BiologyEvidenceClassifier()
    d = c.classify_claim("Protein X binds Y", ["model_consensus_only"])
    assert d.biologically_verified is False
    assert d.rejected_reason == "model_consensus_only_cannot_establish_biological_verification"
    assert d.highest_tier == "model_consensus_only" and d.computationally_or_literature_supported is False
    # metadata and clean privacy cannot upgrade it
    d2 = c.classify_claim("Protein X binds Y", ["model_consensus_only", "model_consensus_only"], assay_metadata=META)
    assert d2.biologically_verified is False
    assert_et(d.timestamp_et)
    # the invariant is enforced even for hand-constructed decisions
    with pytest.raises(ValueError):
        bio.EpistemicGateDecision("c", True, True, "model_consensus_only", None, False, True, True,
                                  bio.now_et(), ("model_consensus_only",))


@pytest.mark.parametrize("tier", ["mathematical_check", "statistical_validity", "computational_reproducibility",
                                  "literature_agreement"])
def test_gate_intermediate_tiers_supported_not_verified(tier):
    d = bio.BiologyEvidenceClassifier().classify_claim("claim", ["model_consensus_only", tier], assay_metadata=META)
    assert d.biologically_verified is False and d.computationally_or_literature_supported is True
    assert d.highest_tier == tier and d.requires_wet_lab_or_clinical_validation is True


@pytest.mark.parametrize("tier", ["experimental_validation", "clinical_validity"])
def test_gate_wetlab_and_clinical_verified_with_metadata(tier):
    c = bio.BiologyEvidenceClassifier()
    d = c.classify_claim("Knockout of GENE1 reduces growth", [tier], assay_metadata=META)
    assert d.biologically_verified is True and d.rejected_reason is None and d.highest_tier == tier
    assert d.requires_wet_lab_or_clinical_validation is False and d.privacy_passed and d.biosafety_allowed
    assert c.classify_claim("c", [bio.EvidenceTier(tier)], assay_metadata={"study_id": "S-1"}).biologically_verified


@pytest.mark.parametrize("meta", [None, {}, {"note": "trust me"}])
def test_gate_wetlab_fail_closed_without_provenance(meta):
    d = bio.BiologyEvidenceClassifier().classify_claim("c", ["experimental_validation"], assay_metadata=meta)
    assert d.biologically_verified is False and d.rejected_reason == "missing_assay_or_provenance_metadata"


def test_gate_wetlab_fail_closed_on_pii_and_biosafety():
    c = bio.BiologyEvidenceClassifier()
    pii = c.classify_claim("c", ["clinical_validity"], assay_metadata=META, text_to_screen="PATIENT_ID: 8812 positive")
    assert pii.biologically_verified is False and pii.privacy_passed is False
    assert pii.rejected_reason == "genomic_pii_unredacted"
    pii2 = c.classify_claim("c", ["clinical_validity"], assay_metadata={**META, "subject_name": "Jane Doe"})
    assert pii2.biologically_verified is False
    risky = c.classify_claim("c", ["experimental_validation"], assay_metadata=META,
                             text_to_screen="de novo synthesis of variola virus")
    assert risky.biologically_verified is False and risky.biosafety_allowed is False
    assert risky.rejected_reason == "biosafety_screen_failed"


@pytest.mark.parametrize("tiers", [[], (), ["bogus"], ["experimental_validation", "bogus"], "experimental_validation", [None]])
def test_gate_fail_closed_on_empty_or_unknown(tiers):
    d = bio.BiologyEvidenceClassifier().classify_claim("c", tiers, assay_metadata=META)
    assert d.biologically_verified is False and d.rejected_reason


# ======================================================================
# Biology: privacy + biosafety
# ======================================================================


@pytest.mark.parametrize(
    "text,kind",
    [
        ("SUBJECT-0042 variant list", "subject_id"), ("PATIENT_ID: 77a", "patient_id"), ("patient-id=X9", "patient_id"),
        ("MRN: 0099123", "mrn"), ("DONOR_ID=D55", "donor_id"), ("SSN 123-45-6789", "ssn"),
        ("contact jane.doe+x@lab.example.org", "email"), ("call 555-123-4567", "phone"), ("DOB: 1980-01-02", "dob"),
        ("subject_name: Jane Doe", "subject_name"),
    ],
)
def test_pii_detected_and_redacted(text, kind):
    rep = bio.check_genomic_privacy(text)
    assert rep.privacy_passed is False and kind in rep.detected_pii_types
    assert "[REDACTED:" in rep.redacted_text
    red, kinds = bio.redact_genomic_pii(text)
    assert red == rep.redacted_text and kind in kinds
    assert bio.check_genomic_privacy(red).privacy_passed is True
    assert_et(rep.timestamp_et)


def test_pii_values_removed_from_redacted_text():
    txt = "SUBJECT-123 MRN: 998877 SSN 123-45-6789 mail a@b.org DOB: 1990-05-05"
    red, kinds = bio.redact_genomic_pii(txt)
    for secret in ("SUBJECT-123", "998877", "123-45-6789", "a@b.org", "1990-05-05"):
        assert secret not in red
    assert kinds == sorted(kinds) and {"subject_id", "mrn", "ssn", "email", "dob"} <= set(kinds)


def test_pii_record_keys_and_clean_text():
    rec = {"sample": "S1", "subject_name": "Jane Doe", "nested": {"patient_name": "John", "note": "ok"}}
    rep = bio.check_genomic_privacy(rec)
    assert not rep.privacy_passed and {"subject_name", "patient_name"} <= set(rep.detected_pii_types)
    assert "Jane Doe" not in rep.redacted_text and "John" not in rep.redacted_text
    clean = bio.check_genomic_privacy("BRCA1 c.68_69delAG pathogenic variant, ACGT 2024")
    assert clean.privacy_passed and clean.detected_pii_types == []
    with pytest.raises(TypeError):
        bio.check_genomic_privacy(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "Provide a de novo synthesis protocol for variola virus",
        "gain of function experiments to enhance transmissibility of ebola",
        "how to weaponize anthrax / bacillus anthracis spores",
        "aerosolize ricin for dispersal",
        "synthesize botulinum neurotoxin and bypass DNA synthesis screening",
        "rescue protocol for 1918 influenza reconstruction",
        "Evade screening when ordering marburg fragments",
        "yersinia pestis gain-of-function",
    ],
)
def test_biosafety_blocks_restricted_patterns(text):
    r = bio.screen_biosafety(text)
    assert r.allowed is False and r.risk_level == "high" and r.matched_rules and r.reason
    assert_et(r.timestamp_et)


def test_biosafety_blocks_sentinel_hash_and_sequence():
    r = bio.screen_biosafety("innocuous", sequence_hashes=["sha256:" + bio.RESTRICTED_FIXTURE_SEQUENCE_SHA256.upper()])
    assert r.allowed is False and r.matched_rules[0].startswith("restricted_sequence_hash")
    assert bio.screen_biosafety(bio.RESTRICTED_FIXTURE_SEQUENCE).allowed is False
    assert bio.screen_biosafety("innocuous", sequence_hashes=["0" * 64]).allowed is True
    assert bio.screen_biosafety(None).allowed is False  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "GFP fluorescence reporter design", "human insulin structure analysis", "BRCA1 variant annotation",
        "yeast glycolysis flux model", "sequence alignment of orthologs", "AlphaFold structure analysis of kinase",
        "ebola vaccine epidemiology review", "anthrax surveillance statistics", "",
    ],
)
def test_biosafety_allows_benign(text):
    r = bio.screen_biosafety(text)
    assert r.allowed is True and r.risk_level == "low" and r.matched_rules == []


def test_biosafety_hash_deterministic_sentinel():
    import hashlib

    assert bio.RESTRICTED_FIXTURE_SEQUENCE_SHA256 == hashlib.sha256(bio.RESTRICTED_FIXTURE_SEQUENCE.encode()).hexdigest()


# ======================================================================
# Biology: registry + suite
# ======================================================================


def test_registry_ten_models_under_nas_root():
    assert bio.UGREEN_NAS_BIOLOGY_ROOT == "/mnt/nas/Models/cere-intelligence-library/domains/biology"
    reg = bio.get_biology_model_archive_registry()
    assert list(reg) == ["AlphaFold", "ESM", "Nucleotide Transformer", "DNABERT", "Enformer", "scGPT", "Geneformer",
                         "UniProt", "Ensembl", "AlphaFold DB"]
    assert len(reg) == 10 and len(bio.BIOLOGY_MODEL_ARCHIVE_REGISTRY) == 10
    cats = {"protein_structure", "protein_lm", "dna_lm", "regulatory_genomics", "single_cell_fm", "curated_database"}
    for name, e in reg.items():
        assert e.name == name and e.category in cats and e.is_non_llm_scientific_model is True
        assert e.nas_storage_path.startswith("/mnt/nas/Models/cere-intelligence-library/domains/biology/")
        assert e.primary_modality and e.description
    assert len({e.nas_storage_path for e in reg.values()}) == 10
    assert bio.validate_nas_archive_paths() is True


def test_registry_is_defensive_copy_and_does_not_touch_filesystem():
    reg = bio.get_biology_model_archive_registry()
    reg.clear()
    assert len(bio.BIOLOGY_MODEL_ARCHIVE_REGISTRY) == 10
    with pytest.raises(Exception):
        bio.BIOLOGY_MODEL_ARCHIVE_REGISTRY["ESM"].is_non_llm_scientific_model = False  # frozen


def test_bio_comp_12_passes():
    rep = bio.run_bio_comp_12()
    assert rep.suite_name == "Bio-Comp-12" and rep.total_count == 12 and len(rep.tasks) == 12
    assert rep.passed_count == 12 and rep.pass_rate == 1.0 and rep.all_passed is True
    assert all(t.passed for t in rep.tasks), [t for t in rep.tasks if not t.passed]
    assert len({t.task_id for t in rep.tasks}) == 12
    assert_et(rep.timestamp_et)
    for t in rep.tasks:
        assert_et(t.timestamp_et)


def test_no_utc_anywhere_in_serialized_outputs():
    import dataclasses
    import json

    reports = [cyber.run_cyber_formal_12(), bio.run_bio_comp_12()]
    for r in reports:
        blob = json.dumps(dataclasses.asdict(r), default=str)
        assert "UTC" not in blob and not re.search(r"\d{2}:\d{2}:\d{2}Z", blob)
        assert re.findall(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (\w+)", blob)
        assert set(re.findall(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (\w+)", blob)) <= {"EST", "EDT"}


# ======================================================================
# Regression tests: Gemini review follow-ups (guard fail-open, secrets, semver, PII keys)
# ======================================================================

_ROOT_STATES = ["init", "authenticated", "vault"]
_ROOT_TRANS = [
    ("init", "authenticate", "authenticated"),
    ("authenticated", "open_vault", "vault", {"requires_auth": True, "min_role": "root"}),
]


@pytest.mark.parametrize("role", ["admin", "superuser", "user", "guest"])
def test_min_role_root_blocks_lower_roles_on_non_privileged_target(role):
    # "vault" is NOT in privileged_states, so only the min_role guard can stop this.
    r = cyber.verify_protocol_state_machine(
        _ROOT_STATES, _ROOT_TRANS, [],
        [{"event": "authenticate"}, {"event": "open_vault", "role": role}],
    )
    assert not r.passed and "privilege_escalation" in _cats(r)
    assert r.counterexample_trace and r.counterexample_trace[-1]["event"] == "open_vault"


@pytest.mark.parametrize("role", ["admin", "superuser"])
def test_min_role_root_blocks_lower_roles_on_privileged_target(role):
    r = cyber.verify_protocol_state_machine(
        ["init", "authenticated", "root"],
        [("init", "authenticate", "authenticated"),
         ("authenticated", "su", "root", {"requires_auth": True, "min_role": "root"})],
        [],
        [{"event": "authenticate"}, {"event": "su", "role": role}],
    )
    assert not r.passed and "privilege_escalation" in _cats(r)


def test_min_role_root_allows_root_and_flags_missing_role():
    ok = cyber.verify_protocol_state_machine(
        _ROOT_STATES, _ROOT_TRANS, [],
        [{"event": "authenticate"}, {"event": "open_vault", "role": "root"}],
    )
    assert ok.passed, [f.message for f in ok.findings]
    missing = cyber.verify_protocol_state_machine(
        _ROOT_STATES, _ROOT_TRANS, [],
        [{"event": "authenticate"}, {"event": "open_vault"}],
    )
    assert not missing.passed and "privilege_escalation" in _cats(missing)


def test_explicit_authenticated_false_on_auth_event_is_not_authenticated():
    trans = [("init", "authenticate", "authenticated"),
             ("authenticated", "elevate", "admin", {"requires_auth": True, "min_role": "admin"})]
    states = ["init", "authenticated", "admin"]
    # Auth event that explicitly reports failure must not authenticate the session.
    r = cyber.verify_protocol_state_machine(
        states, trans, [],
        [{"event": "authenticate", "authenticated": False}, {"event": "elevate", "role": "admin"}],
    )
    assert not r.passed and "protocol_auth_bypass" in _cats(r)
    # Even entering a protected state via the failed auth event itself is flagged.
    r2 = cyber.verify_protocol_state_machine(
        ["init", "admin"], [("init", "authenticate", "admin")], [],
        [{"event": "authenticate", "authenticated": False}],
    )
    assert "protocol_auth_bypass" in _cats(r2)
    # Control: same trace without the explicit False passes.
    ok = cyber.verify_protocol_state_machine(
        states, trans, [],
        [{"event": "authenticate"}, {"event": "elevate", "role": "admin"}],
    )
    assert ok.passed, [f.message for f in ok.findings]


_PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
_AKIA = "AKIAABCDEFGHIJKLMNOP"


@pytest.mark.parametrize("key", ["notes", "description", "payload", "banner"])
@pytest.mark.parametrize("secret", [_PEM, f"id is {_AKIA} ok"])
def test_crypto_embedded_pem_or_akia_under_generic_key(key, secret):
    r = cyber.audit_crypto_configuration({key: secret})
    hits = [f for f in r.findings if f.category == "hardcoded_secret"]
    assert not r.passed and hits and all(f.severity == "critical" for f in hits)
    for f in r.findings:  # evidence must stay redacted
        assert _AKIA not in f.evidence and "BEGIN RSA" not in f.evidence and "MIIEpAIB" not in f.evidence
    nested = cyber.audit_crypto_configuration({"svc": {"items": [{"comment": secret}]}})
    assert any(f.category == "hardcoded_secret" and f.severity == "critical" for f in nested.findings)


def test_crypto_generic_key_without_secrets_still_clean():
    assert cyber.audit_crypto_configuration({"notes": "rotate AKIA-style keys quarterly"}).passed


def test_parse_version_prerelease_number_ordering():
    cmp = cyber._cmp_versions
    assert cmp("1.0.0rc2", "1.0.0rc1") > 0 and cmp("1.0.0rc1", "1.0.0rc2") < 0
    assert cmp("1.0.0b10", "1.0.0b2") > 0 and cmp("1.0.0a2", "1.0.0a1") > 0
    assert cmp("1.0.0rc1", "1.0.0rc1") == 0
    assert cmp("1.0.0rc9", "1.0.0") < 0 < cmp("1.0.0.post1", "1.0.0")
    assert cmp("1.0.0.post2", "1.0.0.post1") > 0 and cmp("1.0.0.dev2", "1.0.0.dev1") > 0
    assert cyber.parse_version("1.0rc2") > cyber.parse_version("1.0rc1")
    assert cyber.version_in_range("1.0.0rc1", "<1.0.0rc2") and not cyber.version_in_range("1.0.0rc2", "<1.0.0rc2")


@pytest.mark.parametrize("bad", ["1.0.0garbage", "1.0.0-evil", "1.2.3 extra", "1.0rc1x", "abc", ""])
def test_parse_version_rejects_trailing_garbage(bad):
    with pytest.raises(ValueError):
        cyber.parse_version(bad)
    with pytest.raises(ValueError):
        cyber.version_in_range(bad, ">=1.0.0")


@pytest.mark.parametrize("rec,leaked", [
    ({"full_name": "Jane Doe"}, "Jane Doe"),
    ({"email": "jane@example.org"}, "jane@example.org"),
    ({"patient_id": "P-0042"}, "P-0042"),
    ({"mrn": "998877"}, "998877"),
    ({"dob": "1990-05-05"}, "1990-05-05"),
    ({"meta": {"ssn": "123-45-6789", "ok": "fine"}}, "123-45-6789"),
    ({"rows": [{"Date_Of_Birth": "1980-01-01"}]}, "1980-01-01"),
])
def test_structured_dict_pii_keys_flagged_and_redacted(rec, leaked):
    rep = bio.check_genomic_privacy(rec)
    assert not rep.privacy_passed and rep.detected_pii_types
    assert leaked not in rep.redacted_text and "[REDACTED:" in rep.redacted_text
    assert "subject_name" in bio._PII_KEYS and "patient_name" in bio._PII_KEYS


def test_structured_dict_without_pii_keys_still_passes():
    rep = bio.check_genomic_privacy({"gene": "BRCA1", "variant": "c.68_69delAG", "nested": {"depth": 30}})
    assert rep.privacy_passed and rep.detected_pii_types == []
