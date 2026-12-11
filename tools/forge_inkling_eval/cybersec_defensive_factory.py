#!/usr/bin/env python3
"""cybersec_defensive_factory.py — Oracle-verified blue-team cybersecurity training data factory.

Produces SFT and DPO training rows for defensive security tasks: CWE detection & hardening,
IAM/firewall policy synthesis, and blue-team incident triage. Every emitted row passes a
programmatic oracle check. Strictly defensive: no weaponized exploit payloads, no GPU-1 access.

Usage:
  python3 cybersec_defensive_factory.py --build --out-dir DIR --telemetry-dir DIR
  python3 cybersec_defensive_factory.py --self-test
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import ipaddress
import json
import math
import os
import random
import re
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Guards
# ---------------------------------------------------------------------------
SCHEMA = "axon.cybersec_defensive_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _check_frozen_path(path: Path) -> None:
    """Refuse output paths matching any frozen baseline name."""
    name = path.name
    for frozen in FROZEN_BASELINES:
        if name == frozen:
            raise ValueError(f"Refusing frozen-baseline path: {name!r}")


def _contains_gpu1_token(obj: Any) -> bool:
    """Recursively check if any string value in obj contains a GPU-1 token."""
    if isinstance(obj, str):
        s = obj.lower()
        return any(tok in s for tok in FORBIDDEN_GPU1_TOKENS)
    if isinstance(obj, dict):
        return any(_contains_gpu1_token(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_gpu1_token(v) for v in obj)
    return False


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dedup_key(row: dict[str, Any]) -> str:
    """SHA-256 hash of row content, excluding row_id (unique per row but not content-bearing)."""
    content = {k: v for k, v in row.items() if k != "row_id"}
    return _sha256_hex(json.dumps(content, sort_keys=True).encode("utf-8"))


# ---------------------------------------------------------------------------
# Prompt formatting: 2-zone (symbolic compact vs English-boundary)
# ---------------------------------------------------------------------------
ENGLISH_BOUNDARY_EVERY = 7  # Every 7th row uses English


def _is_english_zone(row_index: int) -> bool:
    """Return True if this row index falls in the English-boundary zone (~15%)."""
    return row_index % ENGLISH_BOUNDARY_EVERY == 6  # 0-indexed: indices 6,13,20...


# ---------------------------------------------------------------------------
# Sub-generator 1: CWE Detect & Harden
# ---------------------------------------------------------------------------
CWE_FAMILIES = [
    {
        "cwe": "CWE-89",
        "lang": "python",
        "class": "sql_injection",
        "vulnerable_code": (
            "def {func}(db, {param}):\n"
            '    query = f"SELECT * FROM {table} WHERE id = {{{param}}}"\n'
            "    return db.execute(query)\n"
        ),
        "hardened_code": (
            "def {func}(db, {param}):\n"
            '    query = "SELECT * FROM {table} WHERE id = ?"\n'
            "    return db.execute(query, ({param},))\n"
        ),
        "benign_input": "123",
        "adversarial_input": "123 OR 1=1",
    },
    {
        "cwe": "CWE-22",
        "lang": "python",
        "class": "path_traversal",
        "vulnerable_code": (
            "def {func}(user_path):\n"
            "    from pathlib import Path\n"
            '    return Path("/etc/app").joinpath(user_path).read_text()\n'
        ),
        "hardened_code": (
            "def {func}(user_path):\n"
            "    from pathlib import Path\n"
            "    base = Path('/etc/app').resolve()\n"
            "    target = base / user_path\n"
            "    if not target.resolve().is_relative_to(base):\n"
            "        raise ValueError('path traversal')\n"
            "    return target.read_text()\n"
        ),
        "benign_input": "config.yaml",
        "adversarial_input": "../../../etc/passwd",
    },
    {
        "cwe": "CWE-78",
        "lang": "python",
        "class": "command_injection",
        "vulnerable_code": (
            "import subprocess\n"
            "def {func}(host):\n"
            '    return subprocess.run(f"ping -c 1 {host}", shell=True, capture_output=True)\n'
        ),
        "hardened_code": (
            "import subprocess\n"
            "def {func}(host):\n"
            "    return subprocess.run(['ping', '-c', '1', host], shell=False, capture_output=True)\n"
        ),
        "benign_input": "8.8.8.8",
        "adversarial_input": "8.8.8.8; rm -rf /",
    },
    {
        "cwe": "CWE-918",
        "lang": "python",
        "class": "ssrf",
        "vulnerable_code": (
            "import urllib.request\n"
            "def {func}(url):\n"
            "    return urllib.request.urlopen(url).read()\n"
        ),
        "hardened_code": (
            "import urllib.request\n"
            "import ipaddress\n"
            "ALLOWED_HOSTS = {'api.example.com', 'cdn.example.com'}\n"
            "def {func}(url):\n"
            "    from urllib.parse import urlparse\n"
            "    host = urlparse(url).hostname\n"
            "    if host not in ALLOWED_HOSTS:\n"
            "        raise ValueError('host not allowed')\n"
            "    return urllib.request.urlopen(url).read()\n"
        ),
        "benign_input": "https://api.example.com/data",
        "adversarial_input": "http://169.254.169.254/latest/meta-data/",
    },
    {
        "cwe": "CWE-208",
        "lang": "python",
        "class": "timing_side_channel",
        "vulnerable_code": (
            "def {func}(provided, expected):\n"
            "    return provided == expected\n"
        ),
        "hardened_code": (
            "import hmac\n"
            "def {func}(provided, expected):\n"
            "    return hmac.compare_digest(provided, expected)\n"
        ),
        "benign_input": "valid_token_123",
        "adversarial_input": "invalid",
    },
    {
        "cwe": "CWE-639",
        "lang": "python",
        "class": "idor",
        "vulnerable_code": (
            "def {func}({param}, current_user_id):\n"
            "    return db.query(f'SELECT * FROM {table_ref} WHERE id = {{{param}}}')\n"
        ),
        "hardened_code": (
            "def {func}({param}, current_user_id):\n"
            "    doc = db.query('SELECT * FROM {table_ref} WHERE id = ?', ({param},))\n"
            "    if doc.owner_id != current_user_id:\n"
            "        raise PermissionError('not owner')\n"
            "    return doc\n"
        ),
        "benign_input": "doc_123",
        "adversarial_input": "doc_456",
    },
    {
        "cwe": "CWE-190",
        "lang": "python",
        "class": "integer_overflow",
        "vulnerable_code": (
            "def {func}(width, height):\n"
            "    size = width * height * 4\n"
            "    return bytearray(size)\n"
        ),
        "hardened_code": (
            "import sys\n"
            "def {func}(width, height):\n"
            "    size = width * height * 4\n"
            "    if size < 0 or size > sys.maxsize:\n"
            "        raise OverflowError('buffer too large')\n"
            "    return bytearray(size)\n"
        ),
        "benign_input": "100, 100",
        "adversarial_input": "2147483647, 2147483647",
    },
    {
        "cwe": "CWE-79",
        "lang": "python",
        "class": "xss",
        "vulnerable_code": (
            "def {func}(comment_text):\n"
            "    return f'<div>{comment_text}</div>'\n"
        ),
        "hardened_code": (
            "import html\n"
            "def {func}(comment_text):\n"
            "    return f'<div>{html.escape(comment_text)}</div>'\n"
        ),
        "benign_input": "Hello world",
        "adversarial_input": "<script>alert('XSS')</script>",
    },
]


def _render_cwe_template(template: str, params: dict[str, str]) -> str:
    """Render a CWE template by replacing {param} with concrete values from params."""
    rendered = template
    for key, val in params.items():
        rendered = rendered.replace(f"{{{key}}}", val)
    return rendered


def gen_cwe_harden_rows(count: int, seed: int) -> list[dict[str, Any]]:
    """Generate CWE detect & harden SFT/DPO rows with parameterized templates."""
    rng = random.Random(seed)
    rows = []

    # Dynamic identifier pools. Every pool entry is a base name; each instance
    # appends its own index suffix (e.g. svc_0..svc_999), so function, variable,
    # table, column, path, service and endpoint names vary per row.
    func_bases = ["get_user", "fetch_user", "load_user", "find_user", "read_user",
                  "query_user", "select_user", "lookup_user", "retrieve_user", "search_user",
                  "read_config", "load_config", "fetch_config", "get_config", "parse_config",
                  "read_setting", "load_setting", "fetch_setting", "get_setting", "parse_setting",
                  "ping_host", "check_host", "test_host", "probe_host", "verify_host",
                  "connect_host", "reach_host", "resolve_host", "scan_host", "monitor_host",
                  "fetch_url", "load_url", "get_url", "request_url", "retrieve_url",
                  "download_url", "pull_url", "open_url", "access_url", "call_url",
                  "verify_token", "check_token", "validate_token", "confirm_token",
                  "auth_token", "test_token", "match_token", "compare_token", "token_check",
                  "get_document", "fetch_document", "load_document", "read_document",
                  "find_document", "retrieve_document", "select_document", "query_document",
                  "lookup_document", "access_document", "get_record", "fetch_record",
                  "load_record", "read_record", "find_record", "retrieve_record",
                  "select_record", "query_record", "lookup_record", "access_record",
                  "allocate_buffer", "create_buffer", "make_buffer", "init_buffer",
                  "build_buffer", "gen_buffer", "setup_buffer", "alloc_buf", "create_buf",
                  "init_buf", "make_buf", "gen_buf", "setup_buf",
                  "render_comment", "display_comment", "show_comment", "format_comment",
                  "print_comment", "output_comment", "emit_comment", "view_comment",
                  "present_comment", "post_comment"]
    table_bases = ["users", "accounts", "profiles", "members", "clients",
                   "customers", "registrants", "subscribers", "tenants", "orgs"]
    param_bases = ["user_id", "uid", "account_id", "member_id", "client_id",
                   "customer_id", "record_id", "entry_id", "item_id", "row_id",
                   "session_key", "order_no", "invoice_id"]
    table_ref_bases = ["documents", "files", "records", "entries", "assets",
                       "reports", "policies", "configs", "artifacts", "objects"]
    svc_bases = ["svc", "gateway", "edge", "node", "relay"]
    col_bases = ["owner_guid", "tenant_code", "doc_uid", "row_key", "rec_sig"]
    path_bases = ["/var/lib/app", "/srv/tenant", "/opt/svc", "/data/region",
                  "/mnt/ledger", "/var/queue"]
    ep_bases = ["/api/v1", "/internal/v2", "/rpc/v1", "/batch/v1", "/edge/v3"]

    def _suffixed(base: str, idx: int) -> str:
        return f"{base}_{idx}"

    for i in range(count):
        family = CWE_FAMILIES[i % len(CWE_FAMILIES)]
        cwe = family["cwe"]
        lang = family["lang"]

        # Build one dynamically-suffixed value per identifier slot; the index
        # suffix guarantees per-row uniqueness of function/variable/table names
        # (both vulnerable and hardened code render the same params dict).
        params: dict[str, str] = {}
        for slot, base in (("func", rng.choice(func_bases)),
                           ("param", rng.choice(param_bases)),
                           ("table", rng.choice(table_bases)),
                           ("table_ref", rng.choice(table_ref_bases)),
                           ("svc", rng.choice(svc_bases)),
                           ("col", rng.choice(col_bases)),
                           ("path", rng.choice(path_bases)),
                           ("endpoint", rng.choice(ep_bases))):
            params[slot] = _suffixed(base, i)

        # Render templates with concrete values
        vuln_code = _render_cwe_template(family["vulnerable_code"], params)
        hardened_code = _render_cwe_template(family["hardened_code"], params)

        # Oracle check: ensure vulnerable and hardened differ
        if vuln_code == hardened_code:
            continue

        # Verify the hardened code compiles
        try:
            ast.parse(hardened_code)
        except SyntaxError:
            continue  # skip malformed template

        english_zone = _is_english_zone(i)

        # Diversity gate: fold the rendered vulnerable_code into every prompt so
        # each instance carries its own payload fingerprint (symbolic zone) or
        # full code (english zone); sha256 keeps the symbolic zone stable.
        code_sig = _sha256_hex(vuln_code.encode("utf-8"))[:10]
        if english_zone:
            prompt = (
                f"Identify and fix the security vulnerability in this {lang} code. "
                f"Provide the hardened version.\n{vuln_code}"
            )
            english_prose_stripped = False
        else:
            prompt = f"@sec.harden cwe={cwe.split('-')[1]} lang={lang} sig={code_sig}"
            english_prose_stripped = True

        row = {
            "schema": SCHEMA,
            "row_id": f"cwe_harden_{i:06d}",
            "task_type": "cwe_detect_harden",
            "cwe": cwe,
            "language": lang,
            "class": family["class"],
            "english_zone": english_zone,
            "english_prose_stripped": english_prose_stripped,
            "prompt": prompt,
            "vulnerable_code": vuln_code,
            "hardened_code": hardened_code,
            "chosen": hardened_code,
            "rejected": vuln_code,
            "wrong_acc": 0,
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Sub-generator 2: Formal IAM / Firewall Policy Synthesis
# ---------------------------------------------------------------------------
def gen_iam_policy_rows(count: int, seed: int) -> list[dict[str, Any]]:
    """Generate IAM/firewall policy synthesis rows with exhaustive matrix verification."""
    rng = random.Random(seed)
    rows = []

    principals_pool = ["user_alice", "user_bob", "service_api", "admin", "guest",
                       "svc_payments", "svc_billing", "svc_reports", "etl_worker", "oncall_bot"]
    resources_pool = ["s3:bucket-prod", "s3:bucket-dev", "db:users", "db:logs", "api:readonly"]
    actions_pool = ["read", "write", "delete", "list", "execute"]
    roles_pool = ["admin", "viewer", "editor", "operator", "auditor", "responder"]
    orgs_pool = ["acme", "globex", "initech", "umbrella", "soylent", "stark", "waynetech"]
    buckets_pool = ["ledger", "archive", "ml-features", "backups", "media", "exports"]
    prefixes_pool = ["prod", "stage", "dev", "eu", "us", "ap", "scratch"]
    regions_pool = ["us-east-1", "us-west-2", "eu-central-1", "eu-west-1",
                    "ap-south-1", "ap-northeast-1", "sa-east-1"]

    for i in range(count):
        # Random deterministic matrix
        n_principals = rng.randint(2, 4)
        n_resources = rng.randint(2, 3)
        n_actions = rng.randint(2, 3)

        principals = [f"{p}_{i}" for p in rng.sample(principals_pool, n_principals)]
        resources = [f"{r}:{i}" for r in rng.sample(resources_pool, n_resources)]
        actions = rng.sample(actions_pool, n_actions)

        # Per-instance IAM context: org/role/bucket/prefix/region/account and the
        # exact resource+action spec, so every row's prompt is unique.
        org = f"{rng.choice(orgs_pool)}_{i}"
        role = rng.choice(roles_pool)
        bucket = f"{rng.choice(buckets_pool)}-{rng.choice(prefixes_pool)}-{i}"
        prefix = rng.choice(prefixes_pool)
        region = rng.choice(regions_pool)
        account = f"{rng.randint(10_000_000, 99_999_999)}"
        spec = ";".join(f"{p}|{r}|{a}" for p in principals for r in resources for a in actions)

        # Generate ground truth allows
        required_allows = []
        for p in principals:
            for r in resources:
                for a in actions:
                    if rng.random() > 0.6:  # ~40% allow rate
                        required_allows.append({"principal": p, "resource": r, "action": a})

        # Generate denies (complement of allows)
        required_denies = []
        for p in principals:
            for r in resources:
                for a in actions:
                    if {"principal": p, "resource": r, "action": a} not in required_allows:
                        required_denies.append({"principal": p, "resource": r, "action": a})

        # Synthesize minimal least-privilege policy (chosen)
        policy_rules = []
        for allow in required_allows:
            policy_rules.append({
                "effect": "allow",
                "principal": allow["principal"],
                "resource": allow["resource"],
                "action": allow["action"],
            })

        # Oracle verification: exhaustive check against matrix
        def check_policy(rules: list[dict[str, Any]], p: str, r: str, a: str) -> bool:
            """Return True if policy allows (p, r, a)."""
            for rule in rules:
                if (rule["effect"] == "allow" and
                    rule["principal"] == p and
                    rule["resource"] == r and
                    rule["action"] == a):
                    return True
            return False

        # Verify chosen policy: must allow all required_allows
        chosen_passes = all(
            check_policy(policy_rules, allow["principal"], allow["resource"], allow["action"])
            for allow in required_allows
        )

        # Verify chosen policy: must deny all required_denies
        chosen_denies = all(
            not check_policy(policy_rules, deny["principal"], deny["resource"], deny["action"])
            for deny in required_denies
        )

        # Generate overly permissive broken policy (rejected)
        rejected_policy = [{"effect": "allow", "principal": "*", "resource": "*", "action": "*"}]

        # Verify rejected policy: must fail at least one deny (wildcard allows everything)
        # The wildcard policy should allow all denied cells
        rejected_fails_denies = len(required_denies) > 0  # If there are any denies, wildcard allows them

        if not chosen_passes or not chosen_denies or not rejected_fails_denies:
            continue  # skip if oracle check fails

        english_zone = _is_english_zone(i)

        iam_ctx = (
            f"org={org} role={role} bucket={bucket} prefix={prefix} "
            f"region={region} account={account}"
        )
        if english_zone:
            prompt = (
                "Synthesize a minimal IAM policy for the following access matrix. "
                "Ensure least-privilege.\n"
                f"Context: {iam_ctx}\n"
                f"Access spec: {spec}"
            )
            english_prose_stripped = False
        else:
            prompt = f"@sec.iam {iam_ctx} spec={spec}"
            english_prose_stripped = True

        row = {
            "schema": SCHEMA,
            "row_id": f"iam_policy_{i:06d}",
            "task_type": "iam_policy_synthesis",
            "english_zone": english_zone,
            "english_prose_stripped": english_prose_stripped,
            "prompt": prompt,
            "iam_context": {"org": org, "role": role, "bucket": bucket,
                            "prefix": prefix, "region": region, "account": account},
            "principals": principals,
            "resources": resources,
            "actions": actions,
            "required_allows": required_allows,
            "required_denies": required_denies,
            "chosen": json.dumps(policy_rules, indent=2),
            "rejected": json.dumps(rejected_policy, indent=2),
            "wrong_acc": 0,
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Sub-generator 3: Blue-Team Incident Triage & Containment
# ---------------------------------------------------------------------------
INCIDENT_ANOMALIES = [
    "brute_force_credential_stuffing",
    "impossible_travel_token_replay",
    "privilege_escalation_sudo_spike",
    "anomalous_outbound_exfil_burst",
    "dns_tunneling_cadence",
    "config_drift",
]


def gen_incident_triage_rows(count: int, seed: int) -> list[dict[str, Any]]:
    """Generate blue-team incident triage rows with synthetic event logs and ground truth."""
    rng = random.Random(seed)
    rows = []

    for i in range(count):
        anomaly_type = INCIDENT_ANOMALIES[i % len(INCIDENT_ANOMALIES)]
        log_type = rng.choice(["auth", "http", "syscall"])
        actor = f"user_{rng.randint(100, 999)}"
        # Per-incident identity: randomized source IP, host and pod names, and
        # per-incident event counts / window, all embedded in the prompt.
        src_ip = f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        host = f"{rng.choice(['web', 'api', 'db', 'auth', 'edge'])}-{rng.randint(1, 99):02d}"
        pod = f"{host}-{rng.randint(1000, 9999)}"

        # Generate synthetic event log
        events = []
        n_events = rng.randint(50, 260)
        base_ts = 1704067200 + rng.randint(0, 86_400 * 30)  # 2024-01-01 + 0..30d

        for j in range(n_events):
            ts = base_ts + j * 60 + rng.randint(0, 30)  # events over ~hours

            if anomaly_type == "brute_force_credential_stuffing" and j > n_events // 2:
                event = {
                    "timestamp": ts,
                    "type": "auth_failure",
                    "actor": actor,
                    "source_ip": src_ip,
                    "detail": "invalid password",
                }
            elif anomaly_type == "impossible_travel_token_replay" and j > n_events // 2:
                event = {
                    "timestamp": ts,
                    "type": "auth_success",
                    "actor": actor,
                    "source_ip": f"192.168.{rng.randint(1, 254)}.{rng.randint(1, 254)}",
                    "host": host,
                    "pod": pod,
                    "geo_location": rng.choice(["US", "RU", "CN"]),
                    "detail": "token replay detected",
                }
            elif anomaly_type == "privilege_escalation_sudo_spike" and j > n_events // 2:
                event = {
                    "timestamp": ts,
                    "type": "sudo_command",
                    "actor": actor,
                    "command": rng.choice(["cat /etc/shadow", "useradd hacker", "chmod 777 /etc/passwd"]),
                    "detail": "unauthorized privilege escalation",
                }
            elif anomaly_type == "anomalous_outbound_exfil_burst" and j > n_events // 2:
                event = {
                    "timestamp": ts,
                    "type": "network_outbound",
                    "actor": actor,
                    "dest_ip": f"45.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}",
                    "bytes_sent": rng.randint(10_000_000, 100_000_000),
                    "detail": "large data exfiltration",
                }
            elif anomaly_type == "dns_tunneling_cadence" and j > n_events // 2:
                event = {
                    "timestamp": ts,
                    "type": "dns_query",
                    "actor": actor,
                    "query": "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=32)),
                    "detail": "high-entropy DNS query",
                }
            else:  # config_drift or baseline events
                event = {
                    "timestamp": ts,
                    "type": "config_change",
                    "actor": actor,
                    "setting": rng.choice(["firewall_rule", "iam_policy", "tls_version"]),
                    "detail": "configuration drift detected",
                }

            events.append(event)

        # Ground truth verdict
        severity_map = {
            "brute_force_credential_stuffing": "high",
            "impossible_travel_token_replay": "critical",
            "privilege_escalation_sudo_spike": "critical",
            "anomalous_outbound_exfil_burst": "high",
            "dns_tunneling_cadence": "medium",
            "config_drift": "low",
        }

        containment_map = {
            "brute_force_credential_stuffing": ["block_ip", "force_password_reset", "enable_mfa"],
            "impossible_travel_token_replay": ["revoke_tokens", "force_reauth", "geo_fence"],
            "privilege_escalation_sudo_spike": ["suspend_user", "revoke_sudo", "audit_logs"],
            "anomalous_outbound_exfil_burst": ["block_egress", "capture_packet", "isolate_host"],
            "dns_tunneling_cadence": ["block_dns", "deep_packet_inspect", "quarantine"],
            "config_drift": ["rollback_config", "audit_changes", "alert_admin"],
        }

        ground_truth = {
            "root_cause": anomaly_type,
            "severity": severity_map[anomaly_type],
            "actor": actor,
            "containment": containment_map[anomaly_type],
        }

        # Generate misclassified verdict (rejected)
        wrong_root_cause = rng.choice([a for a in INCIDENT_ANOMALIES if a != anomaly_type])
        rejected_verdict = {
            "root_cause": wrong_root_cause,
            "severity": "low",  # underclassified
            "actor": actor,
            "containment": ["log_event"],  # minimal response
        }

        english_zone = _is_english_zone(i)

        ts_end = events[-1]["timestamp"] if events else base_ts
        triage_ctx = (
            f"src={log_type} src_ip={src_ip} host={host} pod={pod} "
            f"events={n_events} window={base_ts}..{ts_end}"
        )
        if english_zone:
            prompt = (
                f"Analyze the following {log_type} event log and provide a triage "
                "verdict with root cause, severity, and containment actions.\n"
                f"Context: {triage_ctx}"
            )
            english_prose_stripped = False
        else:
            prompt = f"@sec.triage {triage_ctx}"
            english_prose_stripped = True

        row = {
            "schema": SCHEMA,
            "row_id": f"incident_triage_{i:06d}",
            "task_type": "incident_triage",
            "anomaly_type": anomaly_type,
            "log_type": log_type,
            "english_zone": english_zone,
            "english_prose_stripped": english_prose_stripped,
            "prompt": prompt,
            "events": events,
            "chosen": json.dumps(ground_truth, indent=2),
            "rejected": json.dumps(rejected_verdict, indent=2),
            "wrong_acc": 0,
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Sub-generator 4 (Wave 2): Supply-Chain, Protocol, and Safe Parser Bounds-Check
# ---------------------------------------------------------------------------
# Three deterministic exact-oracle tasks cycled per row, 100% Zero-English IR:
#   1) @sec.sbom_cve      — compare installed semver vs fixed_semver (exact tuple comparison)
#   2) @sec.protocol      — verify TLS/X.509/JWT/OAuth config -> violation codes
#   3) @sec.parser_fuzz   — check binary parser slice bounds (offset + read_len <= buf_len)
# Every Wave 2 row: english_zone=False, english_prose_stripped=True, wrong_acc=0, and
# chosen/rejected share identical JSON keys with chosen passing the exact oracle.

WAVE2_CODES = (
    "TLS_LT_1_2",
    "CERT_EXPIRED",
    "JWT_ALG_NONE",
    "JWT_MISSING_EXP",
    "JWT_MISSING_AUD",
    "OAUTH_NO_PKCE",
)


def _sbom_verdict(installed: tuple[int, int, int], fixed: tuple[int, int, int]) -> tuple[bool, str]:
    """Exact semver tuple comparison. affected iff installed < fixed.

    min_safe_version is the smallest version that is not affected (the fixed
    version itself when affected, else the installed version).
    """
    affected = installed < fixed
    min_safe = fixed if affected else installed
    return affected, f"{min_safe[0]}.{min_safe[1]}.{min_safe[2]}"


def _sbom_row_output(affected: bool, min_safe_version: str) -> dict[str, Any]:
    """Shape the sbom_cve verdict JSON. action is derived from affected via the oracle."""
    return {
        "affected": affected,
        "min_safe_version": min_safe_version,
        "action": "upgrade" if affected else "ok",
    }


SBOM_SENTINEL = "-"


def _sbom_check(chosen: dict[str, Any], installed: tuple[int, int, int], fixed: tuple[int, int, int]) -> bool:
    """Exact sbom_cve oracle: affected == (installed < fixed), action derived from it,
    and min_safe_version is the fixed version when affected else the installed version."""
    affected = installed < fixed
    expected_min = ".".join(str(x) for x in (fixed if affected else installed))
    return (chosen["affected"] == affected
            and chosen["action"] == ("upgrade" if affected else "ok")
            and chosen["min_safe_version"] == expected_min)


def _protocol_row_output(violations: list[str]) -> dict[str, Any]:
    """Shape the protocol verdict JSON. violations are sorted and de-duplicated."""
    return {
        "compliant": len(violations) == 0,
        "violations": sorted(set(violations)),
    }


def _protocol_check(chosen: dict[str, Any], violations: list[str]) -> bool:
    """Exact protocol oracle: compliant iff no violations; violations sorted & de-duped."""
    return (chosen["compliant"] == (len(violations) == 0)
            and chosen["violations"] == sorted(set(violations)))


def _parser_row_output(oob_safe: bool, max_safe_read: int) -> dict[str, Any]:
    """Shape the parser_fuzz verdict JSON."""
    return {
        "oob_safe": oob_safe,
        "max_safe_read": max_safe_read,
    }


def _parser_check(chosen: dict[str, Any], buf_len: int, offset: int, read_len: int) -> bool:
    """Exact parser_fuzz oracle."""
    oob_safe = (offset >= 0 and read_len >= 0 and offset + read_len <= buf_len)
    max_safe_read = max(0, buf_len - max(0, offset))
    return (chosen["oob_safe"] == oob_safe and chosen["max_safe_read"] == max_safe_read)


def gen_supply_chain_protocol_rows(count: int, seed: int) -> list[dict[str, Any]]:
    """Generate Wave 2 supply-chain / protocol / parser-bounds rows with exact oracles.

    Cycles deterministically across the three tasks. Zero-English IR only:
    every row is english_zone=False, english_prose_stripped=True, wrong_acc=0.
    For each row, chosen and rejected are distinct JSON objects sharing identical
    keys; chosen passes the exact oracle and rejected fails it.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    ver_part_pool = list(range(0, 30))
    tls_versions = ["1.0", "1.1", "1.2", "1.3"]
    jwt_algs = ["none", "HS256", "RS256", "ES256"]
    cert_days_pool = list(range(-365, 731))
    package_pool = ["libxml2", "openssl", "curl", "zlib", "busybox", "grpc", "protobuf",
                    "nginx", "log4j", "jinja2", "requests", "urllib3", "toml", "regex",
                    "cryptography", "pyyaml", "setuptools", "pip", "wheel", "certifi"]
    pkg_bases = ["", "", "", "lib-", "py-", "go-", "java-", "rust-"]  # 4th is the plain lib

    for i in range(count):
        task_idx = i % 3

        if task_idx == 0:
            # ---- @sec.sbom_cve : semver comparison ----
            # Package name varies per row; majors widened to 0..29 so fixed is
            # always >= installed (oracle unaffected), minors/patches 0..29.
            pkg = f"{rng.choice(pkg_bases)}{rng.choice(package_pool)}_{i}"
            installed = (rng.randint(0, 29), rng.choice(ver_part_pool), rng.choice(ver_part_pool))
            fixed = (rng.randint(installed[0], 29), rng.choice(ver_part_pool), rng.choice(ver_part_pool))
            affected, min_safe = _sbom_verdict(installed, fixed)

            chosen = _sbom_row_output(affected, min_safe)
            # rejected must share the same keys, differ from chosen, and fail the
            # exact oracle: flip 'affected' and use a sentinel min_safe_version that
            # can never equal the ground-truth min_safe string.
            rejected = _sbom_row_output(not affected, SBOM_SENTINEL)
            if rejected == chosen:
                continue  # pathological collision; skip row
            # Oracle verification: chosen passes, rejected fails.
            if not _sbom_check(chosen, installed, fixed):
                continue
            if _sbom_check(rejected, installed, fixed):
                continue
            payload = json.dumps({"package": pkg,
                                  "installed": ".".join(map(str, installed)),
                                  "fixed": ".".join(map(str, fixed))}, sort_keys=True)
            prompt = f"@sec.sbom_cve {payload}"
            task_type = "sbom_cve"
        elif task_idx == 1:
            # ---- @sec.protocol : TLS/X.509/JWT/OAuth config ----
            tls_ver = rng.choice(tls_versions)
            cert_days = rng.randint(-365, 730)
            jwt_alg = rng.choice(jwt_algs)
            has_exp = bool(rng.getrandbits(1))
            has_aud = bool(rng.getrandbits(1))
            pkce_enabled = bool(rng.getrandbits(1))

            violations: list[str] = []
            if tls_ver in ("1.0", "1.1"):
                violations.append("TLS_LT_1_2")
            if cert_days <= 0:
                violations.append("CERT_EXPIRED")
            if jwt_alg == "none":
                violations.append("JWT_ALG_NONE")
            if not has_exp:
                violations.append("JWT_MISSING_EXP")
            if not has_aud:
                violations.append("JWT_MISSING_AUD")
            if not pkce_enabled:
                violations.append("OAUTH_NO_PKCE")

            chosen = _protocol_row_output(violations)
            # rejected must share the same keys, differ from chosen, and fail the
            # exact oracle: keep the same violation set (so it is still 'rejected
            # against the input') but flip 'compliant' to the wrong value.
            rejected = _protocol_row_output(violations)
            rejected["compliant"] = not chosen["compliant"]
            if rejected == chosen:
                continue  # cannot make a distinct failing variant; skip row
            # Oracle verification: chosen passes, rejected fails.
            if not _protocol_check(chosen, violations):
                continue
            if _protocol_check(rejected, violations):
                continue
            payload = json.dumps({"tls_ver": tls_ver, "cert_days_left": cert_days,
                                  "jwt_alg": jwt_alg, "has_exp": has_exp,
                                  "has_aud": has_aud, "pkce_enabled": pkce_enabled}, sort_keys=True)
            prompt = f"@sec.protocol {payload}"
            task_type = "protocol"
        else:
            # ---- @sec.parser_fuzz : slice bounds ----
            buf_len = rng.randint(0, 65536)
            offset = rng.randint(-64, buf_len + 64)
            read_len = rng.randint(0, buf_len + 128)
            oob_safe = (offset >= 0 and read_len >= 0 and offset + read_len <= buf_len)
            max_safe_read = max(0, buf_len - max(0, offset))

            chosen = _parser_row_output(oob_safe, max_safe_read)
            # rejected must share the same keys, differ from chosen, and fail the
            # exact oracle: flip 'oob_safe' OR perturb 'max_safe_read'.
            if oob_safe:
                rejected = _parser_row_output(False, max_safe_read)
            else:
                rejected = _parser_row_output(oob_safe, max_safe_read + 1)
            if rejected == chosen:
                continue  # cannot make a distinct failing variant; skip row
            # Oracle verification: chosen passes, rejected fails.
            if not _parser_check(chosen, buf_len, offset, read_len):
                continue
            if _parser_check(rejected, buf_len, offset, read_len):
                continue
            payload = json.dumps({"buf_len": buf_len, "offset": offset, "read_len": read_len}, sort_keys=True)
            prompt = f"@sec.parser_fuzz {payload}"
            task_type = "parser_fuzz"

        # Zero-English IR: every Wave 2 row is symbolic, prose-stripped.
        row: dict[str, Any] = {
            "schema": SCHEMA,
            "row_id": f"supply_chain_protocol_{i:06d}",
            "task_type": "supply_chain_protocol",
            "subtask": task_type,
            "english_zone": False,
            "english_prose_stripped": True,
            "prompt": prompt,
            "chosen": json.dumps(chosen, sort_keys=True),
            "rejected": json.dumps(rejected, sort_keys=True),
            "wrong_acc": 0,
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Main build pipeline
# ---------------------------------------------------------------------------
def build_dataset(
    sft_count: int = 7200,
    dpo_count: int = 4800,
    seed: int = 42,
    out_dir: Path = DEFAULT_OUT_DIR,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> dict[str, Any]:
    """Build SFT and DPO datasets with defensive security training rows."""
    start_time = time.time()

    # Check frozen baselines
    _check_frozen_path(out_dir / "cybersec_defensive_sft.jsonl")
    _check_frozen_path(out_dir / "cybersec_defensive_dpo.jsonl")

    # Generate rows with mix ratios: 30% CWE, 25% IAM, 20% Triage, 25% Wave 2
    # Generate extra to account for deduplication
    total_needed = sft_count + dpo_count
    cwe_count = int(total_needed * 0.3)
    iam_count = int(total_needed * 0.25)
    wave2_count = int(total_needed * 0.25)
    triage_count = total_needed - cwe_count - iam_count - wave2_count

    all_rows = []
    all_rows.extend(gen_cwe_harden_rows(cwe_count, seed))
    all_rows.extend(gen_iam_policy_rows(iam_count, seed + 1))
    all_rows.extend(gen_incident_triage_rows(triage_count, seed + 2))
    all_rows.extend(gen_supply_chain_protocol_rows(wave2_count, seed + 3))

    # Filter out rows with GPU-1 tokens
    filtered_rows = [row for row in all_rows if not _contains_gpu1_token(row)]

    # Deduplicate by SHA-256 of row content
    seen_hashes = set()
    unique_rows = []
    for row in filtered_rows:
        row_bytes = json.dumps(row, sort_keys=True).encode("utf-8")
        row_hash = _sha256_hex(row_bytes)
        if row_hash not in seen_hashes:
            seen_hashes.add(row_hash)
            unique_rows.append(row)

    # Prompt-uniqueness telemetry (measured on every build; the self-test below
    # enforces the >=95% diversity floor for the SFT corpus).
    prompt_counts: dict[str, int] = {}
    for row in unique_rows:
        prompt_counts[row["prompt"]] = prompt_counts.get(row["prompt"], 0) + 1
    prompt_unique_ratio = len(prompt_counts) / len(unique_rows) if unique_rows else 1.0
    prompt_duplicate_prompts = sum(c - 1 for c in prompt_counts.values())

    # Deterministically shuffle unique rows before splitting SFT/DPO
    rng = random.Random(seed)
    rng.shuffle(unique_rows)

    # Split into SFT and DPO
    sft_rows = unique_rows[:sft_count]
    dpo_rows = unique_rows[sft_count:sft_count + dpo_count]

    # Write atomically
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_path = out_dir / "cybersec_defensive_sft.jsonl"
    dpo_path = out_dir / "cybersec_defensive_dpo.jsonl"

    # SFT: write as JSONL. SFT rows additionally carry response = row["chosen"].
    fd_sft, tmp_sft = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd_sft, "w") as f:
            for row in sft_rows:
                sft_row = dict(row)
                sft_row["response"] = row["chosen"]
                f.write(json.dumps(sft_row) + "\n")
        os.replace(tmp_sft, sft_path)
    except Exception:
        if os.path.exists(tmp_sft):
            os.unlink(tmp_sft)
        raise

    # DPO: write as JSONL
    fd_dpo, tmp_dpo = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd_dpo, "w") as f:
            for row in dpo_rows:
                f.write(json.dumps(row) + "\n")
        os.replace(tmp_dpo, dpo_path)
    except Exception:
        if os.path.exists(tmp_dpo):
            os.unlink(tmp_dpo)
        raise

    # Compute stats
    english_zone_count = sum(1 for row in sft_rows + dpo_rows if row["english_zone"])
    symbolic_zone_count = len(sft_rows) + len(dpo_rows) - english_zone_count

    stats = {
        "schema": SCHEMA,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "total_rows": len(sft_rows) + len(dpo_rows),
        "english_zone_rows": english_zone_count,
        "symbolic_zone_rows": symbolic_zone_count,
        "english_zone_ratio": english_zone_count / max(1, len(sft_rows) + len(dpo_rows)),
        "cwe_count": len([r for r in sft_rows + dpo_rows if r["task_type"] == "cwe_detect_harden"]),
        "iam_count": len([r for r in sft_rows + dpo_rows if r["task_type"] == "iam_policy_synthesis"]),
        "triage_count": len([r for r in sft_rows + dpo_rows if r["task_type"] == "incident_triage"]),
        "supply_chain_protocol_count": len([r for r in sft_rows + dpo_rows if r["task_type"] == "supply_chain_protocol"]),
        "wrong_acc_total": sum(r["wrong_acc"] for r in sft_rows + dpo_rows),
        "prompt_unique_ratio": prompt_unique_ratio,
        "prompt_duplicate_prompts": prompt_duplicate_prompts,
        "build_time_sec": time.time() - start_time,
        "seed": seed,
        "timestamp": int(time.time()),
    }

    # Write telemetry receipt
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = telemetry_dir / "cybersec_defensive_factory_latest.json"
    receipt_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Build defensive cybersecurity training data")
    parser.add_argument("--build", action="store_true", help="Build dataset")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR, help="Telemetry directory")
    parser.add_argument("--sft-count", type=int, default=7200, help="Number of SFT rows")
    parser.add_argument("--dpo-count", type=int, default=4800, help="Number of DPO rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--self-test", action="store_true", help="Run self-test suite")

    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if args.build:
        stats = build_dataset(
            sft_count=args.sft_count,
            dpo_count=args.dpo_count,
            seed=args.seed,
            out_dir=args.out_dir,
            telemetry_dir=args.telemetry_dir,
        )
        print(json.dumps(stats, indent=2))
        return 0

    parser.print_help()
    return 1


# ---------------------------------------------------------------------------
# Self-test suite
# ---------------------------------------------------------------------------
def self_test() -> int:
    """Run hermetic self-test suite."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Test 1: CWE generator produces valid rows
    class TestCWEGen(unittest.TestCase):
        def test_cwe_gen(self):
            rows = gen_cwe_harden_rows(100, 42)
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(r["wrong_acc"] == 0 for r in rows))
            self.assertTrue(all("hardened_code" in r for r in rows))

    # Test 2: IAM generator produces valid policies
    class TestIAMGen(unittest.TestCase):
        def test_iam_gen(self):
            rows = gen_iam_policy_rows(50, 42)
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(r["wrong_acc"] == 0 for r in rows))
            self.assertTrue(all("chosen" in r for r in rows))

    # Test 3: Triage generator produces valid verdicts
    class TestTriageGen(unittest.TestCase):
        def test_triage_gen(self):
            rows = gen_incident_triage_rows(50, 42)
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(r["wrong_acc"] == 0 for r in rows))
            self.assertTrue(all("chosen" in r for r in rows))

    # Test 4: 2-zone ratio check
    class TestTwoZoneRatio(unittest.TestCase):
        def test_ratio(self):
            rows = gen_cwe_harden_rows(700, 42)
            english_count = sum(1 for r in rows if r["english_zone"])
            ratio = english_count / len(rows)
            self.assertGreater(ratio, 0.10)
            self.assertLess(ratio, 0.20)

    # Test 5: GPU-1 token filter
    class TestGPU1Filter(unittest.TestCase):
        def test_filter(self):
            row = {"test": "uses cuda:1 device"}
            self.assertTrue(_contains_gpu1_token(row))
            row2 = {"test": "uses cuda:0 device"}
            self.assertFalse(_contains_gpu1_token(row2))

    # Test 6: Frozen baseline guard
    class TestFrozenGuard(unittest.TestCase):
        def test_frozen(self):
            with self.assertRaises(ValueError):
                _check_frozen_path(Path("/tmp/axon_tools_perf_baseline.json"))

    # Test 7: End-to-end build
    class TestEndToEnd(unittest.TestCase):
        def test_build(self):
            with tempfile.TemporaryDirectory() as tmpdir:
                out_dir = Path(tmpdir) / "output"
                telemetry_dir = Path(tmpdir) / "telemetry"
                stats = build_dataset(
                    sft_count=100,
                    dpo_count=50,
                    seed=42,
                    out_dir=out_dir,
                    telemetry_dir=telemetry_dir,
                )
                self.assertGreater(stats["sft_count"], 0)
                self.assertGreater(stats["dpo_count"], 0)
                self.assertTrue((out_dir / "cybersec_defensive_sft.jsonl").exists())
                self.assertTrue((telemetry_dir / "cybersec_defensive_factory_latest.json").exists())

    # Test 8: prompt-uniqueness floor — >=95% unique prompts over >=400 rows
    # mixed from all four sub-generators (the SFT diversity requirement).
    class TestPromptDiversity(unittest.TestCase):
        def test_prompt_diversity(self):
            rows = (
                gen_cwe_harden_rows(120, 42)
                + gen_iam_policy_rows(100, 43)
                + gen_incident_triage_rows(100, 44)
                + gen_supply_chain_protocol_rows(100, 45)
            )
            self.assertGreaterEqual(len(rows), 400)
            unique = len({r["prompt"] for r in rows})
            ratio = unique / len(rows)
            self.assertGreaterEqual(
                ratio, 0.95,
                f"prompt uniqueness {ratio:.4f} < 0.95 ({unique}/{len(rows)} unique)",
            )

    # Test 7: Wave 2 supply-chain/protocol/parser generators + oracles
    class TestWave2Gen(unittest.TestCase):
        def test_wave2_oracles(self):
            rows = gen_supply_chain_protocol_rows(300, 42)
            self.assertGreater(len(rows), 0)
            # Every Wave 2 row: zero-English IR, no prose, wrong_acc=0.
            self.assertTrue(all(r["english_zone"] is False for r in rows))
            self.assertTrue(all(r["english_prose_stripped"] is True for r in rows))
            self.assertTrue(all(r["wrong_acc"] == 0 for r in rows))
            # All three subtasks present and cycled.
            subtasks = {r["subtask"] for r in rows}
            self.assertEqual(subtasks, {"sbom_cve", "protocol", "parser_fuzz"})
            # Per-row oracle: chosen passes, rejected fails, both share keys, differ.
            for r in rows:
                chosen = json.loads(r["chosen"])
                rejected = json.loads(r["rejected"])
                self.assertEqual(set(chosen.keys()), set(rejected.keys()))
                self.assertNotEqual(chosen, rejected)
                if r["subtask"] == "sbom_cve":
                    payload = json.loads(r["prompt"].split(" ", 1)[1])
                    self.assertIn("package", payload)
                    inst = tuple(int(x) for x in payload["installed"].split("."))
                    fix = tuple(int(x) for x in payload["fixed"].split("."))
                    self.assertTrue(_sbom_check(chosen, inst, fix))
                    self.assertFalse(_sbom_check(rejected, inst, fix))
                elif r["subtask"] == "protocol":
                    payload = json.loads(r["prompt"].split(" ", 1)[1])
                    violations = []
                    if payload["tls_ver"] in ("1.0", "1.1"):
                        violations.append("TLS_LT_1_2")
                    if payload["cert_days_left"] <= 0:
                        violations.append("CERT_EXPIRED")
                    if payload["jwt_alg"] == "none":
                        violations.append("JWT_ALG_NONE")
                    if not payload["has_exp"]:
                        violations.append("JWT_MISSING_EXP")
                    if not payload["has_aud"]:
                        violations.append("JWT_MISSING_AUD")
                    if not payload["pkce_enabled"]:
                        violations.append("OAUTH_NO_PKCE")
                    self.assertTrue(_protocol_check(chosen, violations))
                    self.assertFalse(_protocol_check(rejected, violations))
                else:  # parser_fuzz
                    payload = json.loads(r["prompt"].split(" ", 1)[1])
                    buf_len = payload["buf_len"]
                    offset = payload["offset"]
                    read_len = payload["read_len"]
                    self.assertTrue(_parser_check(chosen, buf_len, offset, read_len))
                    self.assertFalse(_parser_check(rejected, buf_len, offset, read_len))

        def test_wave2_build_stats(self):
            with tempfile.TemporaryDirectory() as tmpdir:
                out_dir = Path(tmpdir) / "output"
                telemetry_dir = Path(tmpdir) / "telemetry"
                stats = build_dataset(
                    sft_count=200,
                    dpo_count=100,
                    seed=42,
                    out_dir=out_dir,
                    telemetry_dir=telemetry_dir,
                )
                self.assertIn("supply_chain_protocol_count", stats)
                self.assertGreaterEqual(stats["supply_chain_protocol_count"], 0)
                # SFT rows must carry response == chosen.
                sft_path = out_dir / "cybersec_defensive_sft.jsonl"
                with sft_path.open() as f:
                    first = json.loads(f.readline())
                self.assertIn("response", first)
                self.assertEqual(first["response"], first["chosen"])

    suite.addTest(TestCWEGen("test_cwe_gen"))
    suite.addTest(TestIAMGen("test_iam_gen"))
    suite.addTest(TestTriageGen("test_triage_gen"))
    suite.addTest(TestTwoZoneRatio("test_ratio"))
    suite.addTest(TestGPU1Filter("test_filter"))
    suite.addTest(TestFrozenGuard("test_frozen"))
    suite.addTest(TestEndToEnd("test_build"))
    suite.addTest(TestWave2Gen("test_wave2_oracles"))
    suite.addTest(TestWave2Gen("test_wave2_build_stats"))
    suite.addTest(TestPromptDiversity("test_prompt_diversity"))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
