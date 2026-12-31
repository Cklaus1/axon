#!/usr/bin/env bash
# Wave S7 — Axon Shield 2-Node Live Fleet Burn-In & All-Capabilities Gauntlet
# Strictly non-destructive: loopback/temp-dir only, zero host kernel/nft mutation,
# GPU 1 (cere-t4.service) strictly untouched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SHIELD_BIN="${SHIELD_BIN:-/usr/local/bin/axon-shield}"
AXONCTL_BIN="${AXONCTL_BIN:-/usr/local/bin/axonctl}"

echo "=== 0. Host Safety Pre-Check ==="
[[ "$(systemctl is-active cere-t4.service || true)" == "active" ]] || { echo "FAIL: cere-t4.service not active" >&2; exit 1; }

echo "=== 1. Verify Local Curated Threat-Intel Feed Pack (SHA-256) ==="
python3 "$REPO_ROOT/os/shield/sync_feeds.py" --verify-local | grep -q '"verified_count": 3'

echo "=== 2. Live Axon Shield CLI & All-Capabilities Self-Tests ==="
"$SHIELD_BIN" --self-test
"$SHIELD_BIN" feeds-check "$REPO_ROOT/os/shield/feeds" | grep -q '"ok": true'
"$SHIELD_BIN" egress-selftest | grep -q '"ok": true'
"$SHIELD_BIN" canary-selftest | grep -q '"ok": true'
"$SHIELD_BIN" nft-plan | grep -q 'table inet axon_shield'
"$SHIELD_BIN" ebpf-plan "$REPO_ROOT/dist/v0.3.0/axon_shield_lsm.bpf.o" | grep -q '"live_attach_allowed": false'
"$SHIELD_BIN" evasion-suite | grep -q '"all_caught": true'
"$SHIELD_BIN" fleet-burnin | grep -q '"ok": true'
"$SHIELD_BIN" stix-export | grep -q '"spec_version": "2.1"'

echo "=== 3. Verify Android Kotlin VpnService Scaffold ==="
[[ -f "$REPO_ROOT/os/android/axon-shield-vpn/AndroidManifest.xml" ]]
[[ -f "$REPO_ROOT/os/android/axon-shield-vpn/build.gradle.kts" ]]
[[ -f "$REPO_ROOT/os/android/axon-shield-vpn/src/main/kotlin/org/axon/shield/AxonShieldVpnService.kt" ]]
grep -q "BIND_VPN_SERVICE" "$REPO_ROOT/os/android/axon-shield-vpn/AndroidManifest.xml"

echo "=== 4. Host Safety Post-Check ==="
[[ "$(systemctl is-active cere-t4.service || true)" == "active" ]] || { echo "FAIL: cere-t4.service degraded" >&2; exit 1; }
echo "AXON_SHIELD_FLEET_BURNIN_GAUNTLET_PASS"
