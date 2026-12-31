#!/usr/bin/env bash
# Wave L7 — Living OS End-to-End Gauntlet (Covers Items 1-10 + Options A, B, C, D)
# Strictly non-destructive: uses isolated temp workspace + ephemeral port, cleans up via trap.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AXOND_BIN="${AXOND_BIN:-$REPO_ROOT/target/release/axond}"
SHIELD_BIN="${SHIELD_BIN:-$REPO_ROOT/target/release/axon-shield}"
[[ -x "$AXOND_BIN" ]] || AXOND_BIN="/usr/local/bin/axond"
[[ -x "$SHIELD_BIN" ]] || SHIELD_BIN="/usr/local/bin/axon-shield"

TMP_DIR="$(mktemp -d /tmp/axon_living_os_gauntlet.XXXXXX)"
AXOND_PID=""
cleanup() {
  if [[ -n "$AXOND_PID" ]]; then
    kill -TERM "$AXOND_PID" 2>/dev/null || true
    wait "$AXOND_PID" 2>/dev/null || true
  fi
  rm -rf --one-file-system "$TMP_DIR"
}
trap cleanup EXIT

echo "=== 1. Axon Shield Self-Test & Read-Only /proc Live Scan ==="
"$SHIELD_BIN" --self-test
"$SHIELD_BIN" live-scan >/dev/null

echo "=== 2. Portable Tailscale Edge Appliance Self-Test ==="
bash "$REPO_ROOT/os/appliance/axon_edge_appliance.sh" --self-test

echo "=== 3. Reproducible UEFI ISO Builder Self-Test ==="
bash "$REPO_ROOT/os/image/build_iso_repro.sh" --self-test

echo "=== 4. Android Z Fold7 ADB/MVT Bugreport Companion Self-Test ==="
python3 "$REPO_ROOT/os/shield/adb_mvt_companion.py" --self-test

echo "=== 5. Live axond + Authenticated Mission Control HTTP/SSE Server ==="
mkdir -p "$TMP_DIR/seed"
echo "webrtc vaapi latency 0.003ms benchmark" > "$TMP_DIR/seed/bench.md"
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

"$AXOND_BIN" \
  --root "$TMP_DIR/root" \
  --seed "$TMP_DIR/seed" \
  --socket "$TMP_DIR/axond.sock" \
  --mc-bind "127.0.0.1:${PORT}" >/dev/null 2>&1 &
AXOND_PID="$!"

for _ in $(seq 1 50); do
  [[ -f "$TMP_DIR/root/mc_server.token" ]] && break
  sleep 0.05
done
[[ -f "$TMP_DIR/root/mc_server.token" ]] || { echo "FAIL: mc_server.token not created" >&2; exit 1; }
TOK="$(cat "$TMP_DIR/root/mc_server.token")"

python3 - "$PORT" "$TOK" <<'PY'
import sys, urllib.request, urllib.error, json

port, tok = sys.argv[1], sys.argv[2]
base = f"http://127.0.0.1:{port}"

# 1. Unauthenticated /api/snapshot MUST return 401
try:
    urllib.request.urlopen(f"{base}/api/snapshot", timeout=3)
    raise SystemExit("FAIL: unauthenticated /api/snapshot succeeded")
except urllib.error.HTTPError as e:
    assert e.code == 401, f"expected 401, got {e.code}"

# 2. Authenticated /api/snapshot MUST return 200 with live doctor + shield
req = urllib.request.Request(f"{base}/api/snapshot", headers={"Authorization": f"Bearer {tok}"})
with urllib.request.urlopen(req, timeout=3) as r:
    assert r.status == 200
    snap = json.loads(r.read().decode())
    assert snap["schema"] == "axon.os.mc_server/1"
    assert snap["shield"]["siem_chain_valid"] is True

# 3. Authenticated POST /api/shield/quarantine
qreq = urllib.request.Request(
    f"{base}/api/shield/quarantine",
    data=json.dumps({"peer_id": "peer-gauntlet-1", "reason": "live_test"}).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(qreq, timeout=3) as r:
    assert r.status == 200
    qr = json.loads(r.read().decode())
    assert qr["ok"] is True

print("LIVE_MISSION_CONTROL_HTTP_PASS")
PY

echo "WAVE_L7_LIVING_OS_GAUNTLET_PASS"
