#!/usr/bin/env bash
# Wave V5 — Options A + C + D Live Vertical Integration Gauntlet
# Strictly non-destructive: isolated temp dirs, 127.0.0.1 ephemeral ports, --disable-gpu,
# trap cleanup for zero orphan processes, GPU 1 (cere-t4.service) strictly untouched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AXOND_BIN="${AXOND_BIN:-/usr/local/bin/axond}"
AXONCTL_BIN="${AXONCTL_BIN:-/usr/local/bin/axonctl}"
CHROME_BIN="$(command -v google-chrome || command -v chromium || true)"
WESTON_BIN="$(command -v weston || true)"

TMP_DIR="$(mktemp -d /tmp/axon_vertical_acd.XXXXXX)"
AXOND_PID=""
WESTON_PID=""

cleanup() {
  if [[ -n "$AXOND_PID" ]]; then
    kill -TERM "$AXOND_PID" 2>/dev/null || true
    wait "$AXOND_PID" 2>/dev/null || true
  fi
  if [[ -n "$WESTON_PID" ]]; then
    kill -TERM "$WESTON_PID" 2>/dev/null || true
    wait "$WESTON_PID" 2>/dev/null || true
  fi
  rm -rf --one-file-system "$TMP_DIR"
}
trap cleanup EXIT

echo "=== 0. Safety Pre-Check ==="
CERE_STATE="$(systemctl is-active cere-t4.service || true)"
[[ "$CERE_STATE" == "active" ]] || { echo "FAIL: cere-t4.service is $CERE_STATE" >&2; exit 1; }
echo "cere-t4.service: active"

echo "=== 1. Real Firecracker KVM PID-1 MicroVM Boot Proof ==="
if [[ -x "$REPO_ROOT/os/tests/boot_firecracker.sh" ]] && command -v firecracker >/dev/null 2>&1; then
  bash "$REPO_ROOT/os/tests/boot_firecracker.sh"
  ! pgrep -x firecracker >/dev/null 2>&1 || { echo "FAIL: orphan firecracker process" >&2; exit 1; }
  echo "FIRECRACKER_KVM_BOOT_PASS"
else
  echo "SKIP: firecracker unavailable"
fi

echo "=== 2. Real Isolated Headless Wayland Session (weston --backend=headless) ==="
if [[ -n "$WESTON_BIN" ]]; then
  XDG_DIR="$TMP_DIR/xdg"
  mkdir -p "$XDG_DIR"
  chmod 0700 "$XDG_DIR"
  XDG_RUNTIME_DIR="$XDG_DIR" "$WESTON_BIN" --backend=headless --socket=axon-wayland-0 >/dev/null 2>&1 &
  WESTON_PID="$!"
  for _ in $(seq 1 40); do
    [[ -S "$XDG_DIR/axon-wayland-0" ]] && break
    sleep 0.05
  done
  [[ -S "$XDG_DIR/axon-wayland-0" ]] || { echo "FAIL: headless wayland socket not created" >&2; exit 1; }
  kill -TERM "$WESTON_PID" 2>/dev/null || true
  wait "$WESTON_PID" 2>/dev/null || true
  WESTON_PID=""
  echo "HEADLESS_WAYLAND_PASS"
else
  echo "SKIP: weston unavailable"
fi

echo "=== 3. Live axond + Option D Unified Desktop Shell + WAL-Backed 9 Apps API ==="
mkdir -p "$TMP_DIR/seed" "$TMP_DIR/wal"
echo "axon vertical verification" > "$TMP_DIR/seed/readme.md"
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

AXON_MC_WAL_DIR="$TMP_DIR/wal" "$AXOND_BIN" \
  --root "$TMP_DIR/root" \
  --seed "$TMP_DIR/seed" \
  --socket "$TMP_DIR/axond.sock" \
  --mc-bind "127.0.0.1:${PORT}" >/dev/null 2>&1 &
AXOND_PID="$!"

for _ in $(seq 1 60); do
  [[ -f "$TMP_DIR/root/mc_server.token" ]] && break
  sleep 0.05
done
[[ -f "$TMP_DIR/root/mc_server.token" ]] || { echo "FAIL: mc_server.token missing" >&2; exit 1; }
TOK="$(cat "$TMP_DIR/root/mc_server.token")"

python3 - "$PORT" "$TOK" <<'PY'
import sys, json, urllib.request, urllib.error

port, tok = sys.argv[1], sys.argv[2]
base = f"http://127.0.0.1:{port}"
hdr = {"Authorization": f"Bearer {tok}"}

# 401 unauthenticated
try:
    urllib.request.urlopen(f"{base}/api/apps/surfaces", timeout=3)
    raise SystemExit("FAIL: unauthenticated /api/apps/surfaces succeeded")
except urllib.error.HTTPError as e:
    assert e.code == 401

# 9 interactive surfaces
with urllib.request.urlopen(urllib.request.Request(f"{base}/api/apps/surfaces", headers=hdr), timeout=3) as r:
    data = json.loads(r.read().decode())
    assert data["ok"] is True and data["count"] == 9

# WAL note write + read
post_req = urllib.request.Request(
    f"{base}/api/apps/notes",
    data=json.dumps({"note_id": "v5-1", "title": "Vertical Pass", "body": "WAL durable"}).encode(),
    headers={**hdr, "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(post_req, timeout=3) as r:
    pr = json.loads(r.read().decode())
    assert pr["ok"] is True and pr["seq"] >= 1

with urllib.request.urlopen(urllib.request.Request(f"{base}/api/apps/notes", headers=hdr), timeout=3) as r:
    nr = json.loads(r.read().decode())
    assert any(n["note_id"] == "v5-1" for n in nr["notes"])

# Path traversal blocked fail-closed (403)
try:
    urllib.request.urlopen(urllib.request.Request(f"{base}/api/apps/files?sub=..", headers=hdr), timeout=3)
    raise SystemExit("FAIL: path traversal allowed")
except urllib.error.HTTPError as e:
    assert e.code == 403

# Vault / PIM / Browser / Shield DPI
for ep in ["/api/apps/vault", "/api/apps/pim", "/api/apps/browser", "/api/shield/dpi"]:
    with urllib.request.urlopen(urllib.request.Request(f"{base}{ep}", headers=hdr), timeout=3) as r:
        assert r.status == 200
        d = json.loads(r.read().decode())
        assert d["ok"] is True

print("LIVE_OPTION_D_API_AND_WAL_PASS")
PY

echo "=== 4. Real Headless Google Chrome DOM Render of Option D Unified Desktop Shell ==="
if [[ -n "$CHROME_BIN" ]]; then
  DOM="$("$CHROME_BIN" \
    --headless=new \
    --no-sandbox \
    --disable-gpu \
    --disable-dev-shm-usage \
    --user-data-dir="$TMP_DIR/chrome-profile" \
    --virtual-time-budget=3000 \
    --dump-dom "http://127.0.0.1:${PORT}/shell#token=${TOK}" 2>/dev/null)"
  for marker in "AXON OS // UNIFIED SHELL" "axon.notes" "axon.files" "axon.edit" "axon.vault" "axon.capture" "axon.preview" "axon.pim" "axon.browser" "axon.companion" "Connected"; do
    grep -q "$marker" <<<"$DOM" || { echo "FAIL: Chrome DOM missing marker '$marker'" >&2; exit 1; }
  done
  echo "HEADLESS_CHROME_OPTION_D_SHELL_PASS"
else
  echo "SKIP: chrome unavailable"
fi

echo "=== 5. Live Option C Shield / Mesh / eBPF / Doctor CLI Verification ==="
"$AXONCTL_BIN" verify-bpf "$REPO_ROOT/dist/v0.3.0/axon_shield_lsm.bpf.o" | grep -q '"btf_core_ready": true'
"$AXONCTL_BIN" shield suricata-check --builtin | grep -q '"rule_count": 8'
"$AXONCTL_BIN" shield magic-dns gpumaster.axon.mesh | grep -q '100.64.0.1'
"$AXONCTL_BIN" shield magic-dns malware-c2.example | grep -q 'Blocked'
"$AXONCTL_BIN" shield stun-probe | grep -q '"ok": true'
"$AXONCTL_BIN" doctor --standalone | grep -q '"compliance_pct": 100.0'

echo "=== 6. Safety Post-Check ==="
[[ "$(systemctl is-active cere-t4.service)" == "active" ]] || { echo "FAIL: cere-t4.service degraded" >&2; exit 1; }
echo "WAVE_V5_VERTICAL_ACD_GAUNTLET_PASS"
