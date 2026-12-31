#!/usr/bin/env bash
# Wave D6 — Automated Day-1 Human + AI + RSI Desktop Parity Gauntlet
# Verifies Waves D0–D6 end-to-end against live `axond` with zero host mutations,
# zero GPU 1 load, and zero orphan processes.
set -euo pipefail

export PATH="/root/.cargo/bin:$PATH"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# 0. Safety invariant before starting
CERE_BEFORE="$(systemctl is-active cere-t4.service 2>/dev/null || echo unknown)"
if [[ "$CERE_BEFORE" != "active" ]]; then
  echo "GAUNTLET_FAIL: cere-t4.service is not active before run ($CERE_BEFORE)" >&2
  exit 1
fi

# Resolve repo binaries (prefer release if up to date, else build debug bins)
BIN_DIR="$ROOT_DIR/target/release"
if [[ ! -x "$BIN_DIR/axond" || ! -x "$BIN_DIR/axon-sh" || ! -x "$BIN_DIR/axon-launcher" || ! -x "$BIN_DIR/axon-hud" || ! -x "$BIN_DIR/axon-browser" || ! -x "$BIN_DIR/axon-app" ]]; then
  cargo build -p axon-os --features metal --bins --quiet
  BIN_DIR="$ROOT_DIR/target/debug"
fi

AXOND="$BIN_DIR/axond"
AXONCTL="$BIN_DIR/axonctl"
AXON_SH="$BIN_DIR/axon-sh"
AXON_LAUNCHER="$BIN_DIR/axon-launcher"
AXON_HUD="$BIN_DIR/axon-hud"
AXON_BROWSER="$BIN_DIR/axon-browser"
AXON_APP="$BIN_DIR/axon-app"

TMP="$(mktemp -d /tmp/axon_day1_gauntlet.XXXXXX)"
AXOND_PID=""
cleanup() {
  if [[ -n "$AXOND_PID" ]]; then
    kill -TERM "$AXOND_PID" 2>/dev/null || true
    wait "$AXOND_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP"
}
trap cleanup EXIT

SEED="$TMP/seed"
STATE_ROOT="$TMP/root"
SOCK="$TMP/axond.sock"
mkdir -p "$SEED"
cat > "$SEED/fib.ax" <<'AX'
fn fib(n: i64) -> i64 {
  if n <= 1 { return n; }
  return fib(n - 1) + fib(n - 2);
}
fn main() -> i64 {
  println(to_str(fib(10)));
  return 0;
}
AX

# Pick an ephemeral loopback port for Pod Bridge
BRIDGE_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

"$AXOND" --root "$STATE_ROOT" --seed "$SEED" --socket "$SOCK" --warm-pool 2 --pod-bridge "127.0.0.1:${BRIDGE_PORT}" >"$TMP/axond.out" 2>"$TMP/axond.err" &
AXOND_PID=$!

for _ in $(seq 1 150); do
  [[ -S "$SOCK" && -f "$STATE_ROOT/pod_bridge.token" ]] && break
  sleep 0.05
done
if [[ ! -S "$SOCK" ]]; then
  echo "GAUNTLET_FAIL: axond did not bind socket" >&2
  cat "$TMP/axond.err" >&2
  exit 1
fi
BRIDGE_TOKEN="$(cat "$STATE_ROOT/pod_bridge.token")"

echo "[1/11] Wave D0: Read-only hw probe & hw plan"
"$AXONCTL" --socket "$SOCK" hw probe | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["device_count"]>0, d'
"$AXONCTL" --socket "$SOCK" hw plan | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["mode"]=="ubuntu-host-inherit" and len(d["plan_sha256"])==64, d'

echo "[2/11] Wave D1: axon-sh POSIX pipe, @try rm -rf rollback, ? dry-run, @kvm taint + fib.ax"
WORK="$TMP/sh_work"
mkdir -p "$WORK"
printf "safe_payload" > "$WORK/important.txt"
(cd "$WORK" && "$AXON_SH" --socket "$SOCK" --json -c 'printf "axon\n" | tr a-z A-Z') | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["exit_code"]==0 and d["stdout"].strip()=="AXON", d'
(cd "$WORK" && "$AXON_SH" --socket "$SOCK" --json -c '@try rm -rf important.txt') | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["world_diff"]["rolled_back"] and "important.txt" in d["world_diff"]["deleted"], d'
[[ "$(cat "$WORK/important.txt")" == "safe_payload" ]]
(cd "$WORK" && "$AXON_SH" --socket "$SOCK" --json -c '? check disk space') | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["ai_proposal"]["executed"] is False, d'
if [[ -e /dev/kvm ]] && command -v firecracker >/dev/null 2>&1; then
  (cd "$WORK" && "$AXON_SH" --socket "$SOCK" --json -c '@kvm echo KVM_GAUNTLET_OK') | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["exit_code"]==0 and d["stdout"].strip()=="KVM_GAUNTLET_OK" and d["taint"]=="untrusted_external", d'
  if [[ -x "$ROOT_DIR/target/x86_64-unknown-linux-musl/release/axon-run" ]]; then
    (cd "$WORK" && "$AXON_SH" --socket "$SOCK" --json -c '@kvm axon-run fib.ax') | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["exit_code"]==0 and d["stdout"].strip()=="55" and d["taint"]=="untrusted_external", d'
  fi
fi

echo "[3/11] Wave D2: axon-launcher (<25 ms) & axon-hud Waybar JSON"
"$AXON_LAUNCHER" --query "axon" --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["elapsed_ms"]<25.0 and len(d["hits"])>=2, d'
"$AXON_HUD" --socket "$SOCK" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["schema"]=="axon.os.hud/1" and "AXON" in d["text"], d'

echo "[4/11] Wave D2: Agent Room isolation & Super+Escape Panic Kill-Switch"
"$AXONCTL" --socket "$SOCK" desktop room create gauntlet_repo 2 landlock | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["workspace_id"]==2, d'
"$AXONCTL" --socket "$SOCK" desktop room list | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["count"]==1, d'
"$AXONCTL" --socket "$SOCK" desktop panic-kill | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["kill_latch_tripped"] and d["rooms_terminated"]==1 and d["desktop_session_preserved"], d'

echo "[5/11] Wave D2: Suspend/Resume microvm.pool_drain & re-warm"
"$AXONCTL" --socket "$SOCK" pool drain | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["drained"] is True, d'
if [[ -e /dev/kvm ]] && command -v firecracker >/dev/null 2>&1; then
  "$AXONCTL" --socket "$SOCK" pool warm 1 | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["warmed"] is True and d["standby_ready"]==1, d'
fi

echo "[6/11] Wave D3: axon-browser headless Chrome DOM extract, prompt-injection refusal & Pod Bridge"
if command -v google-chrome >/dev/null 2>&1 || command -v chromium >/dev/null 2>&1; then
  "$AXON_BROWSER" extract "data:text/html,<title>GauntletWeb</title><p>HelloGauntlet</p>" --profile-dir "$TMP/br_prof" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["taint"]=="untrusted_external" and d["title"]=="GauntletWeb", d'
fi
if AXON_BROWSER_GRANT_SECRET="gauntlet-outside-dom-secret-key-32" "$AXON_BROWSER" act shell_exec "id" >/dev/null 2>&1; then
  echo "GAUNTLET_FAIL: axon-browser act should have refused unapproved shell_exec" >&2
  exit 1
fi
python3 - "$BRIDGE_PORT" "$BRIDGE_TOKEN" <<'PY'
import json, sys, urllib.request
port, tok = int(sys.argv[1]), sys.argv[2]
data = json.dumps({"schema":"axon.os.rpc/1","id":77,"method":"session.status","params":{}}).encode()
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/rpc", data=data,
    headers={"Content-Type":"application/json","Authorization":f"Bearer {tok}","Origin":"null"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=5) as r:
    res = json.loads(r.read().decode())
assert res["ok"] is True, res
PY

echo "[7/11] Wave D4: Desktop plumbing, unified pkg install/rollback & Compat World axon-app"
bash os/desktop/plumbing/axon_plumbing.sh status | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["schema"]=="axon.os.plumbing/1", d'
"$AXONCTL" --socket "$SOCK" pkg install demo-cli --backend pkg_store | python3 -c 'import json,sys; d=json.load(sys.stdin); assert len(d["merkle_sha256"])==64, d'
"$AXONCTL" --socket "$SOCK" pkg rollback | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["rolled_back"] is True and len(d["packages"])==0, d'
APP_OUT="$("$AXON_APP" run --wayland wayland-gauntlet --xdg-runtime "$TMP" /bin/sh -c 'grep -E "^NoNewPrivs:" /proc/self/status && echo PORTAL=$GTK_USE_PORTAL WL=$WAYLAND_DISPLAY')"
grep -q "NoNewPrivs:" <<<"$APP_OUT"
grep -q "PORTAL=1" <<<"$APP_OUT"
grep -q "WL=wayland-gauntlet" <<<"$APP_OUT"

echo "[8/11] Wave D5: Idle Desktop RSI -> Morning Diff staging -> Human CAS approval"
python3 - "$SOCK" <<'PY'
import json, socket, struct, sys
sock_path = sys.argv[1]
def rpc(method, params, rid):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        body = json.dumps({"schema":"axon.os.rpc/1","id":rid,"method":method,"params":params}).encode()
        s.sendall(struct.pack(">I", len(body)) + body)
        hdr = b""
        while len(hdr) < 4: hdr += s.recv(4 - len(hdr))
        n = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < n: buf += s.recv(n - len(buf))
        return json.loads(buf.decode())

# Privacy exclusion check
r_priv = rpc("rsi.inbox_push", {"kind":"slow_launch","source_app":"KeePassXC","summary":"blocked"}, 1)
assert not r_priv["ok"] and "RsiPrivacyWindowExcluded" in r_priv["error"], r_priv

# Push candidate -> idle_tick -> Morning Diff -> approve_diff -> gen_1
r_push = rpc("rsi.inbox_push", {
    "kind":"slow_launch","source_app":"axon-launcher","label":"gauntlet_opt",
    "summary":"Speed up palette (Bearer hidden_val)","files":{"opt.txt":"v2\n"},
    "verify_program":"/bin/true","abba_speedup_x":1.35,"min_speedup_x":1.05,"priority":95
}, 2)
assert r_push["ok"] and "hidden_val" not in r_push["result"]["summary"], r_push

r_tick = rpc("rsi.idle_tick", {"screen_locked":True,"power_safe":True}, 3)
assert r_tick["ok"] and r_tick["result"]["reason"] == "staged_morning_diff", r_tick
diff_id = r_tick["result"]["staged_diff"]["diff_id"]

r_hud = rpc("desktop.hud", {}, 4)
assert r_hud["ok"] and r_hud["result"]["pending_morning_diffs"] == 1, r_hud

r_app = rpc("rsi.approve_diff", {"diff_id": diff_id}, 5)
assert r_app["ok"] and r_app["result"]["new_gen"] == 1, r_app
PY

echo "[9/11] Wave D6: Non-destructive desktop Wayland session installer & ISO profiles"
"$AXOND" install desktop --prefix "$TMP/desktop_stage" --keymap ubuntu | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["ubuntu_rollback_preserved"] is True and d["driver_mode"]=="ubuntu-host-inherit", d'
ISO_DESKTOP="$(bash os/image/build_iso.sh --profile desktop --dry-run)"
grep -q "profile=desktop" <<<"$ISO_DESKTOP"
ISO_MICRO="$(bash os/image/build_iso.sh --profile micro --dry-run)"
grep -q "profile=micro" <<<"$ISO_MICRO"

echo "[10/11] Clean daemon shutdown & zero orphan process check"
kill -TERM "$AXOND_PID"
wait "$AXOND_PID" || true
AXOND_PID=""
if pgrep -x firecracker >/dev/null 2>&1; then
  echo "GAUNTLET_FAIL: orphan firecracker process detected" >&2
  exit 1
fi

echo "[11/11] Verify GPU 1 invariant"
CERE_AFTER="$(systemctl is-active cere-t4.service 2>/dev/null || echo unknown)"
if [[ "$CERE_AFTER" != "active" ]]; then
  echo "GAUNTLET_FAIL: cere-t4.service degraded ($CERE_AFTER)" >&2
  exit 1
fi

echo "DAY1_DESKTOP_PARITY_GAUNTLET_PASS cere_t4=${CERE_AFTER}"
