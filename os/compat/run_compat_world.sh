#!/usr/bin/env bash
# Stage 2 — Sandboxed Ubuntu Compat World launcher (`axon world run --compat ubuntu`).
# Runs standard Linux/Ubuntu binaries inside an isolated `axond` world with clean env,
# `PR_SET_NO_NEW_PRIVS`, and zero host `apt`/`systemd`/`docker` dependency.
set -euo pipefail

COMPAT_PROFILE="ubuntu-24.04"
SOCKET_PATH="${AXOND_SOCKET:-}"
WORLD_ROOT="${AXON_COMPAT_ROOT:-/tmp/axon_compat_worlds_$$}"
LABEL="compat_ubuntu"
BIN_DIR="${AXON_BIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/target/debug}"

usage() {
  cat <<'EOF'
Usage: run_compat_world.sh [--compat ubuntu] [--socket <PATH>] [--label <NAME>] -- <cmd> [args...]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --compat)
      COMPAT_PROFILE="$2"
      shift 2
      ;;
    --socket)
      SOCKET_PATH="$2"
      shift 2
      ;;
    --label)
      LABEL="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

CMD="$1"
shift

EPHEMERAL_PID=""
cleanup() {
  if [[ -n "$EPHEMERAL_PID" ]]; then
    kill -TERM "$EPHEMERAL_PID" 2>/dev/null || true
    wait "$EPHEMERAL_PID" 2>/dev/null || true
    rm -rf "$WORLD_ROOT"
  fi
}
trap cleanup EXIT

if [[ -z "$SOCKET_PATH" ]]; then
  mkdir -p "$WORLD_ROOT"
  SOCKET_PATH="$WORLD_ROOT/axond.sock"
  "$BIN_DIR/axond" --socket "$SOCKET_PATH" --root "$WORLD_ROOT/state" >/dev/null 2>&1 &
  EPHEMERAL_PID=$!
  for _ in $(seq 1 50); do
    [[ -S "$SOCKET_PATH" ]] && break
    sleep 0.02
  done
  if [[ ! -S "$SOCKET_PATH" ]]; then
    echo "run_compat_world: failed to start ephemeral axond" >&2
    exit 1
  fi
fi

WORLD_JSON=$("$BIN_DIR/axonctl" --socket "$SOCKET_PATH" world fork 0 "${LABEL}_${COMPAT_PROFILE}")
WORLD_ID=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["world_id"])' <<< "$WORLD_JSON")

"$BIN_DIR/axonctl" --socket "$SOCKET_PATH" task run "$WORLD_ID" "$CMD" "$@"
"$BIN_DIR/axonctl" --socket "$SOCKET_PATH" world destroy "$WORLD_ID" >/dev/null
