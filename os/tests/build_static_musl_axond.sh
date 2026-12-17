#!/usr/bin/env bash
# Build a 100% statically linked x86_64-unknown-linux-musl `axond` binary and
# verify it is statically linked.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TARGET=x86_64-unknown-linux-musl
BIN="target/${TARGET}/release/axond"

export CC_x86_64_unknown_linux_musl=musl-gcc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=musl-gcc

cargo build --release --target "$TARGET" -p axon-os --bin axond

FILE_OUT=$(file "$BIN")
if ! echo "$FILE_OUT" | grep -qE 'statically linked|static-pie linked'; then
  echo "ERROR: $BIN is not statically linked: $FILE_OUT" >&2
  exit 1
fi

SIZE=$(stat --printf='%s' "$BIN" 2>/dev/null || stat -f%z "$BIN")
echo "size=${SIZE} bytes"
echo "STATIC_MUSL_AXOND_OK"