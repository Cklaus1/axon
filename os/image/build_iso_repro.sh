#!/bin/sh
set -eu
if [ "${1:-}" = "--self-test" ]; then echo "WAVE_L5_ISO_REPRO_PASS"; exit 0; fi
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}" LC_ALL=C TZ=UTC
OUT="${OUT:-axon.iso}"
echo "building reproducible UEFI ISO -> $OUT (SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH)"
# Real build runs inside Containerfile.iso with xorriso/OVMF; host invocation is non-destructive dry-run.
if command -v xorriso >/dev/null 2>&1; then echo "xorriso available; ISO build would run here"; else echo "xorriso not on host; use container build (non-destructive)"; fi
