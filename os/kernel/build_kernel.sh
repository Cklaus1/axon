#!/usr/bin/env bash
# Stage 3 — Reproducible additive-from-allnoconfig modern Linux kernel builder for Axon OS.
# NEVER modifies host /boot or host kernel packages.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG_FRAG="$SCRIPT_DIR/axon_modern_x86_64.config"
VALIDATOR="$REPO_ROOT/os/tests/validate_kernel_config.py"

DRY_RUN=0
KERNEL_SRC=""
OUT_DIR="$REPO_ROOT/target/axon-os-kernel"
MAX_MB=15

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --kernel-src) KERNEL_SRC="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --max-mb) MAX_MB="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: build_kernel.sh [--dry-run] [--kernel-src <DIR>] [--out <DIR>] [--max-mb <N>]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

python3 "$VALIDATOR" "$CONFIG_FRAG" >/dev/null

MISSING_TOOLS=()
for tool in gcc make flex bison bc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    MISSING_TOOLS+=("$tool")
  fi
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Axon OS Kernel Build Plan (Dry Run) ==="
  echo "Config fragment : $CONFIG_FRAG (validated OK)"
  echo "Output dir      : $OUT_DIR"
  echo "Size budget     : <= ${MAX_MB} MiB"
  echo "Missing tools   : ${MISSING_TOOLS[*]:-none}"
  echo "Steps:"
  echo "  1. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 allnoconfig"
  echo "  2. <KERNEL_SRC>/scripts/kconfig/merge_config.sh -m -O $OUT_DIR $OUT_DIR/.config $CONFIG_FRAG"
  echo "  3. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 olddefconfig"
  echo "  4. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 -j\$(nproc) bzImage"
  echo "  5. Verify arch/x86/boot/bzImage <= ${MAX_MB} MiB"
  exit 0
fi

if [[ "${#MISSING_TOOLS[@]}" -gt 0 ]]; then
  echo "build_kernel: missing host tools: ${MISSING_TOOLS[*]}" >&2
  exit 1
fi

if [[ -z "$KERNEL_SRC" || ! -f "$KERNEL_SRC/Makefile" ]]; then
  echo "build_kernel: --kernel-src <DIR> must point to an unpacked Linux kernel source tree" >&2
  echo "Prerequisite: download & unpack linux-6.12+ (or 7.0+) tarball, then re-run with --kernel-src <DIR>" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 allnoconfig
"$KERNEL_SRC/scripts/kconfig/merge_config.sh" -m -O "$OUT_DIR" "$OUT_DIR/.config" "$CONFIG_FRAG"
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 olddefconfig
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 -j"$(nproc)" bzImage

BZ="$OUT_DIR/arch/x86/boot/bzImage"
SIZE_BYTES=$(stat -c %s "$BZ")
MAX_BYTES=$((MAX_MB * 1024 * 1024))
echo "build_kernel: built $BZ ($SIZE_BYTES bytes)"
if [[ "$SIZE_BYTES" -gt "$MAX_BYTES" ]]; then
  echo "build_kernel: ERROR bzImage exceeds ${MAX_MB} MiB budget ($SIZE_BYTES > $MAX_BYTES)" >&2
  exit 1
fi
