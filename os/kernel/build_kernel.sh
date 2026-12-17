#!/usr/bin/env bash
# Stage 3 / Wave C-1 — Reproducible additive-from-allnoconfig modern Linux kernel builder for Axon OS.
# Supports `--profile modern|microvm`, `--target bzImage|vmlinux`, `--tarball <linux.tar.xz>`, `--dry-run`.
# NEVER modifies host /boot or host kernel packages.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VALIDATOR="$REPO_ROOT/os/tests/validate_kernel_config.py"

DRY_RUN=0
PROFILE="modern"
TARGET="bzImage"
KERNEL_SRC=""
TARBALL=""
OUT_DIR="$REPO_ROOT/target/axon-os-kernel"
MAX_MB=15

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --kernel-src) KERNEL_SRC="$2"; shift 2 ;;
    --tarball) TARBALL="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --max-mb) MAX_MB="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: build_kernel.sh [--dry-run] [--profile modern|microvm] [--target bzImage|vmlinux] [--kernel-src <DIR> | --tarball <FILE>] [--out <DIR>] [--max-mb <N>]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$PROFILE" in
  modern)  CONFIG_FRAG="$SCRIPT_DIR/axon_modern_x86_64.config" ;;
  microvm) CONFIG_FRAG="$SCRIPT_DIR/axon_microvm_x86_64.config" ;;
  *) echo "build_kernel: unknown --profile '$PROFILE' (expected modern|microvm)" >&2; exit 2 ;;
esac

case "$TARGET" in
  bzImage|vmlinux) ;;
  *) echo "build_kernel: unknown --target '$TARGET' (expected bzImage|vmlinux)" >&2; exit 2 ;;
esac

if [[ ! -f "$CONFIG_FRAG" ]]; then
  echo "build_kernel: config fragment not found: $CONFIG_FRAG" >&2
  exit 1
fi

if [[ "$PROFILE" == "modern" ]]; then
  python3 "$VALIDATOR" "$CONFIG_FRAG" >/dev/null
fi

MISSING_TOOLS=()
for tool in gcc make flex bison bc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    MISSING_TOOLS+=("$tool")
  fi
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Axon OS Kernel Build Plan (Dry Run) ==="
  echo "Profile         : $PROFILE"
  echo "Target          : $TARGET"
  echo "Config fragment : $CONFIG_FRAG (validated OK)"
  echo "Output dir      : $OUT_DIR"
  echo "Size budget     : <= ${MAX_MB} MiB (bzImage)"
  echo "Missing tools   : ${MISSING_TOOLS[*]:-none}"
  echo "Steps:"
  echo "  1. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 allnoconfig"
  echo "  2. <KERNEL_SRC>/scripts/kconfig/merge_config.sh -m -O $OUT_DIR $OUT_DIR/.config $CONFIG_FRAG"
  echo "  3. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 olddefconfig"
  echo "  4. make -C <KERNEL_SRC> O=$OUT_DIR ARCH=x86_64 -j\$(nproc) $TARGET"
  exit 0
fi

if [[ "${#MISSING_TOOLS[@]}" -gt 0 ]]; then
  echo "build_kernel: missing host tools: ${MISSING_TOOLS[*]}" >&2
  exit 1
fi

TMP_EXTRACT=""
cleanup() {
  if [[ -n "$TMP_EXTRACT" && -d "$TMP_EXTRACT" ]]; then
    rm -rf --one-file-system "$TMP_EXTRACT"
  fi
}
trap cleanup EXIT

if [[ -z "$KERNEL_SRC" && -n "$TARBALL" ]]; then
  if [[ ! -f "$TARBALL" ]]; then
    echo "build_kernel: tarball not found: $TARBALL" >&2
    exit 1
  fi
  TMP_EXTRACT="$(mktemp -d /tmp/axon_ksrc_XXXXXX)"
  echo "build_kernel: extracting $TARBALL into $TMP_EXTRACT ..."
  tar -xf "$TARBALL" -C "$TMP_EXTRACT"
  KERNEL_SRC="$(find "$TMP_EXTRACT" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
fi

if [[ -z "$KERNEL_SRC" || ! -f "$KERNEL_SRC/Makefile" ]]; then
  echo "build_kernel: --kernel-src <DIR> or --tarball <FILE> must point to a Linux kernel source tree" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 allnoconfig
"$KERNEL_SRC/scripts/kconfig/merge_config.sh" -m -O "$OUT_DIR" "$OUT_DIR/.config" "$CONFIG_FRAG"
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 olddefconfig
make -C "$KERNEL_SRC" O="$OUT_DIR" ARCH=x86_64 -j"$(nproc)" "$TARGET"

if [[ "$TARGET" == "vmlinux" ]]; then
  ART="$OUT_DIR/vmlinux"
  SIZE_BYTES=$(stat -c %s "$ART")
  SIZE_MIB=$(python3 -c "print(f'{$SIZE_BYTES / (1024*1024):.2f}')")
  echo "build_kernel: built $ART (${SIZE_BYTES} bytes / ${SIZE_MIB} MiB)"
else
  ART="$OUT_DIR/arch/x86/boot/bzImage"
  SIZE_BYTES=$(stat -c %s "$ART")
  MAX_BYTES=$((MAX_MB * 1024 * 1024))
  echo "build_kernel: built $ART (${SIZE_BYTES} bytes)"
  if [[ "$SIZE_BYTES" -gt "$MAX_BYTES" ]]; then
    echo "build_kernel: ERROR bzImage exceeds ${MAX_MB} MiB budget ($SIZE_BYTES > $MAX_BYTES)" >&2
    exit 1
  fi
fi
