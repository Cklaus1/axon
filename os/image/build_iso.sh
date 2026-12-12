#!/usr/bin/env bash
# Reproducible UEFI ISO + initrd builder for the Axon OS.
# Usage:
#   build_iso.sh [--dry-run] [--out <DIR>] [--kernel <PATH>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
KERNEL_CONFIG="$REPO_ROOT/os/kernel/axon_modern_x86_64.config"

DRY_RUN=false
OUT_DIR="$REPO_ROOT/artifacts/iso"
KERNEL_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --kernel) KERNEL_PATH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Validate kernel config exists
if [[ ! -f "$KERNEL_CONFIG" ]]; then
  echo "ERROR: kernel config not found: $KERNEL_CONFIG"
  exit 1
fi

# Required binaries
REQUIRED_BINS=("axond" "axonctl" "cpio" "mksquashfs" "grub-mkrescue" "xorriso")

check_bin() {
  command -v "$1" &>/dev/null
}

# Print layout
print_layout() {
  cat <<LAYOUT
=== A/B UEFI ISO + initrd Layout ===
ISO root:
  /boot/grub/grub.cfg
  /boot/vmlinuz-axon
  /boot/initrd.img-axon
  /os/slot_a/rootfs.squashfs
  /os/slot_b/rootfs.squashfs
  /os/boot_state.json

initrd contents:
  /init            (axond --pid1-simulate)
  /bin/axond
  /bin/axonctl
  /etc/os-release

Grub A/B boot:
  menuentry "Axon OS (slot a)" { linux /boot/vmlinuz-axon root=UUID=... ro axon.slot=a; initrd /boot/initrd.img-axon }
  menuentry "Axon OS (slot b)" { linux /boot/vmlinuz-axon root=UUID=... ro axon.slot=b; initrd /boot/initrd.img-axon }
LAYOUT
}

if $DRY_RUN; then
  print_layout
  echo ""
  echo "Prerequisites check:"
  for b in "${REQUIRED_BINS[@]}"; do
    if check_bin "$b"; then
      echo "  [OK] $b"
    else
      echo "  [MISSING] $b"
    fi
  done
  if ! check_bin "xorriso"; then
    echo ""
    echo "NOTE: xorriso is required for ISO creation. Install with: apt install xorriso"
  fi
  exit 0
fi

# Real build
for b in "${REQUIRED_BINS[@]}"; do
  if ! check_bin "$b"; then
    echo "ERROR: required binary not found: $b"
    exit 1
  fi
done

if [[ -z "$KERNEL_PATH" ]]; then
  echo "ERROR: --kernel <PATH> required for real build"
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "Building ISO to $OUT_DIR ..."
echo "Kernel: $KERNEL_PATH"
print_layout
echo "ISO build requires manual assembly (placeholder)."
