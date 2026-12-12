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

# Required binaries. `axond` / `axonctl` / `axon-install` are repo-built binaries and
# are resolved from $REPO_ROOT/target/{release,debug} (see check_bin); the rest are
# host tooling that must be on PATH.
REQUIRED_BINS=("axond" "axonctl" "axon-install" "cpio" "mksquashfs" "grub-mkrescue" "xorriso")

check_bin() {
  local name="$1"
  if command -v "$name" &>/dev/null; then
    echo "[OK]    $name ($(command -v "$name"))"
    return 0
  fi
  # Repo-built binaries: prefer release, fall back to debug.
  local prof p
  for prof in release debug; do
    p="$REPO_ROOT/target/$prof/$name"
    if [[ -x "$p" ]]; then
      echo "[OK]    $name ($p)"
      return 0
    fi
  done
  echo "[MISSING] $name"
  return 1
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
  /init                 (axond --pid1)
  /bin/axond
  /bin/axonctl
  /bin/axon-install     (standalone TUI installer: \`axon-install wizard\`)
  /etc/os-release

Grub A/B boot:
  menuentry "Axon OS (slot a)" { linux /boot/vmlinuz-axon root=UUID=... ro axon.slot=a; initrd /boot/initrd.img-axon }
  menuentry "Axon OS (slot b)" { linux /boot/vmlinuz-axon root=UUID=... ro axon.slot=b; initrd /boot/initrd.img-axon }

Grub installer / rollback entries:
  menuentry "Axon OS Live + Installer (TUI Wizard)" {
      linux /boot/vmlinuz-axon axon.live=1 init=/bin/axon-install wizard
      initrd /boot/initrd.img-axon
  }
  menuentry "Ubuntu (Previous OS - Rollback)" {
      search --set=root --file /EFI/ubuntu/grubx64.efi
      chainloader /EFI/ubuntu/grubx64.efi
  }
LAYOUT
}

if $DRY_RUN; then
  print_layout
  echo ""
  echo "Prerequisites check:"
  missing=0
  for b in "${REQUIRED_BINS[@]}"; do
    if ! check_bin "$b"; then
      missing=1
    fi
  done
  if [[ "$missing" -ne 0 ]]; then
    echo ""
    echo "NOTE: missing binaries above. Repo binaries are taken from target/release|debug;"
    echo "      host tooling (cpio, mksquashfs, grub-mkrescue, xorriso) must be on PATH"
    echo "      (e.g. apt install xorriso cpio squashfs-tools grub-efi-amd64-bin)."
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
