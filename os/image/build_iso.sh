#!/usr/bin/env bash
# Reproducible UEFI ISO + initrd builder for Axon OS (profiles: micro | server-gpu | desktop).
# Usage:
#   build_iso.sh [--profile <micro|server-gpu|desktop>] [--dry-run] [--out <DIR>] [--kernel <PATH>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PROFILE="server-gpu"
DRY_RUN=false
OUT_DIR="$REPO_ROOT/artifacts/iso"
KERNEL_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --kernel) KERNEL_PATH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

case "$PROFILE" in
  micro)
    KERNEL_CONFIGS=("$REPO_ROOT/os/kernel/axon_microvm_x86_64.config")
    REQUIRED_BINS=("axond" "axonctl" "cpio")
    ;;
  server-gpu)
    KERNEL_CONFIGS=("$REPO_ROOT/os/kernel/axon_modern_x86_64.config")
    REQUIRED_BINS=("axond" "axonctl" "axon-install" "cpio" "mksquashfs" "grub-mkrescue" "xorriso")
    ;;
  desktop)
    KERNEL_CONFIGS=(
      "$REPO_ROOT/os/kernel/axon_modern_x86_64.config"
      "$REPO_ROOT/os/kernel/axon_desktop_drivers_x86_64.config"
    )
    REQUIRED_BINS=("axond" "axonctl" "axon-install" "axon-sh" "axon-launcher" "axon-hud" "axon-browser" "axon-app" "cpio" "mksquashfs" "grub-mkrescue" "xorriso")
    ;;
  *)
    echo "ERROR: unknown --profile '$PROFILE' (expected micro|server-gpu|desktop)" >&2
    exit 1
    ;;
esac

# Validate kernel config fragment(s) exist
for cfg in "${KERNEL_CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "ERROR: kernel config not found: $cfg" >&2
    exit 1
  fi
done

check_bin() {
  local name="$1"
  if command -v "$name" &>/dev/null; then
    echo "[OK]    $name ($(command -v "$name"))"
    return 0
  fi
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

print_layout() {
  cat <<LAYOUT
=== A/B UEFI ISO + initrd Layout (profile=${PROFILE}) ===
Kernel configs:
$(for c in "${KERNEL_CONFIGS[@]}"; do echo "  $c"; done)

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
LAYOUT
  if [[ "$PROFILE" == "desktop" ]]; then
    cat <<DESKTOP_EXT

Desktop & Universal Hardware Profile Layers:
  /bin/axon-sh          (POSIX + @try World-undo + @kvm + ? AI shell)
  /bin/axon-launcher    (<25ms Wayland command palette)
  /bin/axon-hud         (Waybar/status-bar live telemetry)
  /bin/axon-browser     (Taint-isolated Chromium CDP + Pod Bridge)
  /bin/axon-app         (Ubuntu/Flatpak/AppImage Compat GUI runner)
  /etc/axon-os/desktop/ (hyprland.conf, sway.conf, kitty.conf, mako.conf, portals.conf, kanshi.conf, keymaps/)
  /os/layers/fw-packs/  (linux-firmware + GPU ICD hooks + hw-freeze Slot-A / Slot-B universal recovery)
DESKTOP_EXT
  fi
  cat <<GRUB_BLOCK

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
GRUB_BLOCK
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
    echo "      host tooling (cpio, mksquashfs, grub-mkrescue, xorriso) must be on PATH."
  fi
  exit 0
fi

for b in "${REQUIRED_BINS[@]}"; do
  if ! check_bin "$b"; then
    echo "ERROR: required binary not found: $b" >&2
    exit 1
  fi
done

if [[ -z "$KERNEL_PATH" ]]; then
  echo "ERROR: --kernel <PATH> required for real build" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "Building ISO (profile=$PROFILE) to $OUT_DIR ..."
echo "Kernel: $KERNEL_PATH"
print_layout
echo "ISO build requires manual assembly (placeholder)."
