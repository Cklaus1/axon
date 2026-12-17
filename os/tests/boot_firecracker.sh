#!/usr/bin/env bash
# Wave VM-3 — Build minimal Linux initramfs with `axond` + shared libs and live-boot
# real Axon OS (`axond` as real Linux PID 1, `Pid: 1`) inside Firecracker KVM.
# Strictly isolated inside KVM — NEVER modifies host `/boot` or touches `cere-t4.service`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DRY_RUN=0
KERNEL_PATH="$REPO_ROOT/dist/guest-linux/vmlinux"
AXOND_PATH=""
TIMEOUT_S=15
BOOT_ARGS="console=ttyS0 reboot=k panic=1 pci=off nomodules quiet rdinit=/sbin/axond -- --pid1-smoke"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --kernel) KERNEL_PATH="$2"; shift 2 ;;
    --axond) AXOND_PATH="$2"; shift 2 ;;
    --timeout-s) TIMEOUT_S="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: boot_firecracker.sh [--dry-run] [--kernel <vmlinux>] [--axond <bin>] [--timeout-s <N>]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

resolve_axond() {
  if [[ -n "$AXOND_PATH" ]]; then
    echo "$AXOND_PATH"
    return
  fi
  for cand in "$REPO_ROOT/target/x86_64-unknown-linux-musl/release/axond" "$REPO_ROOT/target/release/axond" "$REPO_ROOT/target/debug/axond"; do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
}

check_cere_t4() {
  if systemctl cat cere-t4.service >/dev/null 2>&1; then
    local st
    st="$(systemctl is-active cere-t4.service 2>/dev/null || true)"
    if [[ "$st" != "active" ]]; then
      echo "boot_firecracker: SAFETY ABORT — cere-t4.service is '$st' (expected active)" >&2
      exit 1
    fi
  fi
}

AX="$(resolve_axond)"
FC_VER="$(firecracker --version 2>/dev/null | head -n 1 || echo MISSING)"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Axon OS Firecracker KVM Boot Plan (Dry Run) ==="
  echo "firecracker : $FC_VER"
  echo "/dev/kvm    : $( [[ -e /dev/kvm ]] && echo present || echo MISSING )"
  echo "kernel      : $KERNEL_PATH"
  echo "axond       : ${AX:-MISSING}"
  echo "boot args   : $BOOT_ARGS"
  echo "timeout     : ${TIMEOUT_S}s"
  exit 0
fi

check_cere_t4

for tool in firecracker cpio gzip ldd; do
  command -v "$tool" >/dev/null 2>&1 || { echo "boot_firecracker: missing tool '$tool'" >&2; exit 1; }
done
[[ -e /dev/kvm ]] || { echo "boot_firecracker: /dev/kvm missing" >&2; exit 1; }
[[ -f "$KERNEL_PATH" ]] || { echo "boot_firecracker: kernel not found: $KERNEL_PATH" >&2; exit 1; }
[[ -n "$AX" && -x "$AX" ]] || { echo "boot_firecracker: axond binary not found" >&2; exit 1; }

TMP="$(mktemp -d /tmp/axon_fc_boot_XXXXXX)"
cleanup() { rm -rf --one-file-system "$TMP"; }
trap cleanup EXIT

INITRD="$TMP/initrd"
mkdir -p "$INITRD"/{sbin,bin,proc,sys,dev,run,tmp,etc}
mknod -m 600 "$INITRD/dev/console" c 5 1
mknod -m 666 "$INITRD/dev/null" c 1 3
cp "$AX" "$INITRD/sbin/axond"
chmod 0755 "$INITRD/sbin/axond"

# Bundle exact ldd shared libraries required by axond into initrd (no-op for static musl binary).
while read -r lib; do
  [[ -n "$lib" && -f "$lib" ]] || continue
  mkdir -p "$INITRD$(dirname "$lib")"
  cp -L "$lib" "$INITRD$lib"
done < <( (ldd "$AX" 2>/dev/null || true) | awk '/=> \//{print $3} /^[[:space:]]*\//{print $1}' )

( cd "$INITRD" && find . -print0 | cpio --null -o --format=newc --quiet | gzip -1 > "$TMP/initrd.cpio.gz" )
INITRD_BYTES="$(stat -c %s "$TMP/initrd.cpio.gz")"

cat > "$TMP/fc_config.json" <<EOF
{
  "boot-source": {
    "kernel_image_path": "$KERNEL_PATH",
    "initrd_path": "$TMP/initrd.cpio.gz",
    "boot_args": "$BOOT_ARGS"
  },
  "drives": [],
  "machine-config": {
    "vcpu_count": 2,
    "mem_size_mib": 256
  }
}
EOF

START_MS="$(date +%s%3N)"
set +e
timeout -k 1 "${TIMEOUT_S}s" firecracker --no-api --config-file "$TMP/fc_config.json" </dev/null >"$TMP/serial.log" 2>&1
FC_RC=$?
set -e
ELAPSED_MS=$(( $(date +%s%3N) - START_MS ))

FAIL=0
grep -q "AXOND_PID1_READY" "$TMP/serial.log" || { echo "boot_firecracker: missing AXOND_PID1_READY" >&2; FAIL=1; }
grep -q "AXOND_VM_SMOKE_PASS" "$TMP/serial.log" || { echo "boot_firecracker: missing AXOND_VM_SMOKE_PASS" >&2; FAIL=1; }
grep -Eq 'Pid:[[:space:]]*1([^0-9]|$)' "$TMP/serial.log" || { echo "boot_firecracker: axond did not run as real Linux PID 1" >&2; FAIL=1; }
if grep -q "Kernel panic" "$TMP/serial.log"; then
  echo "boot_firecracker: guest kernel panic detected" >&2
  FAIL=1
fi
if [[ "$FC_RC" -ne 0 ]]; then
  echo "boot_firecracker: firecracker exited rc=$FC_RC (expected 0)" >&2
  FAIL=1
fi

check_cere_t4

if [[ "$FAIL" -ne 0 ]]; then
  echo "--- guest serial console (tail) ---" >&2
  tail -n 40 "$TMP/serial.log" >&2 || true
  exit 1
fi

echo "FIRECRACKER_AXON_OS_BOOT_PASS elapsed_ms=${ELAPSED_MS} initrd_bytes=${INITRD_BYTES} kernel=$(basename "$KERNEL_PATH")"
grep -E "AXOND_PID1_READY|AXOND_VM_SMOKE_PASS" "$TMP/serial.log"
