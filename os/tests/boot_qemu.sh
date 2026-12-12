#!/usr/bin/env bash
# Stage 3/4 — Isolated QEMU/KVM UEFI/Direct-Kernel Boot Smoke Test for Axon OS.
# Strictly runs inside QEMU/KVM — NEVER touches host /boot or triggers host reboot.
set -euo pipefail

DRY_RUN=0
KERNEL_PATH=""
INITRD_PATH=""
ISO_PATH=""
TIMEOUT_S=15
BOOT_BUDGET_MS=1200

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --kernel) KERNEL_PATH="$2"; shift 2 ;;
    --initrd) INITRD_PATH="$2"; shift 2 ;;
    --iso) ISO_PATH="$2"; shift 2 ;;
    --timeout-s) TIMEOUT_S="$2"; shift 2 ;;
    --boot-budget-ms) BOOT_BUDGET_MS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: boot_qemu.sh [--dry-run] [--kernel <bzImage> --initrd <cpio> | --iso <axon.iso>] [--timeout-s <N>] [--boot-budget-ms <N>]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

QEMU_BIN="$(command -v qemu-system-x86_64 2>/dev/null || true)"
OVMF_CODE=""
for cand in /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/ovmf/OVMF.fd; do
  if [[ -f "$cand" ]]; then
    OVMF_CODE="$cand"
    break
  fi
done

QEMU_ARGS=(
  -m 2048
  -smp 2
  -nographic
  -serial stdio
  -monitor none
  -no-reboot
)
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
  QEMU_ARGS+=(-enable-kvm -cpu host)
else
  QEMU_ARGS+=(-cpu max)
fi

if [[ -n "$ISO_PATH" ]]; then
  if [[ -n "$OVMF_CODE" ]]; then
    QEMU_ARGS+=(-drive "if=pflash,format=raw,readonly=on,file=$OVMF_CODE")
  fi
  QEMU_ARGS+=(-cdrom "$ISO_PATH" -boot d)
else
  K="${KERNEL_PATH:-target/axon-os-kernel/arch/x86/boot/bzImage}"
  I="${INITRD_PATH:-target/axon-os-iso/initrd.cpio.zst}"
  QEMU_ARGS+=(-kernel "$K" -initrd "$I" -append "console=ttyS0 quiet init=/sbin/axond --pid1")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Axon OS QEMU/KVM Boot Smoke Plan (Dry Run) ==="
  echo "qemu-system-x86_64 : ${QEMU_BIN:-MISSING (prereq: install qemu-system-x86 ovmf xorriso on build host)}"
  echo "OVMF UEFI firmware : ${OVMF_CODE:-MISSING (prereq: ovmf package)}"
  echo "Boot budget        : <= ${BOOT_BUDGET_MS} ms to AXOND_PID1_READY"
  echo "Command            : ${QEMU_BIN:-qemu-system-x86_64} ${QEMU_ARGS[*]}"
  exit 0
fi

if [[ -z "$QEMU_BIN" ]]; then
  echo "boot_qemu: qemu-system-x86_64 not installed on this host." >&2
  echo "Prerequisite (run on build host): sudo apt-get install -y qemu-system-x86 ovmf xorriso" >&2
  exit 1
fi

LOG_FILE="$(mktemp /tmp/axon_qemu_boot_XXXXXX.log)"
trap 'rm -f "$LOG_FILE"' EXIT

START_MS=$(date +%s%3N)
set +e
timeout "${TIMEOUT_S}s" "$QEMU_BIN" "${QEMU_ARGS[@]}" >"$LOG_FILE" 2>&1
RC=$?
set -e
END_MS=$(date +%s%3N)
ELAPSED_MS=$((END_MS - START_MS))

if grep -q "AXOND_PID1_READY" "$LOG_FILE"; then
  echo "boot_qemu: PASS (AXOND_PID1_READY observed in ${ELAPSED_MS} ms, rc=${RC})"
  exit 0
fi

echo "boot_qemu: FAIL (AXOND_PID1_READY not observed within ${TIMEOUT_S}s, rc=${RC})" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
