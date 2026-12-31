#!/usr/bin/env bash
# Wave M7 — Real CO-RE eBPF Compiler for Axon Shield LSM Sensor.
# Dumps host kernel BTF (/sys/kernel/btf/vmlinux -> vmlinux.h) via bpftool and compiles
# axon_shield_lsm.bpf.c with clang -O2 -g -target bpf into an ELF64 eBPF object.
# Strictly read-only: NEVER loads programs into the live kernel or mutates host state.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:---self-test}"

compile_ebpf() {
  local out_obj="$1"
  local tmp_dir
  tmp_dir="$(mktemp -d /tmp/axon_ebpf_build.XXXXXX)"
  trap 'rm -rf --one-file-system "$tmp_dir"' RETURN

  bpftool btf dump file /sys/kernel/btf/vmlinux format c > "$tmp_dir/vmlinux.h"
  clang -O2 -g -target bpf -D__TARGET_ARCH_x86 \
    -I"$tmp_dir" -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/axon_shield_lsm.bpf.c" \
    -o "$out_obj"
}

case "$MODE" in
  --self-test)
    tmp_out="$(mktemp -d /tmp/axon_ebpf_out.XXXXXX)"
    trap 'rm -rf --one-file-system "$tmp_out"' EXIT
    obj="$tmp_out/axon_shield_lsm.bpf.o"
    compile_ebpf "$obj"
    file "$obj" | grep -q "eBPF"
    readelf -SW "$obj" | grep -q "lsm/bprm_check_security"
    readelf -SW "$obj" | grep -q "lsm/ptrace_access_check"
    readelf -SW "$obj" | grep -q "lsm/file_open"
    readelf -SW "$obj" | grep -q "\.maps"
    readelf -SW "$obj" | grep -q "\.BTF"
    echo "WAVE_M7_EBPF_COMPILE_PASS"
    ;;
  --build)
    if [[ $# -lt 2 ]]; then
      echo "usage: $0 --build <out.bpf.o>" >&2
      exit 1
    fi
    mkdir -p "$(dirname "$2")"
    compile_ebpf "$2"
    echo "Built CO-RE eBPF object: $2"
    ;;
  *)
    echo "usage: $0 --self-test | --build <out.bpf.o>" >&2
    exit 1
    ;;
esac
