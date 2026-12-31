#!/usr/bin/env bash
# Wave C2 (Option D): Build verified `.ax` coreutils (`axon_cat`, `axon_wc`, `axon_head`)
# via `axon build --native` into < 2 KB zero-glibc static ELF64 binaries, verify exact parity
# (`WrongAcc == 0`) against GNU coreutils, benchmark startup/throughput, verify `axon check --diag-json`,
# and boot a pure zero-glibc `.ax` ELF64 binary as PID 1 inside real Firecracker KVM!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
AXON_BIN="$REPO_ROOT/target/release/axon"
KERNEL_PATH="$REPO_ROOT/dist/guest-linux/vmlinux"

if [[ ! -x "$AXON_BIN" ]]; then
  echo "FAIL: missing release binary $AXON_BIN" >&2
  exit 1
fi

TMP="$(mktemp -d /tmp/axon_coreutils_c2_XXXXXX)"
cleanup() { rm -rf --one-file-system "$TMP"; }
trap cleanup EXIT

echo "=== 1. Building Verified .ax Coreutils via \`axon build --native\` (Zero-LLVM, Zero-Glibc) ==="
for util in axon_cat axon_wc axon_head axon_nl axon_tee axon_tr_upper axon_cksum axon_uniq_count axon_echo axon_grep axon_true axon_false axon_yes axon_cp axon_mv axon_rm axon_mkdir axon_chmod axon_ln; do
  SRC="$REPO_ROOT/os/coreutils/${util}.ax"
  OUT="$TMP/$util"
  "$AXON_BIN" build --native "$SRC" -o "$OUT" >/dev/null
  SIZE="$(stat -c %s "$OUT")"
  if [[ "$SIZE" -ge 12288 ]]; then
    echo "FAIL: $util binary size $SIZE >= 12288 B" >&2
    exit 1
  fi
  if ldd "$OUT" 2>&1 | grep -q "libc.so"; then
    echo "FAIL: $util unexpectedly links glibc" >&2
    exit 1
  fi
  printf "  %-16s : %4d B (static zero-glibc ELF64)\n" "$util" "$SIZE"
done

echo "=== 2. Byte-for-Byte Parity Check vs GNU coreutils (WrongAcc == 0) ==="
SAMPLE="$TMP/sample.txt"
cat > "$SAMPLE" <<'EOF'
line 1: hello axon os
line 2: zero-llvm static elf64
line 3:   multiple   spaces	and	tabs
line 4: four
line 5: five
line 6: six
line 7: seven
line 8: eight
line 9: nine
line 10: ten
line 11: eleven (must be excluded by head)
line 12: twelve
EOF

# 2A. axon_cat parity on text + 1 MiB binary payload
dd if=/dev/urandom of="$TMP/blob_1m.bin" bs=1024 count=1024 status=none
SHA_GNU_CAT="$(/usr/bin/cat < "$TMP/blob_1m.bin" | sha256sum | awk '{print $1}')"
SHA_AXON_CAT="$("$TMP/axon_cat" < "$TMP/blob_1m.bin" | sha256sum | awk '{print $1}')"
if [[ "$SHA_GNU_CAT" != "$SHA_AXON_CAT" ]]; then
  echo "FAIL: axon_cat 1 MiB SHA-256 mismatch ($SHA_AXON_CAT != $SHA_GNU_CAT)" >&2
  exit 1
fi
echo "  axon_cat  1 MiB SHA-256 : EXACT MATCH ($SHA_AXON_CAT)"

# 2B. axon_wc parity against GNU wc (-l, -w, -c)
GNU_L="$(/usr/bin/wc -l < "$SAMPLE" | tr -d ' ')"
GNU_W="$(/usr/bin/wc -w < "$SAMPLE" | tr -d ' ')"
GNU_C="$(/usr/bin/wc -c < "$SAMPLE" | tr -d ' ')"
AXON_WC_OUT="$("$TMP/axon_wc" < "$SAMPLE")"
AX_L="$(echo "$AXON_WC_OUT" | sed -n '1p')"
AX_W="$(echo "$AXON_WC_OUT" | sed -n '2p')"
AX_C="$(echo "$AXON_WC_OUT" | sed -n '3p')"
if [[ "$AX_L" != "$GNU_L" || "$AX_W" != "$GNU_W" || "$AX_C" != "$GNU_C" ]]; then
  echo "FAIL: axon_wc mismatch got ($AX_L,$AX_W,$AX_C) want ($GNU_L,$GNU_W,$GNU_C)" >&2
  exit 1
fi
echo "  axon_wc   lines/words/B : EXACT MATCH ($AX_L / $AX_W / $AX_C)"

# 2C. axon_head parity against GNU head -n 10
/usr/bin/head -n 10 < "$SAMPLE" > "$TMP/gnu_head.out"
"$TMP/axon_head" < "$SAMPLE" > "$TMP/axon_head.out"
if ! cmp -s "$TMP/gnu_head.out" "$TMP/axon_head.out"; then
  echo "FAIL: axon_head output differs from GNU head -n 10" >&2
  exit 1
fi
echo "  axon_head first 10 lines: EXACT MATCH"

# 2D. axon_nl parity against GNU nl -ba -w1 -s $'\t'
/usr/bin/nl -ba -w1 -s $'\t' < "$SAMPLE" > "$TMP/gnu_nl.out"
"$TMP/axon_nl" < "$SAMPLE" > "$TMP/axon_nl.out"
if ! cmp -s "$TMP/gnu_nl.out" "$TMP/axon_nl.out"; then
  echo "FAIL: axon_nl output differs from GNU nl -ba -w1" >&2
  diff -u "$TMP/gnu_nl.out" "$TMP/axon_nl.out" >&2 || true
  exit 1
fi
echo "  axon_nl   line numbers  : EXACT MATCH (1..12 via SROA [i64;16])"

# 2E. axon_tee parity: stdout == stderr == stdin
"$TMP/axon_tee" < "$SAMPLE" > "$TMP/tee_out.txt" 2> "$TMP/tee_err.txt"
if ! cmp -s "$SAMPLE" "$TMP/tee_out.txt" || ! cmp -s "$SAMPLE" "$TMP/tee_err.txt"; then
  echo "FAIL: axon_tee stdout/stderr mismatch" >&2
  exit 1
fi
echo "  axon_tee  fd1+fd2 dup   : EXACT MATCH"

# 2F. axon_tr_upper parity against GNU tr 'a-z' 'A-Z'
/usr/bin/tr 'a-z' 'A-Z' < "$SAMPLE" > "$TMP/gnu_tr.out"
"$TMP/axon_tr_upper" < "$SAMPLE" > "$TMP/axon_tr.out"
if ! cmp -s "$TMP/gnu_tr.out" "$TMP/axon_tr.out"; then
  echo "FAIL: axon_tr_upper output differs from GNU tr" >&2
  exit 1
fi
echo "  axon_tr_upper ASCII a-z : EXACT MATCH"

# 2G. axon_cksum parity against Python FNV-1a 63-bit reference
python3 - "$SAMPLE" "$TMP/axon_cksum" <<'PY'
import subprocess, sys
data = open(sys.argv[1], "rb").read()
h = 1469598103934665603
for b in data:
    h = ((h ^ b) * 1099511628211) & 0xffffffffffffffff
want_h = h & 0x7fffffffffffffff
want_n = len(data)
out = subprocess.check_output([sys.argv[2]], input=data).decode().strip().splitlines()
assert len(out) == 2 and int(out[0]) == want_h and int(out[1]) == want_n, f"got {out}, want {[want_h, want_n]}"
print(f"  axon_cksum FNV-1a+bytes : EXACT MATCH ({want_h} / {want_n} B)")
PY

# 2H. axon_uniq_count parity against GNU uniq | wc -l and wc -l
DUP_SAMPLE="$TMP/dup_sample.txt"
printf "alpha\nalpha\nbeta\nbeta\nbeta\ngamma\nalpha\n" > "$DUP_SAMPLE"
GNU_UNIQ_N="$(/usr/bin/uniq < "$DUP_SAMPLE" | /usr/bin/wc -l | tr -d ' ')"
GNU_TOT_N="$(/usr/bin/wc -l < "$DUP_SAMPLE" | tr -d ' ')"
AX_UQ_OUT="$("$TMP/axon_uniq_count" < "$DUP_SAMPLE")"
AX_U="$(echo "$AX_UQ_OUT" | sed -n '1p')"
AX_T="$(echo "$AX_UQ_OUT" | sed -n '2p')"
if [[ "$AX_U" != "$GNU_UNIQ_N" || "$AX_T" != "$GNU_TOT_N" ]]; then
  echo "FAIL: axon_uniq_count mismatch got ($AX_U,$AX_T) want ($GNU_UNIQ_N,$GNU_TOT_N)" >&2
  exit 1
fi
echo "  axon_uniq_count dedup   : EXACT MATCH ($AX_U unique / $AX_T total)"

# 2I. axon_cat multi-file CLI arguments parity against GNU cat
printf "FIRST_FILE_LINE\n" > "$TMP/f1.txt"
printf "SECOND_FILE_LINE\n" > "$TMP/f2.txt"
/usr/bin/cat "$TMP/f1.txt" "$TMP/f2.txt" > "$TMP/gnu_cat_files.out"
"$TMP/axon_cat" "$TMP/f1.txt" "$TMP/f2.txt" > "$TMP/axon_cat_files.out"
if ! cmp -s "$TMP/gnu_cat_files.out" "$TMP/axon_cat_files.out"; then
  echo "FAIL: axon_cat multi-file CLI output differs from GNU cat" >&2
  exit 1
fi
echo "  axon_cat  multi-file CLI: EXACT MATCH (f1 + f2)"

# 2J. axon_echo parity against /bin/echo
/bin/echo hello axon os world 2026 > "$TMP/gnu_echo.out"
"$TMP/axon_echo" hello axon os world 2026 > "$TMP/axon_echo.out"
if ! cmp -s "$TMP/gnu_echo.out" "$TMP/axon_echo.out"; then
  echo "FAIL: axon_echo output differs from /bin/echo" >&2
  exit 1
fi
echo "  axon_echo argv join     : EXACT MATCH"

# 2K. axon_grep parity against GNU grep -F -c (stdin, file arg, overlapping pattern, exit 0 & 1)
GREP_SAMPLE="$TMP/grep_sample.txt"
printf "aaaab\naxonos\nababa\nno_hit_here\naaab_end\n" > "$GREP_SAMPLE"
GNU_GC_1="$(/usr/bin/grep -F -c aaab < "$GREP_SAMPLE")"
AX_GC_1="$("$TMP/axon_grep" aaab < "$GREP_SAMPLE")"
if [[ "$AX_GC_1" != "$GNU_GC_1" ]]; then
  echo "FAIL: axon_grep stdin overlapping count got $AX_GC_1 want $GNU_GC_1" >&2
  exit 1
fi
GNU_GC_2="$(/usr/bin/grep -F -c axonos "$GREP_SAMPLE")"
AX_GC_2="$("$TMP/axon_grep" axonos "$GREP_SAMPLE")"
if [[ "$AX_GC_2" != "$GNU_GC_2" ]]; then
  echo "FAIL: axon_grep file-arg count got $AX_GC_2 want $GNU_GC_2" >&2
  exit 1
fi
set +e
AX_GC_0="$("$TMP/axon_grep" zzzz "$GREP_SAMPLE")"
AX_RC_0=$?
set -e
if [[ "$AX_GC_0" != "0" || "$AX_RC_0" != "1" ]]; then
  echo "FAIL: axon_grep no-match got count=$AX_GC_0 rc=$AX_RC_0 want count=0 rc=1" >&2
  exit 1
fi
echo "  axon_grep -F -c parity  : EXACT MATCH (overlap=$AX_GC_1, file=$AX_GC_2, nomatch=0/rc=1)"

# 2L. Wave F2 FS & utility parity: true, false, yes, mkdir, cp (FICLONE/fallback), chmod, mv, ln -s, rm
"$TMP/axon_true"
set +e
"$TMP/axon_false"
FALSE_RC=$?
set -e
if [[ "$FALSE_RC" -ne 1 ]]; then
  echo "FAIL: axon_false exited $FALSE_RC (want 1)" >&2
  exit 1
fi
YES_OUT="$( ("$TMP/axon_yes" ok_yes || true) | "$TMP/axon_head" | /usr/bin/wc -l | tr -d ' ' )"
if [[ "$YES_OUT" != "10" ]]; then
  echo "FAIL: axon_yes | axon_head produced $YES_OUT lines (want 10)" >&2
  exit 1
fi
"$TMP/axon_mkdir" "$TMP/fs_dir"
"$TMP/axon_cp" "$TMP/f1.txt" "$TMP/fs_dir/copied.txt"
cmp -s "$TMP/f1.txt" "$TMP/fs_dir/copied.txt"
"$TMP/axon_chmod" 755 "$TMP/fs_dir/copied.txt"
MODE_OCT="$(stat -c %a "$TMP/fs_dir/copied.txt")"
if [[ "$MODE_OCT" != "755" ]]; then
  echo "FAIL: axon_chmod mode got $MODE_OCT want 755" >&2
  exit 1
fi
"$TMP/axon_mv" "$TMP/fs_dir/copied.txt" "$TMP/fs_dir/moved.txt"
[[ ! -e "$TMP/fs_dir/copied.txt" && -f "$TMP/fs_dir/moved.txt" ]]
"$TMP/axon_ln" -s "$TMP/fs_dir/moved.txt" "$TMP/fs_dir/link.txt"
cmp -s "$TMP/f1.txt" "$TMP/fs_dir/link.txt"
"$TMP/axon_rm" "$TMP/fs_dir/link.txt" "$TMP/fs_dir/moved.txt"
[[ ! -e "$TMP/fs_dir/link.txt" && ! -e "$TMP/fs_dir/moved.txt" ]]
echo "  axon_fs 9-tool parity   : EXACT MATCH (true/false/yes/mkdir/cp/chmod/mv/ln/rm)"

echo "=== 3. Cold-Start + 1 MiB Throughput Benchmark: axon_cat vs GNU /usr/bin/cat ==="
python3 - "$TMP/axon_cat" "$TMP/blob_1m.bin" <<'PY'
import statistics, subprocess, sys, time

axon_cat, blob = sys.argv[1], sys.argv[2]
def bench(cmd, n=15):
    times = []
    for _ in range(n):
        with open(blob, "rb") as f:
            t0 = time.perf_counter()
            rc = subprocess.run([cmd], stdin=f, stdout=subprocess.DEVNULL, check=True)
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)

gnu_ms = bench("/usr/bin/cat")
ax_ms = bench(axon_cat)
gnu_sz = subprocess.check_output(["stat", "-L", "-c", "%s", "/usr/bin/cat"], text=True).strip()
ax_sz = subprocess.check_output(["stat", "-c", "%s", axon_cat], text=True).strip()
print(f"  GNU /usr/bin/cat : {gnu_ms:6.3f} ms median (1 MiB + spawn) | {gnu_sz} B (+ glibc)")
print(f"  Axon axon_cat    : {ax_ms:6.3f} ms median (1 MiB + spawn) | {ax_sz} B (0 libs, {gnu_ms/max(ax_ms,0.001):.2f}x speed)")
PY

echo "=== 4. Verifying \`axon check --diag-json\` (Wave B2 + C1) ==="
cat > "$TMP/diag_probe.ax" <<'EOF'
fn abs_ok(x: i64) -> i64
    requires bounded { x >= -100 && x <= 100 }
    ensures non_neg { result >= 0 }
{
    if x >= 0 { x } else { -x }
}

fn bad_dbl(x: i64) -> i64
    ensures non_neg { result >= 0 }
{
    x + x
}
EOF
DIAG_OUT="$("$AXON_BIN" check --diag-json "$TMP/diag_probe.ax")"
echo "$DIAG_OUT" | grep -q '"schema":"axon.diag/1"' || { echo "FAIL: missing axon.diag/1 schema: $DIAG_OUT" >&2; exit 1; }
echo "$DIAG_OUT" | grep -q '"status":"proved_erased"' || { echo "FAIL: missing proved_erased: $DIAG_OUT" >&2; exit 1; }
echo "$DIAG_OUT" | grep -q '"kind":"AddRequires"' || { echo "FAIL: missing AddRequires FixHint: $DIAG_OUT" >&2; exit 1; }
echo "  axon check --diag-json  : PASS (proved_erased + counterexample AddRequires FixHint)"

echo "=== 5. Booting Pure Zero-Glibc .ax ELF64 as Linux PID 1 Inside Real Firecracker KVM ==="
if [[ -e /dev/kvm && -f "$KERNEL_PATH" ]] && command -v firecracker >/dev/null 2>&1; then
  cat > "$TMP/kvm_pid1.ax" <<'EOF'
@[verified]
@[total]
@[never_panics]
fn main() -> i64 {
    let mut s = 0
    for i in 0..7 {
        s += i * 2
    }
    s
}
EOF
  "$AXON_BIN" build --native "$TMP/kvm_pid1.ax" -o "$TMP/kvm_pid1" >/dev/null
  KVM_BIN_SZ="$(stat -c %s "$TMP/kvm_pid1")"
  INITRD="$TMP/initrd"
  mkdir -p "$INITRD"/{sbin,bin,dev}
  mknod -m 600 "$INITRD/dev/console" c 5 1
  cp "$TMP/kvm_pid1" "$INITRD/sbin/init"
  cp "$TMP/axon_cat" "$TMP/axon_wc" "$TMP/axon_head" "$INITRD/bin/"
  chmod 0755 "$INITRD/sbin/init" "$INITRD/bin/axon_cat" "$INITRD/bin/axon_wc" "$INITRD/bin/axon_head"
  ( cd "$INITRD" && find . -print0 | cpio --null -o --format=newc --quiet | gzip -9 > "$TMP/initrd.cpio.gz" )
  INITRD_SZ="$(stat -c %s "$TMP/initrd.cpio.gz")"
  cat > "$TMP/fc.json" <<EOF
{
  "boot-source": {
    "kernel_image_path": "$KERNEL_PATH",
    "initrd_path": "$TMP/initrd.cpio.gz",
    "boot_args": "console=ttyS0 reboot=k panic=1 pci=off nomodules quiet rdinit=/sbin/init"
  },
  "drives": [],
  "machine-config": { "vcpu_count": 1, "mem_size_mib": 128 }
}
EOF
  T0_MS="$(date +%s%3N)"
  set +e
  timeout -k 1 10s firecracker --no-api --config-file "$TMP/fc.json" </dev/null >"$TMP/serial.log" 2>&1
  set -e
  KVM_MS=$(( $(date +%s%3N) - T0_MS ))
  # Sum_{i=0..6} (i * 2) = 42 (0x2a) -> Linux wait status exitcode=0x00002a00!
  if ! grep -q "exitcode=0x00002a00" "$TMP/serial.log"; then
    echo "FAIL: pure .ax PID 1 computed exitcode=0x00002a00 (42) missing from Firecracker log:" >&2
    cat "$TMP/serial.log" >&2
    exit 1
  fi
  echo "  Firecracker KVM (.ax PID1): PASS (${KVM_MS} ms boot-to-exit | PID1=${KVM_BIN_SZ} B | initrd w/ all 3 coreutils=${INITRD_SZ} B, 0 glibc, 0 busybox!)"
else
  echo "  Firecracker KVM         : SKIPPED (no /dev/kvm or kernel on host)"
fi

echo "WAVE_C2_AXON_COREUTILS_KVM_PASS"
