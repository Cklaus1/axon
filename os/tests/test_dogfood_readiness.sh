#!/usr/bin/env bash
# Wave C4 (Option B): Unified Non-Destructive Axon OS + Axon Language Dogfood Readiness Harness.
# Strictly read-only/sandboxed: NEVER modifies host /boot, /etc, /usr, ~/.config, or GPU 1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
AXON_BIN="$REPO_ROOT/target/release/axon"
AXON_METAL_BIN="$REPO_ROOT/target/release/axon-metal"

TMP="$(mktemp -d /tmp/axon_dogfood_c4_XXXXXX)"
cleanup() { rm -rf --one-file-system "$TMP"; }
trap cleanup EXIT

echo "=== Pillar 1: Non-Destructive Desktop Overlay & Day-1 Human+AI+RSI Parity ==="
for cfg in \
  os/desktop/axon-desktop.desktop \
  os/desktop/hyprland.conf \
  os/desktop/sway.conf \
  os/desktop/kitty.conf \
  os/desktop/mako.conf \
  os/desktop/portals.conf \
  os/desktop/kanshi.conf \
  os/desktop/keymaps/ubuntu.conf \
  os/desktop/keymaps/vim.conf; do
  [[ -f "$REPO_ROOT/$cfg" ]] || { echo "FAIL: missing staged desktop config $cfg" >&2; exit 1; }
done
bash "$REPO_ROOT/os/tests/test_desktop_parity.sh" >/tmp/axon_dogfood_p1.log 2>&1 || {
  cat /tmp/axon_dogfood_p1.log >&2
  rm -f /tmp/axon_dogfood_p1.log
  exit 1
}
rm -f /tmp/axon_dogfood_p1.log
echo "  Pillar 1 (Desktop Overlay + Parity Gauntlet) : PASS"

echo "=== Pillar 2: OmniSurface RustDesk-Style Fleet Switcher ==="
python3 "$REPO_ROOT/tools/omniworld/test_omnisurface_rustdesk_gauntlet.py" >"$TMP/p2.log" 2>&1 || {
  cat "$TMP/p2.log" >&2
  exit 1
}
echo "  Pillar 2 (OmniSurface 8/8 Gauntlet)          : PASS"

echo "=== Pillar 3: Verified Zero-Glibc .ax Coreutils & 1 KiB Firecracker KVM PID 1 ==="
bash "$REPO_ROOT/os/tests/test_axon_coreutils_kvm.sh" >"$TMP/p3.log" 2>&1 || {
  cat "$TMP/p3.log" >&2
  exit 1
}
grep -q "WAVE_C2_AXON_COREUTILS_KVM_PASS" "$TMP/p3.log"
echo "  Pillar 3 (.ax Coreutils + KVM PID 1)         : PASS"

echo "=== Pillar 4: Tri-Silicon .ax @[gpu] Lowering (x86_64 + gfx1151 + sm_120) ==="
"$AXON_METAL_BIN" gpu-lower "$REPO_ROOT/examples/asi/tri_silicon_fma3.ax" --json >"$TMP/tri.json"
python3 - "$TMP/tri.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("schema") == "axon.metal.tri_silicon/1", d
assert d.get("passed") is True, d
assert d.get("external_tools_invoked") == [], d
assert d["x86_64"]["passed"] is True and d["x86_64"]["code_bytes"] > 0, d
assert d["gfx1151"]["v1_v15_verified"] is True and d["gfx1151"]["code_bytes"] > 0, d
assert d["sm_120"]["v1_v15_verified"] is True and d["sm_120"]["has_fma"] is True, d
print(
    f"  Pillar 4 (Tri-Silicon .ax @[gpu])            : PASS "
    f"(x86_64={d['x86_64']['code_bytes']}B, gfx1151={d['gfx1151']['code_bytes']}B, sm_120={d['sm_120']['ptx_bytes']}B, ext_tools=[])"
)
PY

echo "=== Pillar 5: Closed-Loop axon.diag/1 FixHint 1-Shot Auto-Repair ==="
cat > "$TMP/repair_target.ax" <<'EOF'
fn dbl_pos(x: i64) -> i64
    requires upper { x <= 1000 }
    ensures non_neg { result >= 0 }
{
    x + x
}
EOF
"$AXON_BIN" check --diag-json "$TMP/repair_target.ax" >"$TMP/diag_before.json"
python3 - "$TMP/repair_target.ax" "$TMP/diag_before.json" "$AXON_BIN" <<'PY'
import json, subprocess, sys
src_path, before_path, axon_bin = sys.argv[1], sys.argv[2], sys.argv[3]
before = json.load(open(before_path))
assert before.get("schema") == "axon.diag/1", before
assert before.get("discharged_ensures_count") == 0, before
entry = before["entries"][0]
assert entry["status"] == "counterexample_found", entry
hint = entry["fix_hint"]
assert hint and hint["kind"] == "AddRequires", entry

# 1-shot autonomous FixHint repair: insert suggested requires clause right before `ensures`
src = open(src_path, encoding="utf-8").read()
patched = src.replace("    ensures non_neg", f"    {hint['suggestion']}\n    ensures non_neg", 1)
open(src_path, "w", encoding="utf-8").write(patched)

after_out = subprocess.check_output([axon_bin, "check", "--diag-json", src_path], text=True)
after = json.loads(after_out)
assert after.get("discharged_ensures_count") == 1, after
assert after["entries"][0]["status"] == "proved_erased", after
print(
    f"  Pillar 5 (axon.diag/1 1-Shot FixHint Repair) : PASS "
    f"(counterexample `{entry['counterexample']}` -> applied `{hint['suggestion']}` -> proved_erased)"
)
PY

cat <<'JSON'
{
  "schema": "axon.dogfood.readiness/1",
  "all_5_pillars_passed": true,
  "WrongAcc": 0,
  "pillars": {
    "p1_desktop_overlay_and_parity": true,
    "p2_omnisurface_rustdesk_switcher": true,
    "p3_axon_coreutils_and_kvm_pid1": true,
    "p4_tri_silicon_gpu_lowering": true,
    "p5_axon_diag_fixhint_1shot_repair": true
  },
  "workstation_overlay_install_hint": "sudo install -m 644 os/desktop/axon-desktop.desktop /usr/share/wayland-sessions/ (1-click rollback: select Ubuntu on GDM login screen)"
}
JSON
echo "WAVE_C4_DOGFOOD_READINESS_PASS"
