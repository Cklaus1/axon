#!/usr/bin/env bash
# Wave I-3: end-to-end installer smoke suite for `axond install` / `axon-install`.
#
# Safety contract:
#   * everything happens under a private temp dir removed by the EXIT trap;
#   * no real block devices are touched (disk args are all /dev/nvme9n1 and every
#     plan is --dry-run only, so nothing is ever partitioned or formatted);
#   * the host /boot and the host Ubuntu install are never read or written.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/axon-installer-e2e.XXXXXX")"
AXOND_SOCKET="$TMP/e2e.sock"
AXOND_PID=""
AXOND_LOG="$TMP/axond.log"

# One EXIT trap: stop the daemon first (so no fd is held open), then remove the
# whole scratch tree. `--one-file-system` keeps the removal inside $TMP.
on_exit() {
  if [[ -n "$AXOND_PID" ]] && kill -0 "$AXOND_PID" 2>/dev/null; then
    kill "$AXOND_PID" 2>/dev/null || true
    wait "$AXOND_PID" 2>/dev/null || true
  fi
  rm -rf --one-file-system "$TMP" 2>/dev/null || true
}
trap on_exit EXIT

say() { printf '  %s\n' "$*"; }
step() { printf '== %s ==\n' "$*"; }
fail() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- prerequisites
BIN=""
for prof in debug release; do
  if [[ -x "$REPO_ROOT/target/$prof/axond" && -x "$REPO_ROOT/target/$prof/axonctl" && -x "$REPO_ROOT/target/$prof/axon-install" ]]; then
    BIN="$REPO_ROOT/target/$prof"; break
  fi
done
[[ -n "$BIN" ]] || fail "no built axond/axonctl/axon-install in target/debug or target/release"
say "using binaries from $BIN"

AXOND="$BIN/axond"
AXONCTL="$BIN/axonctl"
AXON_INSTALL="$BIN/axon-install"

# The installer must never disturb a live cere-t4 tenant: assert the unit is
# active before we start, and still active after we finish.
CERE_UNIT=""
if command -v systemctl >/dev/null 2>&1; then
  if systemctl list-unit-files cere-t4.service >/dev/null 2>&1; then
    CERE_UNIT="cere-t4.service"
  elif systemctl show cere-t4.service >/dev/null 2>&1; then
    CERE_UNIT="cere-t4.service"
  fi
fi

if [[ -n "$CERE_UNIT" ]]; then
  step "cere-t4.service pre-check"
  [[ "$(systemctl is-active "$CERE_UNIT")" == "active" ]] \
    || fail "$CERE_UNIT is not active before the suite"
  say "$CERE_UNIT active"
fi
# ------------------------------------------------------------------- 1. probe
step "1) axond install probe"
PROBE_JSON="$TMP/probe.json"
"$AXOND" install probe >"$PROBE_JSON" 2>"$TMP/probe.err" || { cat "$TMP/probe.err"; fail "axond install probe"; }
python3 - "$PROBE_JSON" <<'PY' || fail "probe payload invalid"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("cpu_cores", 0) >= 1, d
assert "metal_target_hint" in d and d["metal_target_hint"], d
print("  probe ok: cpu_cores=%s metal_target_hint=%s" % (d["cpu_cores"], d["metal_target_hint"]))
PY

# -------------------------------------------- 2. plan for all six install modes
step "2) axon-install plan (6 modes, dry-run only)"
for mode in workstation dual-boot overlay compute ram fleet; do
  PLAN_ARGS=(plan --mode "$mode")
  case "$mode" in
    workstation|dual-boot|compute) PLAN_ARGS+=(--disk /dev/nvme9n1) ;;
  esac
  PLAN_ARGS+=(--prefix "$TMP/pfx_$mode")
  OUT="$TMP/plan_$mode.json"
  "$AXON_INSTALL" "${PLAN_ARGS[@]}" >"$OUT" 2>"$TMP/plan_$mode.err" || { cat "$TMP/plan_$mode.err"; fail "plan --mode $mode"; }
  python3 - "$OUT" "$mode" <<'PY' || fail "plan --mode $mode not dry_run"
import json, sys
path, mode = sys.argv[1], sys.argv[2]
d = json.load(open(path))
assert d.get("dry_run") is True, d
print("  plan %-12s mode=%-14s dry_run=True" % (mode, d.get("mode")))
PY
done

# ------------------------------- 3/4. overlay install, blueprint export, clone
step "3) axond install overlay --export-blueprint"
OV="$TMP/ov"
BP="$TMP/bp.json"
"$AXOND" install overlay --prefix "$OV" --export-blueprint "$BP" >"$TMP/ov.json" 2>"$TMP/ov.err" \
  || { cat "$TMP/ov.err"; fail "axond install overlay"; }
[[ -f "$BP" ]] || fail "blueprint not exported to $BP"
[[ -d "$OV/pkg_store" ]] || fail "overlay pkg_store missing under $OV"
OV_SHA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['blueprint_sha256'])" "$BP")"
say "overlay blueprint_sha256=$OV_SHA"

step "4) axon-install from-blueprint (fleet clone)"
CLONE="$TMP/clone"
"$AXON_INSTALL" from-blueprint "$BP" --prefix "$CLONE" --source-store "$OV/pkg_store" \
  >"$TMP/clone.json" 2>"$TMP/clone.err" || { cat "$TMP/clone.err"; fail "axon-install from-blueprint"; }
CLONE_SHA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['blueprint']['blueprint_sha256'])" "$TMP/clone.json")"
[[ "$CLONE_SHA" == "$OV_SHA" ]] || fail "blueprint_sha256 mismatch: $CLONE_SHA != $OV_SHA"
say "clone blueprint_sha256 matches ($CLONE_SHA)"

# ------------------------------------- 5. installed overlay boots under axond
step "5) live axond on the installed overlay"
"$AXOND" --socket "$AXOND_SOCKET" --root "$OV/worlds" --max-connections 1 \
  >"$AXOND_LOG" 2>&1 &
AXOND_PID=$!
for _ in $(seq 1 50); do
  [[ -S "$AXOND_SOCKET" ]] && break
  sleep 0.1
done
[[ -S "$AXOND_SOCKET" ]] || { cat "$AXOND_LOG"; fail "axond did not create $AXOND_SOCKET"; }
"$AXONCTL" --socket "$AXOND_SOCKET" status >"$TMP/status.json" 2>"$TMP/status.err" \
  || { cat "$AXOND_LOG" "$TMP/status.err"; fail "axonctl status"; }
python3 - "$TMP/status.json" <<'PY' || fail "axonctl status payload invalid"
import json, sys
d = json.load(open(sys.argv[1]))
assert "session_id" in d or "tenant" in d, d
print("  axond status ok: tenant=%s session=%s" % (d.get("tenant"), d.get("session_id")))
PY
wait "$AXOND_PID"
AXOND_PID=""
grep -q "shutdown cleanly" "$AXOND_LOG" || fail "axond did not shut down cleanly (see $AXOND_LOG)"
say "axond booted the installed overlay and shut down cleanly"

# ---------------------------- 6. scripted interactive TUI wizard (mode 3 overlay)
step "6) axon-install wizard (scripted)"
WIZ="$TMP/wiz"
printf "3\n%s\ny\n" "$WIZ" | "$AXON_INSTALL" wizard >"$TMP/wiz.json" 2>"$TMP/wiz.err" \
  || { cat "$TMP/wiz.err"; fail "axon-install wizard"; }
[[ -f "$WIZ/blueprint.json" ]] || fail "wizard did not write $WIZ/blueprint.json"
say "wizard wrote $WIZ/blueprint.json"

# ---------------------------------- 7. rollback-ubuntu (keep) and --purge clone
step "7) axond install rollback-ubuntu (worlds preserved)"
"$AXOND" install rollback-ubuntu --prefix "$OV" >"$TMP/rb_keep.json" 2>"$TMP/rb_keep.err" \
  || { cat "$TMP/rb_keep.err"; fail "rollback-ubuntu (keep)"; }
[[ -d "$OV/worlds.preserved" ]] || fail "$OV/worlds.preserved was not kept"
[[ ! -e "$OV/blueprint.json" ]] || fail "$OV/blueprint.json should have been removed"
python3 -c "import json,sys; assert json.load(open(sys.argv[1]))['host_ubuntu_restored'] is True" "$TMP/rb_keep.json" \
  || fail "rollback did not report host_ubuntu_restored"
say "worlds preserved at $OV/worlds.preserved, blueprint.json removed"

step "7b) axon-install rollback-ubuntu --purge (clone removed)"
"$AXON_INSTALL" rollback-ubuntu --prefix "$CLONE" --purge >"$TMP/rb_purge.json" 2>"$TMP/rb_purge.err" \
  || { cat "$TMP/rb_purge.err"; fail "rollback-ubuntu --purge"; }
[[ ! -e "$CLONE" ]] || fail "$CLONE still exists after --purge"
python3 -c "import json,sys; assert json.load(open(sys.argv[1]))['host_ubuntu_restored'] is True" "$TMP/rb_purge.json" \
  || fail "purge rollback did not report host_ubuntu_restored"
say "clone prefix $CLONE completely removed"

# ------------------------------------------- post-check: tenant untouched again
if [[ -n "$CERE_UNIT" ]]; then
  step "cere-t4.service post-check"
  [[ "$(systemctl is-active "$CERE_UNIT")" == "active" ]] \
    || fail "$CERE_UNIT is not active after the suite"
  say "$CERE_UNIT still active"
fi

printf 'INSTALLER_E2E_PASS\n'
exit 0
