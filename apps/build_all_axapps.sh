#!/usr/bin/env bash
# Wave A1-2 (Option A+D) — Zero-Coupling Default Apps Auditor, Packager & Verifier.
# Audits every app in apps/ with `axonctl app audit`, builds signed `.axapp` bundles,
# verifies every signature + Merkle root, and proves fail-closed tamper rejection.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AXONCTL="${AXONCTL_BIN:-/usr/local/bin/axonctl}"
if [[ ! -x "$AXONCTL" ]]; then
  echo "error: axonctl not found at $AXONCTL" >&2
  exit 1
fi

MODE="${1:---self-test}"
APP_DIRS=(
  "axon-notes"
  "axon-files"
  "axon-edit"
  "axon-vault"
  "axon-capture"
  "axon-preview"
  "axon-pim"
  "axon-browser"
  "axon-companion"
)

audit_workspace() {
  local audit_json
  audit_json="$("$AXONCTL" app audit "$SCRIPT_DIR")"
  local count
  count="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); assert len(d) == 9, f"expected 9 apps, got {len(d)}"; print(len(d))' <<< "$audit_json")"
  echo "Audited $count zero-coupling default apps in $SCRIPT_DIR"
}

pack_and_verify_all() {
  local out_dir="$1"
  local sign_key="$2"
  mkdir -p "$out_dir"
  for app_dir in "${APP_DIRS[@]}"; do
    local full_dir="$SCRIPT_DIR/$app_dir"
    local app_id
    app_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$full_dir/app.axon.json")"
    local bundle="$out_dir/${app_id}.axapp"
    "$AXONCTL" app pack "$full_dir" "$bundle" --key "$sign_key" > /dev/null
    "$AXONCTL" app verify "$bundle" --key "$sign_key" > /dev/null
    echo "Packed & verified: $bundle"
  done
}

case "$MODE" in
  --self-test)
    tmp_out="$(mktemp -d /tmp/axon_apps_selftest.XXXXXX)"
    trap 'rm -rf --one-file-system "$tmp_out"' EXIT
    TEST_KEY="axon-default-apps-selftest-key-2026"
    audit_workspace
    pack_and_verify_all "$tmp_out" "$TEST_KEY"

    # Prove fail-closed tamper rejection on a mutated copy
    tampered="$tmp_out/tampered.axapp"
    python3 -c '
import json, sys
b = json.load(open(sys.argv[1]))
first_key = next(iter(b["files"]))
b["files"][first_key] = "0" * 64
json.dump(b, open(sys.argv[2], "w"))
' "$tmp_out/axon.notes.axapp" "$tampered"
    if "$AXONCTL" app verify "$tampered" --key "$TEST_KEY" >/dev/null 2>&1; then
      echo "FAIL: tampered .axapp bundle was unexpectedly accepted!" >&2
      exit 1
    fi
    if "$AXONCTL" app verify "$tmp_out/axon.notes.axapp" --key "wrong-key" >/dev/null 2>&1; then
      echo "FAIL: wrong signing key was unexpectedly accepted!" >&2
      exit 1
    fi
    echo "WAVE_A1_DEFAULT_APPS_PASS"
    ;;
  --build)
    if [[ $# -lt 2 ]]; then
      echo "usage: $0 --build <out_dir>" >&2
      exit 1
    fi
    BUILD_KEY="${AXON_APP_SIGNING_KEY:-axon-os-v0.3.0-local-dev-key}"
    audit_workspace
    pack_and_verify_all "$2" "$BUILD_KEY"
    (cd "$2" && sha256sum axon.*.axapp > SHA256SUMS)
    echo "WAVE_A1_DEFAULT_APPS_PASS"
    ;;
  *)
    echo "usage: $0 --self-test | --build <out_dir>" >&2
    exit 1
    ;;
esac
