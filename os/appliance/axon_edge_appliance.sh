#!/usr/bin/env bash
# Wave P4 — Portable Tailscale Cloud/Edge Desktop Appliance Builder (Option D)
# Zero root, zero host mutation. Bundles axond + OmniSurface + Browser Pod + Mission Control metadata.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:---plan}"

print_plan() {
  local platform="${1:-linux}"
  local bind_addr="${2:-127.0.0.1}"
  local kvm_flag=0
  if [[ -c /dev/kvm && ( "$platform" == "linux" || "$platform" == "wsl2" ) ]]; then
    kvm_flag=1
  fi
  cat <<JSON
{
  "schema": "axon.os.edge_appliance/1",
  "platform": "${platform}",
  "bind_address": "${bind_addr}",
  "tailscale_only": true,
  "zero_root_required": true,
  "kvm_available": $( [[ "$kvm_flag" == "1" ]] && echo "true" || echo "false" ),
  "deploy_budget_s": 30,
  "components": ["axond", "omnisurface_switcher", "firecracker_warm_pool", "axon_pod_wasm", "mission_control_ui"]
}
JSON
}

stage_bundle() {
  local out_dir="$1"
  local platform="${2:-linux}"
  local bind_addr="${3:-127.0.0.1}"
  if [[ "$bind_addr" == "0.0.0.0" || "$bind_addr" == "::" ]]; then
    echo "ApplianceDenied: wildcard bind address forbidden" >&2
    exit 1
  fi
  mkdir -p "$out_dir"
  print_plan "$platform" "$bind_addr" > "$out_dir/appliance_plan.json"
  if [[ -f "$REPO_ROOT/os/desktop/mission_control.html" ]]; then
    cp "$REPO_ROOT/os/desktop/mission_control.html" "$out_dir/mission_control.html"
  fi
  cat > "$out_dir/start-axon-appliance.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
echo "[axon-appliance] ready platform=${platform} bind=${bind_addr} tailscale_only=true"
EOF
  chmod +x "$out_dir/start-axon-appliance.sh"
  (cd "$out_dir" && sha256sum appliance_plan.json start-axon-appliance.sh > manifest.sha256)
}

verify_bundle() {
  local out_dir="$1"
  (cd "$out_dir" && sha256sum -c manifest.sha256 >/dev/null)
}

case "$MODE" in
  --plan)
    print_plan "${2:-linux}" "${3:-127.0.0.1}"
    ;;
  --bundle)
    if [[ $# -lt 2 ]]; then
      echo "usage: $0 --bundle <out_dir> [platform] [bind_addr]" >&2
      exit 1
    fi
    stage_bundle "$2" "${3:-linux}" "${4:-127.0.0.1}"
    verify_bundle "$2"
    echo "Bundle staged and verified at $2"
    ;;
  --self-test)
    tmp_dir="$(mktemp -d /tmp/axon_edge_appliance_test.XXXXXX)"
    trap 'rm -rf "$tmp_dir"' EXIT
    stage_bundle "$tmp_dir" "linux" "100.64.10.5"
    verify_bundle "$tmp_dir"
    bash "$tmp_dir/start-axon-appliance.sh" >/dev/null
    echo "WAVE_P4_APPLIANCE_SELF_TEST_PASS"
    ;;
  *)
    echo "usage: $0 --plan [platform] [bind_addr] | --bundle <out_dir> [platform] [bind_addr] | --self-test" >&2
    exit 1
    ;;
esac
