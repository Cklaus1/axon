#!/usr/bin/env bash
# Wave M3 (Option B — #3): Real Installable Debian `.deb` Overlay Packager.
# Strictly builds a `.deb` archive in a staging directory; NEVER invokes apt or dpkg -i on the host.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:---self-test}"

build_deb() {
  local out_deb="$1"
  local version="${2:-0.3.0}"
  local arch="${3:-amd64}"
  local stage
  stage="$(mktemp -d /tmp/axon_deb_stage.XXXXXX)"
  trap 'rm -rf --one-file-system "$stage"' RETURN

  mkdir -p \
    "$stage/DEBIAN" \
    "$stage/usr/local/bin" \
    "$stage/usr/share/wayland-sessions" \
    "$stage/usr/share/axon-os/desktop"

  cat > "$stage/DEBIAN/control" <<EOF
Package: axon-os-overlay
Version: ${version}
Section: utils
Priority: optional
Architecture: ${arch}
Maintainer: Axon OS Engineering <ops@axon.local>
Description: Non-destructive Axon OS Wayland desktop overlay & AI control plane
 Installs axond, axonctl, axon-sh, axon-mc, axon-shield, and Mission Control
 while preserving ubuntu.desktop for 1-click GDM rollback.
EOF

  cp "$REPO_ROOT/os/desktop/axon-desktop.desktop" "$stage/usr/share/wayland-sessions/axon-desktop.desktop"
  cp "$REPO_ROOT/os/desktop/mission_control.html" "$stage/usr/share/axon-os/desktop/mission_control.html"
  cp "$REPO_ROOT/os/desktop/oobe_wizard.html" "$stage/usr/share/axon-os/desktop/oobe_wizard.html"
  cp "$REPO_ROOT/os/desktop/axon-desktop-session" "$stage/usr/local/bin/axon-desktop-session"
  chmod 0755 "$stage/usr/local/bin/axon-desktop-session"

  for bin in axond axonctl axon-sh axon-launcher axon-hud axon-browser axon-shield axon-mc; do
    if [[ -x "$REPO_ROOT/target/release/$bin" ]]; then
      cp "$REPO_ROOT/target/release/$bin" "$stage/usr/local/bin/$bin"
      chmod 0755 "$stage/usr/local/bin/$bin"
    fi
  done

  mkdir -p "$(dirname "$out_deb")"
  dpkg-deb --root-owner-group --build "$stage" "$out_deb" >/dev/null
}

case "$MODE" in
  --self-test)
    tmp_out="$(mktemp -d /tmp/axon_deb_selftest.XXXXXX)"
    trap 'rm -rf --one-file-system "$tmp_out"' EXIT
    deb="$tmp_out/axon-os-overlay_0.3.0_amd64.deb"
    build_deb "$deb" "0.3.0" "amd64"
    dpkg-deb -I "$deb" | grep -q "Package: axon-os-overlay"
    dpkg-deb -c "$deb" | grep -q "usr/share/wayland-sessions/axon-desktop.desktop"
    dpkg-deb -c "$deb" | grep -q "usr/share/axon-os/desktop/mission_control.html"
    echo "WAVE_M3_DEB_PACKAGE_PASS"
    ;;
  --build)
    if [[ $# -lt 2 ]]; then
      echo "usage: $0 --build <out.deb> [version] [arch]" >&2
      exit 1
    fi
    build_deb "$2" "${3:-0.3.0}" "${4:-amd64}"
    echo "Built $2"
    ;;
  *)
    echo "usage: $0 --self-test | --build <out.deb> [version] [arch]" >&2
    exit 1
    ;;
esac
