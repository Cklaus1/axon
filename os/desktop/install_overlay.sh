#!/usr/bin/env bash
# Non-Destructive Axon OS Wayland Desktop Overlay Installer.
# Installs Axon OS desktop binaries, verified zero-glibc `.ax` coreutils, desktop configs,
# and `/usr/share/wayland-sessions/axon-desktop.desktop` while leaving `ubuntu.desktop`,
# `/boot`, `/etc/systemd`, `apt`/`dpkg`, `~/.config`, and GPU 1 completely untouched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PREFIX="/usr/local"
SHARE_DIR="/usr/share"
DRY_RUN=0
UNINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --share-dir) SHARE_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help)
      echo "Usage: install_overlay.sh [--prefix /usr/local] [--share-dir /usr/share] [--dry-run] [--uninstall]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

BIN_DIR="$PREFIX/bin"
DESKTOP_DST="$SHARE_DIR/axon-os/desktop"
SESSIONS_DST="$SHARE_DIR/wayland-sessions/axon-desktop.desktop"

BINS=(axond axonctl axon-sh axon-launcher axon-hud axon-browser)
COREUTILS=(axon_cat axon_wc axon_head axon_nl axon_tee axon_tr_upper axon_cksum axon_uniq_count axon_echo axon_grep axon_true axon_false axon_yes axon_cp axon_mv axon_rm axon_mkdir axon_chmod axon_ln axon_tail axon_ls axon_stat axon_cut axon_env axon_mktemp axon_sha256sum axon_sort axon_find axon_diff axon_patch axon_timeout axon_sed axon_box)

if [[ "$UNINSTALL" -eq 1 ]]; then
  echo "=== Uninstalling Axon OS Desktop Overlay (preserving Ubuntu & dotfiles) ==="
  rm -f "$SESSIONS_DST" "$BIN_DIR/axon-desktop-session"
  for b in "${BINS[@]}"; do rm -f "$BIN_DIR/$b"; done
  for u in "${COREUTILS[@]}"; do rm -f "$BIN_DIR/${u//_/-}"; done
  rm -rf --one-file-system "$DESKTOP_DST"
  echo "AXON_DESKTOP_OVERLAY_UNINSTALLED"
  exit 0
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Axon OS Desktop Overlay Install Plan (Dry Run) ==="
  echo "  bin dir        : $BIN_DIR"
  echo "  desktop assets : $DESKTOP_DST"
  echo "  GDM session    : $SESSIONS_DST (preserves ubuntu.desktop)"
  echo "  OS binaries    : ${BINS[*]} axon-desktop-session"
  echo "  .ax coreutils  : ${#COREUTILS[@]} zero-glibc ELF64 tools (${COREUTILS[*]})"
  for b in "${BINS[@]}"; do
    [[ -x "$REPO_ROOT/target/release/$b" ]] || { echo "FAIL: missing $REPO_ROOT/target/release/$b" >&2; exit 1; }
  done
  [[ -x "$REPO_ROOT/target/release/axon" ]] || { echo "FAIL: missing $REPO_ROOT/target/release/axon" >&2; exit 1; }
  echo "AXON_DESKTOP_OVERLAY_DRY_RUN_PASS"
  exit 0
fi

mkdir -p "$BIN_DIR" "$DESKTOP_DST/keymaps" "$DESKTOP_DST/plumbing" "$DESKTOP_DST/browser" "$(dirname "$SESSIONS_DST")"

for b in "${BINS[@]}"; do
  install -m 0755 "$REPO_ROOT/target/release/$b" "$BIN_DIR/$b"
done
install -m 0755 "$REPO_ROOT/os/desktop/axon-desktop-session" "$BIN_DIR/axon-desktop-session"

# Build & install verified zero-glibc `.ax` coreutils (`axon-cat`, `axon-wc`, `axon-head`)
TMP_CU="$(mktemp -d /tmp/axon_install_cu_XXXXXX)"
trap 'rm -rf --one-file-system "$TMP_CU"' EXIT
for u in "${COREUTILS[@]}"; do
  DASH_NAME="${u//_/-}"
  "$REPO_ROOT/target/release/axon" build --native "$REPO_ROOT/os/coreutils/${u}.ax" -o "$TMP_CU/$DASH_NAME" >/dev/null
  install -m 0755 "$TMP_CU/$DASH_NAME" "$BIN_DIR/$DASH_NAME"
done

# Stage desktop configs under $DESKTOP_DST (zero ~/.config mutation)
for f in hyprland.conf sway.conf kitty.conf mako.conf portals.conf kanshi.conf axon-desktop.desktop; do
  install -m 0644 "$REPO_ROOT/os/desktop/$f" "$DESKTOP_DST/$f"
done
install -m 0644 "$REPO_ROOT/os/desktop/keymaps/ubuntu.conf" "$DESKTOP_DST/keymaps/ubuntu.conf"
install -m 0644 "$REPO_ROOT/os/desktop/keymaps/vim.conf" "$DESKTOP_DST/keymaps/vim.conf"
install -m 0755 "$REPO_ROOT/os/desktop/plumbing/axon_plumbing.sh" "$DESKTOP_DST/plumbing/axon_plumbing.sh"

# Install non-destructive GDM Wayland session entry (ubuntu.desktop stays untouched)
sed "s|/usr/local/bin/axon-desktop-session|$BIN_DIR/axon-desktop-session|g" \
  "$REPO_ROOT/os/desktop/axon-desktop.desktop" > "$SESSIONS_DST"
chmod 0644 "$SESSIONS_DST"

echo "AXON_DESKTOP_OVERLAY_INSTALLED (session=$SESSIONS_DST, bin=$BIN_DIR, rollback=select Ubuntu at GDM)"
