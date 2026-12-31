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

BINS=(axond axonctl axon-sh axon-launcher axon-hud axon-browser axon-shield axon-mc)
COREUTILS=(axon_arch axon_b2sum axon_base32 axon_base64 axon_basename axon_box axon_cat axon_chgrp axon_chmod axon_chown axon_cksum axon_comm axon_cp axon_cut axon_date axon_dd axon_df axon_diff axon_dirname axon_du axon_echo axon_env axon_expand axon_expr axon_false axon_find axon_fold axon_grep axon_head axon_hostname axon_id axon_install axon_join axon_kill axon_link axon_ln axon_ls axon_md5sum axon_mkdir axon_mkfifo axon_mknod axon_mktemp axon_mv axon_nice axon_nl axon_nohup axon_nproc axon_od axon_paste axon_patch axon_printf axon_ps axon_pwd axon_readlink axon_realpath axon_rev axon_rm axon_rmdir axon_sed axon_seq axon_sha256sum axon_shuf axon_sleep axon_sort axon_split axon_stat axon_sync axon_tac axon_tail axon_tar axon_tee axon_test axon_timeout axon_touch axon_true axon_truncate axon_tr_upper axon_uname axon_unexpand axon_uniq_count axon_unlink axon_uptime axon_wc axon_whoami axon_xargs axon_yes)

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
install -m 0644 "$REPO_ROOT/os/desktop/mission_control.html" "$DESKTOP_DST/mission_control.html"
install -m 0644 "$REPO_ROOT/os/desktop/oobe_wizard.html" "$DESKTOP_DST/oobe_wizard.html"
install -m 0755 "$REPO_ROOT/os/desktop/plumbing/axon_plumbing.sh" "$DESKTOP_DST/plumbing/axon_plumbing.sh"

# Install non-destructive GDM Wayland session entry (ubuntu.desktop stays untouched)
sed "s|/usr/local/bin/axon-desktop-session|$BIN_DIR/axon-desktop-session|g" \
  "$REPO_ROOT/os/desktop/axon-desktop.desktop" > "$SESSIONS_DST"
chmod 0644 "$SESSIONS_DST"

echo "AXON_DESKTOP_OVERLAY_INSTALLED (session=$SESSIONS_DST, bin=$BIN_DIR, rollback=select Ubuntu at GDM)"
