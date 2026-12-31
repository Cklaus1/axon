#!/usr/bin/env bash
# Axon OS Everyday Desktop Plumbing Wrapper (Wave D4) — read-only status by default.
set -euo pipefail

cmd="${1:-status}"

has_bin() { command -v "$1" >/dev/null 2>&1 && echo true || echo false; }

case "$cmd" in
  status)
    printf '{"schema":"axon.os.plumbing/1","audio_wpctl":%s,"net_nmcli":%s,"net_iwctl":%s,"bluetoothctl":%s,"wl_copy":%s,"notify_send":%s,"mako":%s,"grim":%s,"ssh_agent":%s}\n' \
      "$(has_bin wpctl)" \
      "$(has_bin nmcli)" \
      "$(has_bin iwctl)" \
      "$(has_bin bluetoothctl)" \
      "$(has_bin wl-copy)" \
      "$(has_bin notify-send)" \
      "$(has_bin mako)" \
      "$(has_bin grim)" \
      "$([ -n "${SSH_AUTH_SOCK:-}" ] && echo true || echo false)"
    ;;
  audio)
    if command -v wpctl >/dev/null 2>&1; then
      wpctl get-volume @DEFAULT_AUDIO_SINK@ 2>/dev/null || echo "audio: unavailable (headless)"
    else
      echo "audio: wpctl not installed"
    fi
    ;;
  net)
    if command -v nmcli >/dev/null 2>&1; then
      nmcli -t -f DEVICE,TYPE,STATE dev status 2>/dev/null || echo "net: nmcli unavailable"
    else
      echo "net: nmcli not installed"
    fi
    ;;
  bt)
    if command -v bluetoothctl >/dev/null 2>&1; then
      bluetoothctl show 2>/dev/null | head -n 5 || echo "bt: controller unavailable"
    else
      echo "bt: bluetoothctl not installed"
    fi
    ;;
  power)
    for ps in /sys/class/power_supply/*; do
      [ -d "$ps" ] || continue
      echo "$(basename "$ps"): $(cat "$ps/status" 2>/dev/null || echo unknown) $(cat "$ps/capacity" 2>/dev/null || true)"
    done
    ;;
  keyring)
    echo "SSH_AUTH_SOCK=${SSH_AUTH_SOCK:-unset}"
    ;;
  *)
    echo "Usage: axon_plumbing.sh [status|audio|net|bt|power|keyring]" >&2
    exit 2
    ;;
esac
