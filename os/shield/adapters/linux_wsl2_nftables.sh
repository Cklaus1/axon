#!/usr/bin/env bash
# Axon Shield — Linux / WSL2 nftables + Port-53 DNS Adapter (Dry-Run by default; zero host mutation)
set -euo pipefail

MODE="${1:---dry-run}"
cat <<'NFT'
table inet axon_shield {
  set tailscale_allowed {
    type ipv4_addr;
    flags interval;
    elements = { 100.64.0.0/10, 127.0.0.0/8 }
  }
  set quarantined_peers {
    type ipv4_addr;
  }
  chain input {
    type filter hook input priority 0; policy drop;
    iifname "lo" accept
    ct state established,related accept
    ip saddr @quarantined_peers counter drop
    ip saddr @tailscale_allowed accept
  }
}
NFT
if [[ "$MODE" == "--dry-run" ]]; then
  echo "# [axon-shield] dry-run nftables policy rendered (zero host mutation)" >&2
fi
