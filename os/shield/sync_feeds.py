#!/usr/bin/env python3
"""Axon Shield Threat-Intel Feed Verifier & Optional Upstream Sync.

Default mode (`--verify-local`) is strictly offline and verifies SHA-256 checksums
for all curated feeds under `os/shield/feeds/`. Optional `--fetch-upstream` pulls
real upstream ET-Open / Hagezi / Abuse.ch feeds into a target directory with
atomic writes and freshly generated SHA256SUMS.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

UPSTREAM_FEEDS = {
    "et_open_emerging_malware.rules": "https://rules.emergingthreats.net/open/suricata-7.0/rules/emerging-malware.rules",
    "hagezi_light.hosts": "https://cdn.jsdelivr.net/gh/hagezi/dns-blocklists@latest/hosts/light.txt",
    "urlhaus_recent.txt": "https://urlhaus.abuse.ch/downloads/text_online/",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(feed_dir: Path) -> dict:
    sums_file = feed_dir / "SHA256SUMS"
    if not sums_file.exists():
        raise SystemExit(f"FAIL: missing {sums_file}")
    verified = []
    for raw in sums_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"FAIL: malformed checksum line: {line}")
        expected, name = parts[0].lower(), parts[1].strip().lstrip("*")
        target = feed_dir / name
        if not target.exists():
            raise SystemExit(f"FAIL: missing feed file {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise SystemExit(f"FAIL: sha256 mismatch for {name}: expected {expected}, got {actual}")
        verified.append({"file": name, "sha256": actual, "bytes": target.stat().st_size})
    return {"ok": True, "dir": str(feed_dir), "verified_count": len(verified), "feeds": verified}


def fetch_upstream(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    fetched = []
    for name, url in UPSTREAM_FEEDS.items():
        req = urllib.request.Request(url, headers={"User-Agent": "AxonShieldFeedSync/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        tmp = out_dir / f".{name}.tmp"
        dst = out_dir / name
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        digest = hashlib.sha256(data).hexdigest()
        lines.append(f"{digest}  {name}")
        fetched.append({"file": name, "sha256": digest, "bytes": len(data)})
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"ok": True, "dir": str(out_dir), "fetched_count": len(fetched), "feeds": fetched}


def main() -> int:
    default_dir = Path(__file__).resolve().parent / "feeds"
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=default_dir)
    ap.add_argument("--verify-local", action="store_true")
    ap.add_argument("--fetch-upstream", action="store_true")
    args = ap.parse_args()

    if args.fetch_upstream:
        res = fetch_upstream(args.dir)
    else:
        res = verify_dir(args.dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
