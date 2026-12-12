#!/usr/bin/env python3
"""Stage 3 — Mechanical Kconfig validator for os/kernel/axon_modern_x86_64.config."""
import json
import re
import sys
from pathlib import Path

REQUIRED_ENABLED = {
    "CONFIG_64BIT": "y",
    "CONFIG_SMP": "y",
    "CONFIG_EFI": "y",
    "CONFIG_EFI_STUB": "y",
    "CONFIG_CGROUPS": "y",
    "CONFIG_MEMCG": "y",
    "CONFIG_NAMESPACES": "y",
    "CONFIG_SECCOMP": "y",
    "CONFIG_SECCOMP_FILTER": "y",
    "CONFIG_SECURITY_LANDLOCK": "y",
    "CONFIG_BPF_SYSCALL": "y",
    "CONFIG_MEMFD_CREATE": "y",
    "CONFIG_IO_URING": "y",
    "CONFIG_IOMMU_SUPPORT": "y",
    "CONFIG_VFIO_PCI": "y",
    "CONFIG_DRM_AMDGPU": "y",
    "CONFIG_HSA_AMD": "y",
    "CONFIG_NVME_CORE": "y",
    "CONFIG_BTRFS_FS": "y",
    "CONFIG_OVERLAY_FS": "y",
    "CONFIG_SQUASHFS": "y",
    "CONFIG_NF_TABLES": "y",
    "CONFIG_WIREGUARD": "y",
    "CONFIG_USB_XHCI_HCD": "y",
    # Stage 4: PID-1 axond needs ELF exec, /proc, /sys and a TTY to boot.
    "CONFIG_BINFMT_ELF": "y",
    "CONFIG_PROC_FS": "y",
    "CONFIG_SYSFS": "y",
    "CONFIG_TTY": "y",
}

BANNED_LEGACY = [
    "CONFIG_IA32_EMULATION",
    "CONFIG_X86_X32_ABI",
    "CONFIG_ISA",
    "CONFIG_PCCARD",
    "CONFIG_BLK_DEV_FD",
    "CONFIG_ATA_PIIX",
    "CONFIG_SERIO_I8042",
    "CONFIG_AGP",
    "CONFIG_FB",
    "CONFIG_SOUND_OSS_CORE",
    "CONFIG_SYSVIPC",
    "CONFIG_REISERFS_FS",
    "CONFIG_JFS_FS",
    "CONFIG_HFS_FS",
    "CONFIG_MINIX_FS",
    "CONFIG_ISDN",
    "CONFIG_HAMRADIO",
    "CONFIG_FDDI",
]

SET_RE = re.compile(r"^(CONFIG_[A-Z0-9_]+)=(y|m|n|[0-9]+|0x[0-9a-fA-F]+|\".*\")$")
UNSET_RE = re.compile(r"^#\s+(CONFIG_[A-Z0-9_]+)\s+is not set$")


def validate(path: Path) -> dict:
    entries: dict[str, str | None] = {}
    errors: list[str] = []

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        m_unset = UNSET_RE.match(line)
        if m_unset:
            sym = m_unset.group(1)
            if sym in entries:
                errors.append(f"line {lineno}: duplicate symbol {sym}")
            entries[sym] = None
            continue
        if line.startswith("#"):
            continue
        m_set = SET_RE.match(line)
        if not m_set:
            errors.append(f"line {lineno}: invalid Kconfig syntax: {line!r}")
            continue
        sym, val = m_set.group(1), m_set.group(2)
        if sym in entries:
            errors.append(f"line {lineno}: duplicate symbol {sym}")
        entries[sym] = val

    for sym, want in REQUIRED_ENABLED.items():
        if entries.get(sym) != want:
            errors.append(f"missing required modern symbol {sym}={want} (got {entries.get(sym)!r})")

    for sym in BANNED_LEGACY:
        if sym not in entries or entries[sym] is not None:
            errors.append(f"legacy symbol {sym} must be explicitly unset (got {entries.get(sym)!r})")

    enabled_count = sum(1 for v in entries.values() if v is not None)
    disabled_count = sum(1 for v in entries.values() if v is None)
    return {
        "ok": len(errors) == 0,
        "config_path": str(path),
        "enabled_symbols": enabled_count,
        "explicitly_stripped_legacy": disabled_count,
        "errors": errors,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: validate_kernel_config.py <config_path>", file=sys.stderr)
        return 2
    rep = validate(Path(sys.argv[1]))
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
