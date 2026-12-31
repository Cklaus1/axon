#!/usr/bin/env python3
"""CereGraph: Proof-Carrying 5-Ring Cognitive DAG & Evolutionary Merge Engine.

Canonical CLI and Python entrypoint for CereGraph (superseding the `CereVCS` working name
while remaining 100% wire-compatible with `cere_vcs.py` and `/var/lib/axon-forge/cere_vcs/`).
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from cere_vcs import (  # noqa: E402,F401
    CereVCSStore as CereGraphStore,
    DEFAULT_EXTRACTED_DIR,
    DEFAULT_STORE_DIR as DEFAULT_CEREGRAPH_STORE,
    DEFAULT_TELEMETRY_DIR,
    DEFAULT_TKG_DB,
    SCHEMA_COMMIT,
    _collect_live_metrics,
    atomic_rollback,
    causal_bisect,
    default_ring_files,
    evolutionary_pr_smelt,
    main,
    run_self_test,
    semantic_diff,
    snapshot,
)

# Backwards-compatible aliases
CereVCSStore = CereGraphStore
DEFAULT_STORE_DIR = DEFAULT_CEREGRAPH_STORE

if __name__ == "__main__":
    raise SystemExit(main())
