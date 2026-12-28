#!/usr/bin/env python3
"""cerebuild_signage_forge.py: Deterministic on-screen signage / HUD text forge."""
from __future__ import annotations
import json, sys
from typing import Any

def forge_signage(text: str, max_chars: int = 256) -> dict[str, Any]:
    if not isinstance(text, str): raise ValueError("text must be a string")
    truncated = text[:max_chars]
    return {"ok": True, "chars": len(truncated), "truncated": len(text) > max_chars}

def run_self_test() -> dict[str, Any]:
    r = forge_signage("hello" * 100, max_chars=50)
    assert r["ok"] and r["chars"] == 50 and r["truncated"]
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_signage_forge.py <text> [out.json]"); return 2
    out = json.dumps(forge_signage(argv[1]), ensure_ascii=False)
    if len(argv) >= 3:
        with open(argv[2], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())