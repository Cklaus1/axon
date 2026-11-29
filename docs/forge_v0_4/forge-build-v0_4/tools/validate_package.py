#!/usr/bin/env python3
"""Structural validation of the Forge v0.4 draft package.

Checks schemas, fixtures, vector coverage, package rules and input hashes.
It exercises no runtime and establishes nothing about a Forge implementation.

    validate_package.py            verify
    validate_package.py --write    regenerate integration/INPUT_LOCK.json hashes and SHA256SUMS.txt
"""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT.parent.parent  # axon/docs
SUMS = ROOT / "SHA256SUMS.txt"
LOCK = ROOT / "integration" / "INPUT_LOCK.json"
FORBIDDEN_STATE = {"status", "state_machine", "approval_state", "lifecycle_state", "release_pointer", "promotion_state"}
FORBIDDEN_API = re.compile(r"forge\.intel\.[a-z_.]*\b(register|promote|approve|activate|release)\b")

failures = []
passed = 0


def check(ok, label):
    global passed
    if ok:
        passed += 1
    else:
        failures.append(label)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk(node, path, edit):
    parts = path.split(".")
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    last = int(parts[-1]) if isinstance(node, list) else parts[-1]
    edit(node, last)


def property_names(schema):
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                yield from value
            yield from property_names(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from property_names(item)


def package_files():
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and p != SUMS and "__pycache__" not in p.parts)


def main():
    write = "--write" in sys.argv[1:]

    schemas = {}
    for path in sorted((ROOT / "schemas").glob("*.schema.json")):
        name = path.name.removesuffix(".schema.json")
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
        schemas[name] = schema
        check(schema.get("$id") == f"https://axon-forge/spec/v0.4/{path.name}", f"{name}: $id")
        check(schema.get("additionalProperties") is False, f"{name}: closed root object")
        leaked = FORBIDDEN_STATE & set(property_names(schema))
        check(not leaked, f"{name}: lifecycle fields {sorted(leaked)}")

    fixtures = json.loads((ROOT / "conformance" / "fixtures.json").read_text())
    vectors = json.loads((ROOT / "conformance" / "vectors" / "core.json").read_text())
    vector_ids = [v["id"] for v in vectors]
    check(len(vector_ids) == len(set(vector_ids)), "vectors: unique ids")
    check(set(fixtures["bases"]) == set(schemas), "fixtures: one base per schema")

    exercised = set()
    for index, case in enumerate(fixtures["cases"]):
        doc = copy.deepcopy(fixtures["bases"][case["schema"]])
        for path, value in case.get("set", {}).items():
            walk(doc, path, lambda node, key, value=value: node.__setitem__(key, value))
        for path in case.get("delete", []):
            walk(doc, path, lambda node, key: node.__delitem__(key))
        valid = not list(Draft202012Validator(schemas[case["schema"]]).iter_errors(doc))
        check(valid == case["expect"], f"case {index} {case['vector']} {case['schema']}: expected valid={case['expect']}")
        exercised.add(case["vector"])
    check(exercised <= set(vector_ids), f"fixtures cite unknown vectors {sorted(exercised - set(vector_ids))}")
    schema_vectors = {v["id"] for v in vectors if v["checked_by"] == "schema"}
    check(schema_vectors <= exercised, f"schema vectors without a fixture {sorted(schema_vectors - exercised)}")

    api = (ROOT / "interfaces" / "forge-intelligence-api.md").read_text()
    calls = "\n".join(line for line in api.splitlines() if line.startswith("forge.intel."))
    check(not FORBIDDEN_API.search(calls), "I031: authority operation in API")

    lock = json.loads(LOCK.read_text())
    v03 = DOCS / lock["forge_v0_3"]["schemas_dir"]
    check(v03.is_dir(), "I032: v0.3 schema directory present")
    if v03.is_dir():
        clash = {p.name for p in v03.glob("*.schema.json")} & {f"{n}.schema.json" for n in schemas}
        check(not clash, f"I032: schema names reused from v0.3 {sorted(clash)}")

    for entry in lock["inputs"]:
        path = DOCS / entry["path"]
        if not path.is_file():
            check(False, f"input missing: {entry['path']}")
        elif write:
            entry["sha256"] = sha256(path)
        else:
            check(sha256(path) == entry["sha256"], f"input hash: {entry['path']}")
    if write:
        LOCK.write_text(json.dumps(lock, indent=2) + "\n")
        SUMS.write_text("".join(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in package_files()))
    else:
        recorded = dict(reversed(line.split("  ", 1)) for line in SUMS.read_text().splitlines())
        actual = {p.relative_to(ROOT).as_posix(): sha256(p) for p in package_files()}
        check(recorded == actual, "SHA256SUMS.txt matches package files")

    for label in failures:
        print(f"FAIL {label}")
    print(f"{passed} checks passed, {len(failures)} failed (structural only; no runtime behaviour tested)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
