"""CERE-Repo-50: multi-file repository benchmark + read-only shadow-traffic replayer (PM Gap #3).

* 50 distinct repo-level SWE tasks (30 Python, 20 Rust), each a real multi-file project whose
  starter fails a real subprocess/rustc grade and whose reference files pass it.
* SHA-256 suite seal and zero-overlap audit against Split-B (Gold-100) and Split-C (Holdout-B).
* Anonymizing, read-only prod-log -> dev (:18309) replayer; the prod port :18307 is hard-blocked.
All timestamps are US Eastern (never UTC).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from string import Template
from typing import Any, Callable, Iterable
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
PROD_PORT = 18307
DEFAULT_DEV_ENDPOINT = "http://127.0.0.1:18309"
TRACKS = ("config_and_routing", "ledger_and_accounting", "parser_and_ast",
          "state_machine_and_queue", "crypto_and_integrity")


def now_et_str() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ProdEndpointBlockedError(RuntimeError):
    """Raised when anything targets production GPU1 (:18307)."""


def assert_dev_endpoint_only(endpoint: str) -> str:
    parsed = urlparse(endpoint if "://" in endpoint else f"http://{endpoint}")
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port == PROD_PORT or re.search(rf":0*{PROD_PORT}(?!\d)", endpoint):
        raise ProdEndpointBlockedError(f"production endpoint :{PROD_PORT} is blocked: {endpoint!r}")
    return endpoint


# --------------------------------------------------------------------------- task model
def _validate_relative_path(rel_path: str) -> str:
    p = PurePosixPath(rel_path.replace("\\", "/"))
    if not rel_path or p.is_absolute() or re.match(r"^[A-Za-z]:", rel_path) or ".." in p.parts:
        raise ValueError(f"unsafe relative path: {rel_path!r}")
    return str(p)


@dataclasses.dataclass(frozen=True)
class RepoTask:
    task_id: str
    language: str
    track: str
    title: str
    prompt: str
    files: dict[str, str]
    reference_files: dict[str, str]
    test_file_path: str
    test_code: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"CERE-REPO-\d{3}", self.task_id):
            raise ValueError(f"bad task id {self.task_id!r}")
        if self.language not in ("python", "rust") or self.track not in TRACKS:
            raise ValueError(f"bad language/track for {self.task_id}")
        if len(self.files) < 2:
            raise ValueError(f"{self.task_id} needs >= 2 source files")
        for path in (*self.files, *self.reference_files, self.test_file_path):
            _validate_relative_path(path)


@dataclasses.dataclass
class _Arch:
    track: str
    title: str
    prompt: str
    files: dict[str, str]
    ref: dict[str, str]
    test_path: str
    test: str
    bug: dict[str, str] = dataclasses.field(default_factory=dict)
    fix: dict[str, str] = dataclasses.field(default_factory=dict)


def _render(tpl: dict[str, str], v: dict[str, str]) -> dict[str, str]:
    return {Template(p).substitute(v): Template(s).substitute(v) for p, s in tpl.items()}


def _build(arch: _Arch, lang: str, variants: list[dict[str, str]], start: int) -> list[RepoTask]:
    out = []
    for i, v in enumerate(variants):
        out.append(RepoTask(
            task_id=f"CERE-REPO-{start + i:03d}", language=lang, track=arch.track,
            title=Template(arch.title).substitute(v), prompt=Template(arch.prompt).substitute(v),
            files=_render(arch.files, {**v, **arch.bug}), reference_files=_render(arch.ref, {**v, **arch.fix}),
            test_file_path=Template(arch.test_path).substitute(v), test_code=Template(arch.test).substitute(v)))
    return out


def _vs(keys: str, rows: Iterable[tuple[Any, ...]]) -> list[dict[str, str]]:
    names = keys.split()
    return [{k: str(x) for k, x in zip(names, row)} for row in rows]


# --------------------------------------------------------------------------- Python archetypes
_HDR = "import os, sys\nsys.path.insert(0, os.environ['PYTHONPATH'])\n"
_INIT = {"$pkg/__init__.py": ""}

_PY_ROUTING = _Arch(
    "config_and_routing", "Longest-prefix routing in $pkg",
    "Repository `$pkg` maps request keys to targets: `$pkg/models.py` defines Rule and matches(), "
    "`$pkg/service.py` defines resolve(rules, key, default). Keys use the '$sep' separator. When several rules "
    "match key '${a}${sep}${b}${sep}x' (both '$a' and '$a$sep$b' are registered), resolve must pick the most specific "
    "(longest-prefix) rule rather than the first one listed; non-boundary prefixes never match. Fix the repo "
    "so tests/test_$pkg.py passes.",
    {**_INIT,
     "$pkg/models.py": 'from dataclasses import dataclass\nSEP = "$sep"\n\n@dataclass(frozen=True)\nclass Rule:\n'
                       '    prefix: str\n    target: str\n\ndef matches(rule: Rule, key: str) -> bool:\n'
                       '    return key == rule.prefix or key.startswith(rule.prefix + SEP)\n',
     "$pkg/service.py": "from $pkg.models import Rule, matches\n\ndef resolve(rules, key, default=None):\n"
                        "    for rule in rules:\n        if matches(rule, key):\n            return rule.target\n"
                        "    return default\n"},
    {"$pkg/service.py": "from $pkg.models import Rule, matches\n\ndef resolve(rules, key, default=None):\n"
                        "    best = None\n    for rule in rules:\n        if matches(rule, key) and (best is None or len(rule.prefix) > len(best.prefix)):\n"
                        "            best = rule\n    return best.target if best else default\n"},
    "tests/test_$pkg.py",
    _HDR + 'from $pkg.models import Rule\nfrom $pkg.service import resolve\n'
    'S = "$sep"\nrules = [Rule("$a", "$t1"), Rule("$a" + S + "$b", "$t2")]\n'
    'assert resolve(rules, "$a" + S + "$b" + S + "x") == "$t2"\nassert resolve(rules, "$a" + S + "other") == "$t1"\n'
    'assert resolve(rules, "$a" + "zz", "dflt") == "dflt"\nassert resolve(rules, "nope", "dflt") == "dflt"\nprint("ok")\n')

_PY_LEDGER = _Arch(
    "ledger_and_accounting", "Atomic batch posting in $pkg",
    "Repository `$pkg` keeps account balances: `$pkg/models.py` has Ledger.move() and InsufficientFunds, "
    "`$pkg/service.py` has apply_batch(ledger, txs). Accounts may dip to -$limit. A batch such as "
    "('$a','$b',$amt) twice starting from $a=$init must be all-or-nothing: on InsufficientFunds no balance "
    "changes. Fix the repo so tests/test_$pkg.py passes.",
    {**_INIT,
     "$pkg/models.py": "class InsufficientFunds(Exception):\n    pass\n\nclass Ledger:\n"
                       "    def __init__(self, balances, floor=0):\n        self.balances = dict(balances)\n        self.floor = floor\n\n"
                       "    def move(self, src, dst, amount):\n        if self.balances[src] - amount < self.floor:\n"
                       "            raise InsufficientFunds(src)\n        self.balances[src] -= amount\n"
                       "        self.balances[dst] = self.balances.get(dst, 0) + amount\n",
     "$pkg/service.py": "from $pkg.models import Ledger\n\ndef apply_batch(ledger, txs):\n    for src, dst, amount in txs:\n"
                        "        ledger.move(src, dst, amount)\n    return ledger.balances\n"},
    {"$pkg/service.py": "from $pkg.models import Ledger\n\ndef apply_batch(ledger, txs):\n"
                        "    trial = Ledger(ledger.balances, ledger.floor)\n    for src, dst, amount in txs:\n"
                        "        trial.move(src, dst, amount)\n    ledger.balances = trial.balances\n    return ledger.balances\n"},
    "tests/test_$pkg.py",
    _HDR + "from $pkg.models import Ledger, InsufficientFunds\nfrom $pkg.service import apply_batch\n"
    "led = Ledger({'$a': $init, '$b': 0}, floor=-$limit)\ntry:\n    apply_batch(led, [('$a', '$b', $amt)] * 2)\n"
    "    raise SystemExit('expected InsufficientFunds')\nexcept InsufficientFunds:\n    pass\n"
    "assert led.balances == {'$a': $init, '$b': 0}, led.balances\napply_batch(led, [('$a', '$b', $amt)])\n"
    "assert led.balances == {'$a': $init - $amt, '$b': $amt}\nprint('ok')\n")

_PY_PARSER = _Arch(
    "parser_and_ast", "Left-associative expression parsing in $pkg",
    "Repository `$pkg` evaluates integer expressions: `$pkg/models.py` has tokenize(), PREC and APPLY tables "
    "('/' and '%' are integer ops), `$pkg/service.py` has evaluate(text) using precedence climbing. Evaluating "
    "'$expr' must give $want: operators of equal precedence associate to the left. Fix the repo so "
    "tests/test_$pkg.py passes.",
    {**_INIT,
     "$pkg/models.py": "import re\n\nPREC = {'+': 1, '-': 1, '*': 2, '/': 2, '%': 2}\nAPPLY = {'+': lambda a, b: a + b, "
                       "'-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a // b, '%': lambda a, b: a % b}\n\n"
                       "def tokenize(text):\n    return re.findall(r'\\d+|[-+*/%]', text)\n",
     "$pkg/service.py": "from $pkg.models import PREC, APPLY, tokenize\n\ndef _parse(toks, pos, min_prec):\n"
                        "    lhs = int(toks[pos])\n    pos += 1\n    while pos < len(toks) and PREC[toks[pos]] >= min_prec:\n"
                        "        op = toks[pos]\n        p = PREC[op]\n        rhs, pos = _parse(toks, pos + 1, $next)\n"
                        "        lhs = APPLY[op](lhs, rhs)\n    return lhs, pos\n\ndef evaluate(text):\n"
                        "    return _parse(tokenize(text), 0, 1)[0]\n"},
    {"$pkg/service.py": "from $pkg.models import PREC, APPLY, tokenize\n\ndef _parse(toks, pos, min_prec):\n"
                        "    lhs = int(toks[pos])\n    pos += 1\n    while pos < len(toks) and PREC[toks[pos]] >= min_prec:\n"
                        "        op = toks[pos]\n        p = PREC[op]\n        rhs, pos = _parse(toks, pos + 1, $next)\n"
                        "        lhs = APPLY[op](lhs, rhs)\n    return lhs, pos\n\ndef evaluate(text):\n"
                        "    return _parse(tokenize(text), 0, 1)[0]\n"},
    "tests/test_$pkg.py",
    _HDR + "from $pkg.service import evaluate\nassert evaluate('2 + 3 * 4') == 14\nassert evaluate('$expr') == $want\nprint('ok')\n",
    bug={"next": "p"}, fix={"next": "p + 1"})

_PY_QUEUE = _Arch(
    "state_machine_and_queue", "FIFO-stable priority scheduling in $pkg",
    "Repository `$pkg` schedules jobs: `$pkg/models.py` defines Job, `$pkg/service.py` defines Scheduler.push(name, "
    "priority)/pop(). Lower priority numbers run first, and jobs with equal priority must pop in insertion order "
    "(first pushed, first popped), never alphabetical order. Pushing $jobs must pop as $want. Fix the repo so "
    "tests/test_$pkg.py passes.",
    {**_INIT,
     "$pkg/models.py": "from dataclasses import dataclass\n\n@dataclass\nclass Job:\n    name: str\n    priority: int\n",
     "$pkg/service.py": "import heapq\nfrom $pkg.models import Job\n\nclass Scheduler:\n    def __init__(self):\n"
                        "        self._heap = []\n        self._seq = 0\n\n    def push(self, name, priority):\n"
                        "        job = Job(name, priority)\n        heapq.heappush(self._heap, (job.priority, $tie job.name))\n"
                        "        self._seq += 1\n\n    def pop(self):\n        return heapq.heappop(self._heap)[-1]\n\n"
                        "    def __len__(self):\n        return len(self._heap)\n"},
    {"$pkg/service.py": "import heapq\nfrom $pkg.models import Job\n\nclass Scheduler:\n    def __init__(self):\n"
                        "        self._heap = []\n        self._seq = 0\n\n    def push(self, name, priority):\n"
                        "        job = Job(name, priority)\n        heapq.heappush(self._heap, (job.priority, $tie job.name))\n"
                        "        self._seq += 1\n\n    def pop(self):\n        return heapq.heappop(self._heap)[-1]\n\n"
                        "    def __len__(self):\n        return len(self._heap)\n"},
    "tests/test_$pkg.py",
    _HDR + "from $pkg.service import Scheduler\nJOBS = $jobs\ns = Scheduler()\nfor n, p in JOBS:\n    s.push(n, p)\n"
    "got = [s.pop() for _ in range(len(JOBS))]\nassert got == $want, got\nassert len(s) == 0\nprint('ok')\n",
    bug={"tie": ""}, fix={"tie": "self._seq,"})

_PY_CRYPTO = _Arch(
    "crypto_and_integrity", "Canonical HMAC-$alg sealing in $pkg",
    "Repository `$pkg` seals records: `$pkg/models.py` has canonical(record) -> bytes, `$pkg/service.py` has "
    "seal(record, key) (HMAC-$alg hex) and verify(). The tag must not depend on dict key order: canonical() must be "
    "compact JSON (separators ',' and ':'), sorted keys, non-ASCII preserved. Fix the repo so tests/test_$pkg.py passes.",
    {**_INIT,
     "$pkg/models.py": "import json\n\ndef canonical(record):\n    return json.dumps(record).encode('utf-8')\n",
     "$pkg/service.py": "import hmac\nfrom $pkg.models import canonical\n\ndef seal(record, key):\n"
                        "    return hmac.new(key, canonical(record), '$alg').hexdigest()\n\n"
                        "def verify(record, key, tag):\n    return hmac.compare_digest(seal(record, key), tag)\n"},
    {"$pkg/models.py": "import json\n\ndef canonical(record):\n    return json.dumps(record, sort_keys=True, "
                       "separators=(',', ':'), ensure_ascii=False).encode('utf-8')\n"},
    "tests/test_$pkg.py",
    _HDR + "import hmac, json\nfrom $pkg.service import seal, verify\nR1 = $record\nR2 = dict(reversed(list(R1.items())))\n"
    "K = b'$key'\nwant = hmac.new(K, json.dumps(R1, sort_keys=True, separators=(',', ':'), ensure_ascii=False)"
    ".encode('utf-8'), '$alg').hexdigest()\nassert seal(R1, K) == seal(R2, K) == want\nassert verify(R2, K, want)\n"
    "assert not verify({**R1, 'tampered': 1}, K, want)\nprint('ok')\n")


def _py_variants() -> list[tuple[_Arch, list[dict[str, str]]]]:
    routing = _vs("pkg sep a b t1 t2", [
        ("flagroute", ".", "checkout", "beta", "flags_default", "flags_beta"),
        ("gatewaymap", "/", "api", "v2", "upstream_a", "upstream_v2"),
        ("topicbus", ":", "orders", "eu", "bus_global", "bus_eu"),
        ("tenantdns", "-", "acme", "staging", "pool_prod", "pool_stage"),
        ("mqttrelay", "|", "sensors", "lab", "relay_main", "relay_lab"),
        ("pathshard", "::", "users", "hot", "shard_cold", "shard_hot")])
    ledger = _vs("pkg a b init limit amt", [
        ("walletcore", "alice", "bob", 100, 0, 60), ("escrowbook", "buyer", "seller", 500, 50, 300),
        ("payrollrun", "payroll", "staff", 1000, 0, 600), ("creditline", "acct_x", "acct_y", 250, 100, 200),
        ("tipsplit", "pool", "barista", 90, 10, 55), ("loyaltypts", "reserve", "member", 4000, 500, 2500)])
    parser = _vs("pkg expr want", [
        ("tariffcalc", "10 - 3 - 2", 5), ("unitratio", "100 / 5 / 2", 10), ("margincalc", "20 - 4 - 3 * 2", 10),
        ("bandsplit", "64 / 4 / 2 - 1", 7), ("wrapclock", "50 % 20 % 7", 3), ("rebatechain", "9 - 2 - 1 - 1", 5)])
    jobs = [("jobqueue", [("zeta", 2), ("alpha", 2), ("mid", 1), ("beta", 2), ("omega", 1)]),
            ("retrypool", [("w9", 3), ("w1", 3), ("urgent", 0), ("w5", 3)]),
            ("buildfarm", [("lint", 1), ("compile", 1), ("zip", 1), ("acl", 0), ("bench", 2), ("audit", 2)]),
            ("mailspool", [("welcome", 5), ("alert", 5), ("digest", 9), ("billing", 5)]),
            ("deployflow", [("canary", 2), ("blue", 2), ("green", 1), ("approve", 2)]),
            ("taskwheel", [("t_z", 4), ("t_b", 4), ("t_m", 4), ("t_a", 3)])]
    queue = [{"pkg": p, "jobs": repr(j), "want": repr([n for n, _ in sorted(j, key=lambda x: x[1])])} for p, j in jobs]
    crypto = [{"pkg": p, "alg": a, "key": k, "record": repr(r)} for p, a, k, r in [
        ("auditseal", "sha256", "k-audit", {"zone": "us-east", "amount": 42, "id": 7}),
        ("manifestsig", "sha512", "k-manifest", {"version": "1.2.0", "name": "pkg", "files": ["a", "b"]}),
        ("tokenstamp", "sha384", "k-token", {"sub": "u1", "exp": 1700, "aud": "dev"}),
        ("receiptmac", "sha224", "k-receipt", {"total": "9.99", "currency": "EUR", "item": "café"}),
        ("cfgfence", "sha3_256", "k-config", {"retries": 3, "nested": {"z": 1, "a": 2}, "env": "dev"}),
        ("eventchain", "sha3_512", "k-event", {"seq": 11, "kind": "open", "prev": "ab12"})]]
    return [(_PY_ROUTING, routing), (_PY_LEDGER, ledger), (_PY_PARSER, parser), (_PY_QUEUE, queue), (_PY_CRYPTO, crypto)]


# --------------------------------------------------------------------------- Rust archetypes
_RS_HDR = "#![allow(dead_code)]\nmod model;\nmod core;\n"
_RS_MAIN = {"src/main.rs": "mod model;\nmod core;\n\nfn main() {\n    println!(\"$crate_name demo\");\n}\n"}

_RS_ROUTING = _Arch(
    "config_and_routing", "Longest-prefix routing in crate $crate_name",
    "Rust crate `$crate_name` (src/model.rs, src/core.rs, src/main.rs with `mod core;`) resolves keys to targets with the "
    "'$sep' separator. core::resolve must return the target of the most specific (longest-prefix) matching rule for "
    "'${a}${sep}${b}${sep}x' where '$a' is listed before '$a$sep$b', not the first match. Make the crate compile and its main "
    "self-check pass.",
    {**_RS_MAIN,
     "src/model.rs": "pub struct Rule {\n    pub prefix: &'static str,\n    pub target: &'static str,\n}\n\n"
                     "pub fn matches(rule: &Rule, key: &str) -> bool {\n"
                     "    key == rule.prefix || key.starts_with(&format!(\"{}{}\", rule.prefix, \"$sep\"))\n}\n",
     "src/core.rs": "use crate::model::{matches, Rule};\n\npub fn resolve(rules: &[Rule], key: &str) -> Option<&'static str> {\n"
                    "    for r in rules {\n        if matches(r, key) {\n            return Some(r.target);\n        }\n    }\n    None\n}\n"},
    {"src/core.rs": "use crate::model::{matches, Rule};\n\npub fn resolve(rules: &[Rule], key: &str) -> Option<&'static str> {\n"
                    "    let mut best: Option<&Rule> = None;\n    for r in rules {\n"
                    "        if matches(r, key) && best.map_or(true, |b| r.prefix.len() > b.prefix.len()) {\n"
                    "            best = Some(r);\n        }\n    }\n    best.map(|r| r.target)\n}\n"},
    "src/main.rs",
    _RS_HDR + "use crate::model::Rule;\n\nfn main() {\n    let rules = [Rule { prefix: \"$a\", target: \"$t1\" }, "
    "Rule { prefix: \"$a$sep$b\", target: \"$t2\" }];\n"
    "    assert_eq!(crate::core::resolve(&rules, \"${a}${sep}${b}${sep}x\"), Some(\"$t2\"));\n"
    "    assert_eq!(crate::core::resolve(&rules, \"${a}${sep}z\"), Some(\"$t1\"));\n"
    "    assert_eq!(crate::core::resolve(&rules, \"${a}zz\"), None);\n    println!(\"ok\");\n}\n")

_RS_LEDGER = _Arch(
    "ledger_and_accounting", "Atomic batch posting in crate $crate_name",
    "Rust crate `$crate_name` (src/model.rs Tx, src/core.rs apply_batch, src/main.rs with `mod core;`) posts transfers "
    "between balances with a floor of $floor. A batch of two $amount-unit debits from an account holding $init must "
    "return Err(1) and leave every balance untouched (all-or-nothing). Make the crate compile and pass its self-check.",
    {**_RS_MAIN,
     "src/model.rs": "pub struct Tx {\n    pub from: usize,\n    pub to: usize,\n    pub amount: i64,\n}\n",
     "src/core.rs": "use crate::model::Tx;\n\npub fn apply_batch(bal: &mut [i64], txs: &[Tx], floor: i64) -> Result<(), usize> {\n"
                    "    for (i, t) in txs.iter().enumerate() {\n        if bal[t.from] - t.amount < floor {\n            return Err(i);\n        }\n"
                    "        bal[t.from] -= t.amount;\n        bal[t.to] += t.amount;\n    }\n    Ok(())\n}\n"},
    {"src/core.rs": "use crate::model::Tx;\n\npub fn apply_batch(bal: &mut [i64], txs: &[Tx], floor: i64) -> Result<(), usize> {\n"
                    "    let mut trial = bal.to_vec();\n    for (i, t) in txs.iter().enumerate() {\n"
                    "        if trial[t.from] - t.amount < floor {\n            return Err(i);\n        }\n"
                    "        trial[t.from] -= t.amount;\n        trial[t.to] += t.amount;\n    }\n    bal.copy_from_slice(&trial);\n    Ok(())\n}\n"},
    "src/main.rs",
    _RS_HDR + "use crate::model::Tx;\n\nfn main() {\n    let mut bal = [$init, 0];\n"
    "    let two = [Tx { from: 0, to: 1, amount: $amount }, Tx { from: 0, to: 1, amount: $amount }];\n"
    "    assert_eq!(crate::core::apply_batch(&mut bal, &two, $floor), Err(1));\n    assert_eq!(bal, [$init, 0]);\n"
    "    assert_eq!(crate::core::apply_batch(&mut bal, &two[..1], $floor), Ok(()));\n"
    "    assert_eq!(bal, [$init - $amount, $amount]);\n    println!(\"ok\");\n}\n")

_RS_PARSER = _Arch(
    "parser_and_ast", "Left-associative expression parsing in crate $crate_name",
    "Rust crate `$crate_name` (src/model.rs Tok/prec/apply, src/core.rs eval, src/main.rs with `mod core;`) evaluates "
    "integer expressions by precedence climbing. eval(\"$expr\") must equal $want: equal-precedence operators "
    "associate to the left. Make the crate compile and pass its self-check.",
    {**_RS_MAIN,
     "src/model.rs": "pub enum Tok {\n    Num(i64),\n    Op(char),\n}\n\npub fn prec(op: char) -> u8 {\n"
                     "    match op {\n        '+' | '-' => 1,\n        _ => 2,\n    }\n}\n\n"
                     "pub fn apply(op: char, a: i64, b: i64) -> i64 {\n    match op {\n        '+' => a + b,\n"
                     "        '-' => a - b,\n        '*' => a * b,\n        '/' => a / b,\n        _ => a % b,\n    }\n}\n",
     "src/core.rs": "use crate::model::{apply, prec, Tok};\n\nfn tokenize(src: &str) -> Vec<Tok> {\n"
                    "    let mut out = Vec::new();\n    let mut num: Option<i64> = None;\n    for c in src.chars() {\n"
                    "        if let Some(d) = c.to_digit(10) {\n            num = Some(num.unwrap_or(0) * 10 + d as i64);\n"
                    "        } else {\n            if let Some(n) = num.take() {\n                out.push(Tok::Num(n));\n            }\n"
                    "            if c != ' ' {\n                out.push(Tok::Op(c));\n            }\n        }\n    }\n"
                    "    if let Some(n) = num {\n        out.push(Tok::Num(n));\n    }\n    out\n}\n\n"
                    "fn parse(t: &[Tok], pos: &mut usize, min: u8) -> i64 {\n    let mut lhs = match t[*pos] {\n"
                    "        Tok::Num(n) => n,\n        _ => panic!(\"expected number\"),\n    };\n    *pos += 1;\n"
                    "    while *pos < t.len() {\n        let op = match t[*pos] {\n            Tok::Op(o) => o,\n            _ => break,\n        };\n"
                    "        let p = prec(op);\n        if p < min {\n            break;\n        }\n        *pos += 1;\n"
                    "        let rhs = parse(t, pos, $next);\n        lhs = apply(op, lhs, rhs);\n    }\n    lhs\n}\n\n"
                    "pub fn eval(src: &str) -> i64 {\n    let toks = tokenize(src);\n    let mut pos = 0;\n    parse(&toks, &mut pos, 1)\n}\n"},
    {"src/core.rs": ""},  # filled below (same template as starter with the fixed `next`)
    "src/main.rs",
    _RS_HDR + "fn main() {\n    assert_eq!(crate::core::eval(\"2 + 3 * 4\"), 14);\n"
    "    assert_eq!(crate::core::eval(\"$expr\"), $want);\n    println!(\"ok\");\n}\n",
    bug={"next": "p"}, fix={"next": "p + 1"})
_RS_PARSER.ref["src/core.rs"] = _RS_PARSER.files["src/core.rs"]

_RS_CRYPTO = _Arch(
    "crypto_and_integrity", "FNV-1a integrity digest in crate $crate_name",
    "Rust crate `$crate_name` (src/model.rs OFFSET/PRIME, src/core.rs digest/verify, src/main.rs with `mod core;`) "
    "computes a 64-bit FNV-1a checksum (xor the byte first, then multiply, wrapping) with parameters OFFSET=$offset and "
    "PRIME=$prime. digest(b\"$data\") must equal the published value and verify() must reject any other value. "
    "Make the crate compile and pass its self-check.",
    {**_RS_MAIN,
     "src/model.rs": "pub const OFFSET: u64 = $offset;\npub const PRIME: u64 = $prime;\n",
     "src/core.rs": "use crate::model::{OFFSET, PRIME};\n\npub fn digest(data: &[u8]) -> u64 {\n    let mut h = OFFSET;\n"
                    "    for &b in data {\n        $s1\n        $s2\n    }\n    h\n}\n\n"
                    "pub fn verify(data: &[u8], expected: u64) -> bool {\n    digest(data) == expected\n}\n"},
    {"src/core.rs": ""},
    "src/main.rs",
    _RS_HDR + "fn main() {\n    let d = crate::core::digest(b\"$data\");\n    assert_eq!(d, $want);\n"
    "    assert!(crate::core::verify(b\"$data\", $want));\n    assert!(!crate::core::verify(b\"$data\", $want ^ 1));\n    println!(\"ok\");\n}\n",
    bug={"s1": "h = h.wrapping_mul(PRIME);", "s2": "h ^= b as u64;"},
    fix={"s1": "h ^= b as u64;", "s2": "h = h.wrapping_mul(PRIME);"})
_RS_CRYPTO.ref["src/core.rs"] = _RS_CRYPTO.files["src/core.rs"]


def _fnv1a64(data: bytes, offset: int, prime: int) -> int:
    h = offset
    for b in data:
        h = ((h ^ b) * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _rs_variants() -> list[tuple[_Arch, list[dict[str, str]]]]:
    routing = _vs("crate_name sep a b t1 t2", [
        ("vhostmap", "/", "/api", "v2", "backend_a", "backend_v2"), ("dnsrouter", ".", "svc", "canary", "pool_a", "pool_canary"),
        ("pubsubkeys", ":", "events", "audit", "topic_all", "topic_audit"), ("lbtable", "-", "edge", "west", "lb_default", "lb_west"),
        ("modemux", "::", "net", "tls", "mod_net", "mod_tls")])
    ledger = _vs("crate_name init floor amount", [
        ("vaultbatch", 100, 0, 60), ("feeengine", 800, -100, 460), ("settlepad", 1000, 0, 700),
        ("refundq", 75, -5, 41), ("royaltysplit", 3000, -1000, 2100)])
    parser = _vs("crate_name expr want", [
        ("pricerule", "100 - 30 - 20 - 5", 45), ("ratiocalc", "81 / 3 / 3", 9), ("costmodel", "7 * 8 - 6 - 5", 45),
        ("ringindex", "90 % 40 % 7", 3), ("discountexpr", "200 / 10 / 4 - 2 - 1", 2)])
    crypto = []
    for name, off, prm, data in [("routesum", 14695981039346656037, 1099511628211, "route:v1/header"),
                                 ("ledgersum", 0x9E3779B97F4A7C15, 0x100000001B3, "ledger-entry-42"),
                                 ("statesum", 0xDEADBEEFCAFEBABE, 1099511628211, "state:ready->busy"),
                                 ("configsum", 0x0123456789ABCDEF, 1000003, "config.toml"),
                                 ("merklesum", 14695981039346656037, 1000000007, "merkle:leaf:7")]:
        crypto.append({"crate_name": name, "offset": f"{off}", "prime": f"{prm}", "data": data,
                       "want": f"{_fnv1a64(data.encode(), off, prm)}"})
    return [(_RS_ROUTING, routing), (_RS_LEDGER, ledger), (_RS_PARSER, parser), (_RS_CRYPTO, crypto)]


def build_cere_repo_50() -> list[RepoTask]:
    tasks: list[RepoTask] = []
    for lang, groups in (("python", _py_variants()), ("rust", _rs_variants())):
        for arch, variants in groups:
            tasks.extend(_build(arch, lang, variants, len(tasks) + 1))
    assert len(tasks) == 50 and len({t.task_id for t in tasks}) == 50
    return tasks


# --------------------------------------------------------------------------- grading
@dataclasses.dataclass
class RepoGradeResult:
    task_id: str
    passed: bool
    skipped: bool
    exit_code: int | None
    stdout: str
    stderr: str
    elapsed_ms: float
    graded_at_et: str


def find_rustc_binary() -> str | None:
    found = shutil.which("rustc")
    if found:
        return found
    cand = Path.home() / ".cargo/bin/rustc"
    return str(cand) if cand.exists() else None


def _run(cmd: list[str], cwd: str, env: dict[str, str], timeout: float) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout after {timeout}s: {exc.stderr or ''}"


def grade_repo_task(task: RepoTask, candidate_files: dict[str, str] | None = None,
                    timeout_sec: float = 15.0) -> RepoGradeResult:
    t0 = time.perf_counter()

    def done(passed: bool, code: int | None, out: str = "", err: str = "", skipped: bool = False) -> RepoGradeResult:
        return RepoGradeResult(task.task_id, passed, skipped, code, out[-4000:], err[-4000:],
                               (time.perf_counter() - t0) * 1000.0, now_et_str())

    rustc = find_rustc_binary() if task.language == "rust" else None
    if task.language == "rust" and rustc is None:
        return done(False, None, err="rustc unavailable", skipped=True)
    merged = {**task.files, **(candidate_files or {}), task.test_file_path: task.test_code}
    with tempfile.TemporaryDirectory(prefix="cere_repo50_") as tmp:
        for rel, text in merged.items():
            dest = Path(tmp) / _validate_relative_path(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1"}
        if task.language == "python":
            code, out, err = _run([sys.executable, "-I", str(Path(tmp) / task.test_file_path)], tmp, env, timeout_sec)
            return done(code == 0, code, out, err)
        bin_out = str(Path(tmp) / "bin_out")
        code, out, err = _run([str(rustc), "--edition", "2021", "-A", "warnings", task.test_file_path, "-o", bin_out],
                              tmp, env, timeout_sec * 4)
        if code != 0:
            return done(False, code, out, "compile failed: " + err)
        code, out2, err2 = _run([bin_out], tmp, env, timeout_sec)
        return done(code == 0, code, out + out2, err + err2)


# --------------------------------------------------------------------------- seal + overlap
def compute_repo_50_seal(tasks: Iterable[RepoTask]) -> str:
    return _sha([dataclasses.asdict(t) for t in sorted(tasks, key=lambda t: t.task_id)])


class RepoBenchmarkOverlapError(RuntimeError):
    """Raised when CERE-Repo-50 overlaps Split-B (Gold-100) or Split-C (Holdout-B)."""


@dataclasses.dataclass
class OverlapAudit:
    ok: bool
    checked_at_et: str
    repo_task_count: int
    split_b_count: int
    split_c_count: int
    id_collisions: list[str]
    prompt_collisions: list[str]
    shingle_overlaps: list[str]
    suite_seal_sha256: str


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_]+", " ", text.lower())).strip()


def _shingles(text: str, n: int = 6) -> set[str]:
    w = _norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def _load_splits() -> tuple[list[Any], list[Any]]:
    try:
        from tools.cere_intelligence.cere_gold_100 import build_cere_gold_100
        from tools.cere_intelligence.holdout_b_and_pareto import build_cere_gold_100_holdout_b
    except ModuleNotFoundError:  # invoked from outside the repo root
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tools.cere_intelligence.cere_gold_100 import build_cere_gold_100
        from tools.cere_intelligence.holdout_b_and_pareto import build_cere_gold_100_holdout_b
    return list(build_cere_gold_100()), list(build_cere_gold_100_holdout_b())


def check_zero_overlap_vs_splits(tasks: list[RepoTask], split_b_tasks: list[Any] | None = None,
                                 split_c_tasks: list[Any] | None = None) -> OverlapAudit:
    if split_b_tasks is None or split_c_tasks is None:
        b, c = _load_splits()
        split_b_tasks = b if split_b_tasks is None else split_b_tasks
        split_c_tasks = c if split_c_tasks is None else split_c_tasks
    others = [("B", t) for t in split_b_tasks] + [("C", t) for t in split_c_tasks]
    other_ids = {str(t.task_id) for _, t in others}
    other_norm = {_norm(str(t.prompt)): f"{s}:{t.task_id}" for s, t in others}
    other_sh: dict[str, str] = {}
    for s, t in others:
        for sh in _shingles(str(t.prompt)):
            other_sh.setdefault(sh, f"{s}:{t.task_id}")
    ids = sorted(t.task_id for t in tasks if t.task_id in other_ids)
    prompts = sorted(f"{t.task_id}~{other_norm[_norm(t.prompt)]}" for t in tasks if _norm(t.prompt) in other_norm)
    shingles = sorted({f"{t.task_id}~{other_sh[sh]}" for t in tasks for sh in _shingles(t.prompt) if sh in other_sh})
    audit = OverlapAudit(not (ids or prompts or shingles), now_et_str(), len(tasks), len(split_b_tasks),
                         len(split_c_tasks), ids, prompts, shingles, compute_repo_50_seal(tasks))
    if not audit.ok:
        raise RepoBenchmarkOverlapError(
            f"overlap: ids={ids[:3]} prompts={prompts[:3]} shingles={shingles[:3]} ({len(shingles)} total)")
    return audit


# --------------------------------------------------------------------------- shadow replay
_SCRUBBERS: list[tuple[str, re.Pattern[str], str]] = [
    ("bearer_token", re.compile(r"(?i)\bBearer\s+(?!\[TOKEN\])[A-Za-z0-9._~+/=-]{6,}"), "Bearer [TOKEN]"),
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                           r"xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,})"), "[API_KEY]"),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    ("ipv4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), "[IPV4]"),
    ("home_path", re.compile(r"/home/(?!\[USER\])[^/\s\"'\\]+"), "/home/[USER]"),
]
_ID_KEYS = {"user_id": "u_", "session_id": "s_"}


def _pseudo(value: Any, prefix: str) -> str:
    return prefix + hashlib.sha256(str(value).encode()).hexdigest()[:12]


def anonymize_prod_log_record(record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    counts: dict[str, int] = {}

    def scrub(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k in _ID_KEYS and v is not None and not str(v).startswith(_ID_KEYS[k]):
                    counts[k] = counts.get(k, 0) + 1
                    out[k] = _pseudo(v, _ID_KEYS[k])
                else:
                    out[k] = scrub(v)
            return out
        if isinstance(node, list):
            return [scrub(x) for x in node]
        if isinstance(node, str):
            for name, pat, repl in _SCRUBBERS:
                node, n = pat.subn(repl, node)
                if n:
                    counts[name] = counts.get(name, 0) + n
        return node

    return scrub(record), counts


def count_residual_pii(record: Any) -> int:
    """Number of raw PII/secret patterns still present in an (already scrubbed) record."""
    text = json.dumps(record, ensure_ascii=False)
    return sum(len(pat.findall(text)) for _, pat, _ in _SCRUBBERS)


@dataclasses.dataclass
class ShadowReplayReport:
    created_at_et: str
    dev_endpoint: str
    source: str
    records_seen: int
    records_replayed: int
    skipped_malformed: int
    redaction_counts: dict[str, int]
    residual_pii_count: int
    runner_errors: int
    results_digest_sha256: str
    seal_sha256: str


Runner = Callable[[dict[str, Any], str], Any]


def http_shadow_runner(timeout: float = 10.0) -> Runner:
    """Opt-in runner: POSTs the scrubbed record to <dev_endpoint>/v1/chat/completions (dev only)."""
    import urllib.request

    def run(record: dict[str, Any], endpoint: str) -> Any:
        assert_dev_endpoint_only(endpoint)
        req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(record).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - dev loopback only
            return {"status": resp.status}
    return run


def _read_records(src: Any) -> tuple[list[Any], int, str]:
    if isinstance(src, (str, Path)):
        recs, bad = [], 0
        with open(src, "r", encoding="utf-8") as fh:  # strictly read-only
            for line in fh:
                if not line.strip():
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        return recs, bad, f"file:{Path(src).name}"
    return list(src), 0, "records"


def replay_anonymized_shadow_traffic(prod_log_path_or_records: Any, dev_endpoint: str = DEFAULT_DEV_ENDPOINT,
                                     runner: Runner | None = None, max_records: int = 25) -> ShadowReplayReport:
    assert_dev_endpoint_only(dev_endpoint)
    raw, bad, source = _read_records(prod_log_path_or_records)
    totals: dict[str, int] = {}
    residual = errors = replayed = 0
    digests: list[str] = []
    for rec in [r for r in raw if isinstance(r, dict)][:max_records]:
        scrubbed, counts = anonymize_prod_log_record(rec)
        for k, n in counts.items():
            totals[k] = totals.get(k, 0) + n
        left = count_residual_pii(scrubbed)
        residual += left
        if left:  # never replay anything that still looks sensitive
            errors += 1
            continue
        assert_dev_endpoint_only(dev_endpoint)
        try:
            result = runner(scrubbed, dev_endpoint) if runner else {"dry_run": True}
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # runner failures are data, not crashes
            result, errors = {"error": type(exc).__name__}, errors + 1
        replayed += 1
        digests.append(_sha({"record": scrubbed, "result": result}))
    report = ShadowReplayReport(now_et_str(), dev_endpoint, source, len(raw), replayed, bad, dict(sorted(totals.items())),
                                residual, errors, _sha(digests), "")
    report.seal_sha256 = _sha({**dataclasses.asdict(report), "seal_sha256": ""})
    return report


def main() -> int:
    tasks = build_cere_repo_50()
    print(f"[{now_et_str()}] CERE-Repo-50 tasks={len(tasks)} seal={compute_repo_50_seal(tasks)}")
    audit = check_zero_overlap_vs_splits(tasks)
    print(f"zero-overlap vs Split-B({audit.split_b_count}) / Split-C({audit.split_c_count}): ok={audit.ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
