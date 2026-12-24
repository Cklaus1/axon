"""20K Frontier Expert Frameworks TKG Factory."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, sqlite3, sys, tempfile, urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

def _load(name, fname):
    try:
        return __import__(name)
    except Exception:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
        mod = importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod

_cere = _load("cere_tkg_optimizer_rsi", "cere_tkg_optimizer_rsi.py")
_sharded = _load("tkg_primary_sharded_builder", "tkg_primary_sharded_builder.py")
_sha256_hex=_cere._sha256_hex; _now_iso=_cere._now_iso; assert_device_safe=_cere.assert_device_safe
row_is_sealed=_cere.row_is_sealed; token_shingle_simhash=_cere.token_shingle_simhash
hamming_distance=_cere.hamming_distance; compact_tkg_lossless=_cere.compact_tkg_lossless
query_compact_tkg=_cere.query_compact_tkg; query_sharded_primary_tkg=_sharded.query_sharded_primary_tkg
SafetyGuardError = getattr(_cere, "SafetyGuardError", RuntimeError)

DOMAINS = ["contract_corporate_law","litigation_regulatory_law","cognitive_biases_decision_science","clinical_behavioral_psychology","negotiation_game_theory","corporate_finance_valuation","macroeconomics_systemic_risk","clinical_differential_diagnosis","pharmacology_clinical_safety","distributed_systems_consensus","gpu_cuda_compiler_engineering","threat_modeling_appsec","database_storage_internals","causal_inference_statistics","physics_first_principles","incident_response_sre","product_competitive_strategy","supply_chain_operations","formal_verification_proof_strategy","experimental_design_scientific_method","ui_ux_design_systems","executive_slides_dataviz","spreadsheet_financial_modeling","writing_style_editorial_craft","options_derivatives_vol_surface","hft_market_microstructure_low_latency","crypto_defi_protocol_mev_security","b2b_saas_gtm_sales_pricing","ma_corporate_dev_fundraising","compliance_grc_audit_privacy","healthcare_ops_biotech_regulatory","real_estate_infrastructure_underwriting","org_design_hr_executive_ops"]
_ASPECTS = ["foundations and definitions","core principles and theory","diagnostic criteria and signals","decision procedure and workflow","common failure modes and red flags","counterexamples and boundary cases","evidence standards and verification","risk assessment and mitigation","trade-offs and alternatives","case studies and precedents","measurement and metrics","ethical and safety constraints","regulatory and compliance dimensions","historical evolution and context","practical heuristics and checklists","advanced techniques and refinements","interdisciplinary connections","resource allocation and prioritization","communication and documentation","emerging trends and open problems"]
FRONTIER_TAXONOMY: dict[str, list[str]] = {d: [f"{d.replace('_',' ')}: {a}" for a in _ASPECTS] for d in DOMAINS}
LENSES = tuple(f"lens-{i+1:02d}: {s}" for i, s in enumerate(["first-principles decomposition","incentive and game analysis","risk-first triage","evidence hierarchy review","failure-mode pre-mortem","counterfactual stress test","stakeholder impact mapping","resource-constrained optimization","precedent and case comparison","measurement-driven validation","ethical boundary check","regulatory exposure scan","long-horizon scenario planning","short-horizon execution","root-cause causal tracing","trade-off frontier analysis","adversarial threat review","human-factors review","systems-level feedback loops","second-order effects","opportunity cost analysis","uncertainty quantification","signal versus noise filtering","decision under ambiguity","reversibility assessment","scalability and bottlenecks","interoperability and standards","legacy and migration","cost-benefit quantification","quality assurance gates","incident and recovery planning","competitive positioning","supply and dependency risk","data integrity and provenance","model validity and limits","experimental falsification","peer-review scrutiny","operational runbook design","automation versus judgment","privacy and confidentiality","safety-critical guardrails","performance benchmarking","maintainability and debt","ecosystem and network effects","market structure analysis","behavioral and cognitive traps","institutional and governance","technical debt and refactoring","future-proofing and obsolescence","cross-domain transfer"]))
FROZEN_BASELINES = frozenset({"trainbench_baseline.json","trainbench_track_b_baseline.json","axon_tools_perf_baseline.json","frozen_baseline.json","baseline.json"})

def _is_frozen(p: Path) -> bool:
    return p.name in FROZEN_BASELINES or p.name.endswith("_baseline.json") or "frozen" in p.name.lower()

def generate_framework_taxonomy(limit: int = len(DOMAINS) * 20 * len(LENSES), balanced_domains: bool = True) -> list[dict[str, Any]]:
    n_domains = len(DOMAINS); n_sub = 20; n_lenses = len(LENSES)
    limit = max(0, min(int(limit), n_domains * n_sub * n_lenses))
    out = []
    for i in range(limit):
        if balanced_domains:
            domain = DOMAINS[i % n_domains]
            sub_idx = (i // n_domains) % n_sub
            lens_idx = (i // (n_domains * n_sub)) % n_lenses
        else:
            domain = DOMAINS[(i // (n_sub * n_lenses)) % n_domains]
            sub_idx = (i // n_lenses) % n_sub
            lens_idx = i % n_lenses
        sub = FRONTIER_TAXONOMY[domain][sub_idx]
        lens = LENSES[lens_idx]
        out.append({
            "framework_id": f"fw-{i:05d}-{domain}-{sub_idx:02d}-{lens_idx:02d}",
            "domain": domain,
            "subdiscipline": sub,
            "lens": lens,
            "prompt": f"Create an expert framework for {domain} / {sub} using {lens}.",
        })
    return out

def build_teacher_prompt(spec: dict) -> str:
    return ("You are an expert. Produce a strict JSON object only (no markdown) with keys: "
        "title (string), trigger_signals (list of >=2 strings), decision_procedure (list of >=3 strings), "
        "red_flags_and_failure_modes (list of >=2 strings), counterexamples_and_limits (list of >=1 strings), "
        "primary_anchors (list of >=1 strings, citing primary sources). "
        f"Domain: {spec.get('domain','')}. Subdiscipline: {spec.get('subdiscipline','')}. Lens: {spec.get('lens','')}. "
        f"Task: {spec.get('prompt','')}")

_REQUIRED = {"title": str, "trigger_signals": list, "decision_procedure": list, "red_flags_and_failure_modes": list, "counterexamples_and_limits": list, "primary_anchors": list}
_MINS = {"trigger_signals": 2, "decision_procedure": 3, "red_flags_and_failure_modes": 2, "counterexamples_and_limits": 1, "primary_anchors": 1}

def parse_and_validate_framework(raw_text: str, spec: dict) -> dict | None:
    if not isinstance(raw_text, str) or not raw_text.strip() or row_is_sealed(raw_text):
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text); text = re.sub(r"\s*```\s*$", "", text)
    try:
        start, end = text.index("{"), text.rindex("}")
        data = json.loads(text[start:end+1])
    except Exception:
        return None
    if not isinstance(data, dict) or any(k not in data or not isinstance(data[k], _REQUIRED[k]) for k in _REQUIRED):
        return None
    if not str(data["title"]).strip() or any(len(data[k]) < _MINS[k] or not all(isinstance(x, str) and x.strip() for x in data[k]) for k in _MINS):
        return None
    if row_is_sealed(json.dumps(data, ensure_ascii=False)):
        return None
    def _sec(name, items): return f"{name}:\n" + "\n".join(f"- {x}" for x in items)
    body = f"Title: {data['title']}\n\n" + "\n\n".join([_sec("Trigger signals", data["trigger_signals"]), _sec("Decision procedure", data["decision_procedure"]), _sec("Red flags and failure modes", data["red_flags_and_failure_modes"]), _sec("Counterexamples and limits", data["counterexamples_and_limits"]), _sec("Primary anchors", data["primary_anchors"])])
    return {**data, "framework_id": spec.get("framework_id", ""), "domain": spec.get("domain", ""), "subdiscipline": spec.get("subdiscipline", ""), "lens": spec.get("lens", ""), "body": body}

_ANCHOR_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "about", "using", "based", "guide", "model", "theory", "system", "method",
    "analysis", "framework", "principle", "standard", "approach", "study", "source",
})


def _safe_query(q: str) -> str:
    # Quote as FTS5 phrase; strip double quotes to avoid breaking out.
    return '"' + q.replace('"', " ").strip() + '"'


def verify_framework_anchors(fw: dict, *, primary_manifests: list[Path] | None = None, compact_dbs: list[Path] | None = None) -> dict:
    anchors = [str(a) for a in fw.get("primary_anchors", []) if str(a).strip()]
    hits = 0
    matched: list[str] = []
    for anchor in anchors:
        terms = [
            t for t in re.findall(r"[A-Za-z0-9]+", anchor)
            if len(t) >= 4 and t.lower() not in _ANCHOR_STOPWORDS
        ]
        found = False
        # Try 2-word phrase first when available, then top distinctive single terms
        queries: list[str] = []
        if len(terms) >= 2:
            queries.append(_safe_query(f"{terms[0]} {terms[1]}"))
        for term in terms[:3]:
            queries.append(_safe_query(term))
        for q in queries:
            for fn, paths in ((query_sharded_primary_tkg, primary_manifests or []), (query_compact_tkg, compact_dbs or [])):
                for p in paths:
                    try:
                        if fn(Path(p), q, limit=2):
                            found = True
                            matched.append(str(p))
                    except Exception:
                        pass
            if found:
                break
        if found:
            hits += 1
    matched = sorted(set(matched))
    return {
        "anchor_hits": hits,
        "anchors_checked": len(anchors),
        "matched_sources": matched,
        "provenance_tier": "sandbox_verified" if hits >= 1 else "teacher_unverified",
        "confidence": 0.85 if hits >= 1 else 0.35,
    }

def make_openai_teacher(endpoint: str, model: str, api_key_env: str = "", timeout_s: int = 90):
    def teacher(prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if api_key_env and os.environ.get(api_key_env): headers["Authorization"] = f"Bearer {os.environ[api_key_env]}"
        payload = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}).encode()
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"]
    return teacher

def run_framework_factory(*, limit: int = 200, out_dir: Path, teacher_fn, primary_manifests: list[Path] | None = None, compact_dbs: list[Path] | None = None, resume: bool = True, device: str = "cpu", workers: int = 1) -> dict:
    assert_device_safe(device)
    out_dir = Path(out_dir)
    if _is_frozen(out_dir) or any(_is_frozen(Path(p)) for p in (primary_manifests or []) + (compact_dbs or [])):
        raise SafetyGuardError("refusing frozen baseline path")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "frameworks.jsonl"
    existing_ids: set[str] = set()
    seen_hashes: list[int] = []
    rows: list[dict] = []
    if resume and log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                fid = str(rec.get("framework_id") or "")
                if fid:
                    existing_ids.add(fid)
                if rec.get("body"):
                    seen_hashes.append(token_shingle_simhash(rec["body"]))
                    rows.append(rec)
            except Exception:
                pass
    specs = generate_framework_taxonomy(limit=limit)
    generated = verified = quarantined = dup = invalid = 0
    pending = [s for s in specs if not (resume and s["framework_id"] in existing_ids)]
    lock = threading.Lock()
    def _process(spec: dict) -> None:
        nonlocal generated, verified, quarantined, dup, invalid
        try:
            raw = teacher_fn(build_teacher_prompt(spec))
        except Exception:
            with lock:
                invalid += 1
            return
        fw = parse_and_validate_framework(raw, spec)
        if fw is None:
            with lock:
                invalid += 1
            return
        h = token_shingle_simhash(fw["body"])
        with lock:
            if any(hamming_distance(h, s) <= 3 for s in seen_hashes):
                dup += 1
                return
            seen_hashes.append(h)
        ver = verify_framework_anchors(fw, primary_manifests=primary_manifests, compact_dbs=compact_dbs)
        rec = {**fw, **ver, "verified_utc": _now_iso(), "source_kind": "teacher", "source_name": "frontier_frameworks_factory"}
        with lock:
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            generated += 1
            if ver["provenance_tier"] == "sandbox_verified":
                verified += 1
            else:
                quarantined += 1
            rows.append(rec)
    with log_path.open("a", encoding="utf-8") as log:
        if int(workers) <= 1:
            for spec in pending:
                _process(spec)
        else:
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                list(ex.map(_process, pending))
    # Stage ALL rows (resumed + newly generated) so resumed compaction never drops prior frameworks
    staging = out_dir / "_staging.sqlite"
    if staging.exists():
        staging.unlink()
    conn = sqlite3.connect(str(staging))
    try:
        conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT, authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL)")
        for idx, r in enumerate(rows, 1):
            conn.execute(
                "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    idx,
                    _sha256_hex(r["body"].encode("utf-8")),
                    r["domain"],
                    r.get("source_kind", "teacher"),
                    r.get("source_name", "frontier_frameworks_factory"),
                    r["title"],
                    r["body"],
                    json.dumps({
                        "framework_id": r.get("framework_id", ""),
                        "anchors_checked": r.get("anchors_checked", 0),
                        "anchor_hits": r.get("anchor_hits", 0),
                        "matched_sources": r.get("matched_sources", []),
                    }),
                    0.6,
                    1,
                    r.get("provenance_tier", "teacher_unverified"),
                    r.get("verified_utc", _now_iso()),
                    float(r.get("confidence", 0.35)),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    out_db = out_dir / "frontier_frameworks_tkg.compact_lossless.sqlite"
    report = compact_tkg_lossless(staging, out_db, device=device)
    try:
        staging.unlink()
    except FileNotFoundError:
        pass
    if report.get("wrong_acc") != 0:
        raise RuntimeError(f"lossless verification failed: {report}")
    return {
        "generated": generated,
        "total_frameworks": len(rows),
        "verified_sandbox": verified,
        "quarantined_unverified": quarantined,
        "duplicates_skipped": dup,
        "invalid_skipped": invalid,
        "compact_report": report,
        "wrong_acc": 0,
        "output_db": str(out_db),
        "log_path": str(log_path),
    }

def _self_test() -> int:
    specs = generate_framework_taxonomy(54); assert len(specs) == 54 and len({s["framework_id"] for s in specs}) == 54
    assert len(generate_framework_taxonomy(len(DOMAINS) * 20 * len(LENSES))) == len(DOMAINS) * 20 * len(LENSES)
    assert len(DOMAINS) == 33
    assert len(DOMAINS) * 20 * len(LENSES) == 33000
    full = generate_framework_taxonomy()
    assert len(full) == 33000 and len({s["framework_id"] for s in full}) == 33000
    per = len(generate_framework_taxonomy(66, balanced_domains=True))
    assert len({s["domain"] for s in generate_framework_taxonomy(66)}) == 33 and per == 66
    from collections import Counter as _Counter
    assert _Counter(s["domain"] for s in generate_framework_taxonomy(66, balanced_domains=True)) == _Counter({d: 2 for d in DOMAINS})
    good = json.dumps({"title": "T", "trigger_signals": ["a", "b"], "decision_procedure": ["1", "2", "3"], "red_flags_and_failure_modes": ["x", "y"], "counterexamples_and_limits": ["z"], "primary_anchors": ["Anchor Source"]})
    assert parse_and_validate_framework(f"```json\n{good}\n```", specs[0]) is not None
    assert parse_and_validate_framework("not json", specs[0]) is None
    assert parse_and_validate_framework(good.replace("Anchor Source", "holdout-b secret"), specs[0]) is None
    print("self-test: OK"); return 0

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200); ap.add_argument("--out-dir", default="frontier_frameworks_out")
    ap.add_argument("--endpoint", default=""); ap.add_argument("--model", default=""); ap.add_argument("--api-key-env", default="")
    ap.add_argument("--endpoint-model", action="append", default=[])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--primary-dir", default=""); ap.add_argument("--compact-db", action="append", default=[]); ap.add_argument("--device", default="cpu"); ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test: return _self_test()
    teacher_fn = None
    if args.endpoint_model:
        pairs: list[tuple[str, str]] = []
        for item in args.endpoint_model:
            url, sep, model = item.partition("=")
            if not sep or not url.strip() or not model.strip():
                ap.error(f"--endpoint-model must be 'URL=MODEL', got: {item!r}")
            pairs.append((url, model))
        _meta = _load("cereworld_layer3_metacognition", "cereworld_layer3_metacognition.py")
        teacher_fn = _meta.make_dual_gpu_model_fn(pairs, api_key_env=args.api_key_env)
    else:
        if not args.endpoint or not args.model: ap.error("--endpoint and --model are required unless --self-test")
        teacher_fn = make_openai_teacher(args.endpoint, args.model, args.api_key_env)
    manifests = sorted(Path(args.primary_dir).rglob("*_manifest.json")) if args.primary_dir else []
    summary = run_framework_factory(limit=args.limit, out_dir=Path(args.out_dir), teacher_fn=teacher_fn, primary_manifests=manifests, compact_dbs=[Path(p) for p in args.compact_db], device=args.device, workers=args.workers)
    print(json.dumps(summary, indent=2, default=str)); return 0

if __name__ == "__main__": raise SystemExit(main())
