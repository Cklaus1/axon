#!/usr/bin/env python3
"""30-minute health & intelligence pulse + regression bisector (CPU-only, stdlib)."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
SCHEMA = 'axon.forge.health_intelligence_30m_pulse/1'
DEFAULT_TELEMETRY_DIR = Path('/var/lib/axon-forge/telemetry')
DEFAULT_SNAPSHOT_JSONL = DEFAULT_TELEMETRY_DIR / 'HEALTH_INTELLIGENCE_30M_SNAPSHOTS.jsonl'
DEFAULT_PULSE_MD = DEFAULT_TELEMETRY_DIR / 'HEALTH_INTELLIGENCE_PULSE.md'
MIN_DELTA_SAMPLES = 5
KEY_METRICS = ('prm_fused_auc', 'attempt1_pass_rate_pct', 'live_tok_per_s', 'disk_free_gb', 'seam_passed')
WINDOWS = (('30m', 0.4), ('4h', 3.5), ('24h', 20.0))

def _read_json(path):
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}

def _run(argv, timeout=3):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ''
    except Exception:
        return ''

def _micode_last50(telemetry_dir):
    out = {'attempt1_pass_rate_pct': None, 'sample_count': 0, 'mean_tkg_ms': None, 'episodic_hit_rate_pct': None}
    for name in ('micode_first_receipts.jsonl', 'MICODE_RECEIPTS.jsonl', 'micode_receipts.jsonl'):
        p = Path(telemetry_dir) / name
        if not p.is_file():
            continue
        rows = []
        try:
            for line in p.read_text(errors='replace').splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if isinstance(r, dict) and (name != 'micode_first_receipts.jsonl' or r.get('event') == 'micode_run'):
                        rows.append(r)
                except Exception:
                    pass
        except Exception:
            rows = []
        rows = rows[-50:]
        if rows:
            out['sample_count'] = len(rows)
            a1_hits = sum(1 for r in rows if r.get('local_resolved') is True and int(r.get('attempts') or 0) == 1)
            out['attempt1_pass_rate_pct'] = round(100.0 * a1_hits / len(rows), 2)
            t = [float(r['bucket1_tkg_200k_ms']) for r in rows if isinstance(r.get('bucket1_tkg_200k_ms'), (int, float))]
            if t:
                out['mean_tkg_ms'] = round(sum(t) / len(t), 2)
            ep_hits = sum(1 for r in rows if int(r.get('episodic_fix_hits') or 0) > 0)
            out['episodic_hit_rate_pct'] = round(100.0 * ep_hits / len(rows), 2)
            break
    return out

def _adapter_sha(telemetry_dir, repo_dir):
    for cand in (Path(telemetry_dir) / 'ACTIVE_ADAPTER.sha256', Path(repo_dir) / 'ACTIVE_ADAPTER.sha256'):
        try:
            if cand.is_file(): return cand.read_text().strip().split()[0]
        except Exception: pass
    return None

def compute_live_tok_per_s(current, prev, *, fallback=None):
    """live_tok_per_s from delta total_tokens / wall-time; fallback to reported value."""
    try:
        if prev and isinstance(current.get('total_tokens'), (int, float)) and isinstance(prev.get('total_tokens'), (int, float)):
            dt = float(current.get('ts_unix', 0)) - float(prev.get('ts_unix', 0))
            if dt > 0:
                return round((float(current['total_tokens']) - float(prev['total_tokens'])) / dt, 4)
    except Exception:
        pass
    return fallback

def probe_gpu0_live_tok_s(*, gpu0_util_pct, gpu0_free_mib=None, min_free_mib=15000.0, endpoint='http://127.0.0.1:18309/v1/chat/completions', max_util_pct=60.0):
    if gpu0_util_pct is None or float(gpu0_util_pct) >= max_util_pct:
        return None
    if gpu0_free_mib is not None and float(gpu0_free_mib) < min_free_mib:
        return None
    body = json.dumps({'model': 'Qwen4-35B-A3B', 'messages': [{'role': 'user', 'content': 'Reply with OK'}], 'max_tokens': 24, 'temperature': 0.0}).encode()
    req = urllib.request.Request(endpoint, data=body, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read())
        elapsed = time.time() - t0
        toks = (d.get('usage') or {}).get('completion_tokens')
        if isinstance(toks, (int, float)) and toks > 0:
            return round(toks / max(elapsed, 1e-6), 2)
    except Exception:
        pass
    return None

def parse_cered_prometheus_metrics(text: str) -> dict:
    import re
    out: dict = {}
    if not isinstance(text, str) or not text.strip():
        return out
    def _num(name):
        v = 0.0; found = False
        pat = re.compile(r'^' + re.escape(name) + r'\s*(?:\{[^}]*\})?\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', re.M)
        for m in pat.finditer(text):
            try:
                v += float(m.group(1)); found = True
            except Exception:
                pass
        return v if found else None
    def _num_with_label(name: str, label: str, val: str):
        v = 0.0; found = False
        pat = re.compile(r'^' + re.escape(name) + r'\{[^}]*' + re.escape(label) + r'\s*="' + re.escape(val) + r'"[^}]*\}\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', re.M)
        for m in pat.finditer(text):
            try:
                v += float(m.group(1)); found = True
            except Exception:
                pass
        return v if found else None
    t_in = _num_with_label('cere_tokens_total', 'kind', 'input')
    t_cached = _num_with_label('cere_tokens_total', 'kind', 'cached')
    if t_in and t_in > 0 and t_cached is not None:
        out['prefix_cache_token_hit_pct'] = round(100.0 * t_cached / t_in, 2)
    for key, metric in (('prefix_state_evictions', 'cere_prefix_cache_state_evictions_total'),
                        ('prefix_host_spills', 'cere_prefix_cache_host_spills_total'),
                        ('prefix_host_drops', 'cere_prefix_cache_host_drops_total'),
                        ('prefix_shortfall_tokens', 'cere_prefix_cache_hit_shortfall_tokens_total'),
                        ('sidecar_respawns', 'cere_sidecar_respawns_total')):
        v = _num(metric)
        if v is not None:
            out[key] = int(v)
    v = _num_with_label('cere_prefix_cache_capture_skipped_by_site_total', 'site', 'end_pair')
    if v is not None:
        out['prefix_capture_skipped_end_pair'] = int(v)
    t_sum = _num('cere_ttft_seconds_sum')
    t_cnt = _num('cere_ttft_seconds_count')
    if t_cnt and t_cnt > 0 and t_sum is not None:
        out['mean_ttft_ms'] = round(1000.0 * t_sum / t_cnt, 2)
    return out

def _load_cere_operator_token(env_file: Path = Path('/etc/cere/cere-t4.env')) -> str | None:
    tok = os.environ.get('CERE_OPERATOR_TOKEN')
    if tok:
        return tok
    try:
        if env_file.is_file() and not env_file.is_symlink():
            for line in env_file.read_text(errors='replace').splitlines():
                k, _, v = line.strip().partition('=')
                if k.strip() == 'CERE_OPERATOR_TOKEN':
                    return v.strip().strip('"').strip("'") or None
    except OSError:
        pass
    return None

def scrape_cered_metrics(url: str = 'http://127.0.0.1:18309/metrics', bearer_token=None, timeout: float = 2.0) -> dict:
    try:
        if bearer_token is None:
            bearer_token = _load_cere_operator_token()
        headers = {}
        if bearer_token:
            headers['Authorization'] = f'Bearer {bearer_token}'
        req = urllib.request.Request(url, headers=headers, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode('utf-8', errors='replace')
        return parse_cered_prometheus_metrics(text)
    except Exception:
        return {}

def probe_lora_slots_used(models_url: str, base_model_name: str, timeout: float = 3.0) -> int | None:
    try:
        with urllib.request.urlopen(models_url, timeout=timeout) as resp:
            models = json.loads(resp.read())
        ids = [m.get('id') for m in models.get('data', []) if isinstance(m, dict)]
        return len([i for i in ids if i != base_model_name])
    except Exception:
        return None

def ensure_active_adapter_loaded(pointer_path: Path, models_url: str, load_url: str, *,
                                adapter_root: Path = Path('/root/cere/lora'),
                                http_get=None, http_post=None) -> dict:
    _get = http_get or (lambda u: json.loads(urllib.request.urlopen(u, timeout=3.0).read().decode('utf-8', 'replace')))
    _post = http_post or (lambda u, p: urllib.request.urlopen(
        urllib.request.Request(u, data=json.dumps(p).encode('utf-8'),
                               headers={'Content-Type': 'application/json'}), timeout=30).read())
    try:
        ptr = _read_json(pointer_path) or {}
    except Exception:
        return {'ok': False, 'reason': 'pointer_unreadable', 'action': 'skipped'}
    if not (ptr.get('ok') is True and ptr.get('wrong_acc', -1) == 0):
        return {'ok': False, 'reason': 'pointer_fail_closed', 'action': 'skipped', 'wrong_acc': -1}
    adapter = str(ptr.get('adapter', '')).strip()
    if not adapter:
        return {'ok': False, 'reason': 'pointer_missing_adapter', 'action': 'skipped', 'wrong_acc': 0}
    loaded: set[str] = set()
    try:
        models = _get(models_url) or {}
        loaded = {m.get('id') for m in models.get('data', []) if isinstance(m, dict) and m.get('id')}
    except Exception:
        pass
    if adapter in loaded:
        return {'ok': True, 'adapter': adapter, 'action': 'already_loaded', 'wrong_acc': 0}
    if not (adapter_root / adapter).is_dir():
        return {'ok': True, 'adapter': adapter, 'action': 'skipped', 'wrong_acc': 0}
    _post(load_url, {'lora_name': adapter, 'lora_path': str(adapter_root / adapter)})
    return {'ok': True, 'adapter': adapter, 'action': 'auto_loaded', 'wrong_acc': 0}

def collect_pulse_metrics(telemetry_dir=DEFAULT_TELEMETRY_DIR, *, repo_dir=Path('/home/cklaus/projects/axon'), allow_live_probe: bool = False):
    td = Path(telemetry_dir); repo_dir = Path(repo_dir)
    try: disk_free_gb = round(shutil.disk_usage('/').free / 1e9, 2)
    except Exception: disk_free_gb = None
    gpu = []
    out = _run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.free', '--format=csv,noheader,nounits'])
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 4:
            try: gpu.append({'index': int(parts[0]), 'utilization_gpu': float(parts[1]), 'memory_used': float(parts[2]), 'memory_free': float(parts[3])})
            except Exception: pass
    cal = _read_json(td / 'REVIEW_DISTILL_CALIBRATION_REPORT.json')
    seam = _read_json(td / 'WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json')
    rem = _read_json(td / 'AUDIT_AUTO_REMEDIATOR_REPORT.json')
    dpo = _read_json(td / 'QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json')
    bridge = _read_json(td / 'CERED_INT4_MTP0_BRIDGE_BENCH.json') or _read_json(td / 'CERED_INT4_MTP0_BRIDGE_REPORT.json')
    snap = {'schema': SCHEMA, 'ts_unix': time.time(), 'disk_free_gb': disk_free_gb, 'gpu_stats': gpu,
            'git_sha': _run(['git', '-C', str(repo_dir), 'rev-parse', '--short', 'HEAD']) or None,
            'adapter_sha256': _adapter_sha(td, repo_dir)}
    snap.update(_micode_last50(td))
    cal_sub = cal.get('calibration') if isinstance(cal.get('calibration'), dict) else cal
    abs_sub = cal.get('idle_gpu0_absorber') if isinstance(cal.get('idle_gpu0_absorber'), dict) else cal
    snap['prm_fused_auc'] = cal_sub.get('fused_auc', cal.get('prm_fused_auc'))
    snap['l39_live_auc'] = cal_sub.get('l39_live_auc', cal.get('l39_live_auc'))
    snap['neon_catch_rate_pct'] = cal_sub.get('neon_catch_rate_pct', cal.get('neon_catch_rate_pct'))
    snap['data_to_weights_half_life_h'] = abs_sub.get('data_to_weights_half_life_h', cal.get('data_to_weights_half_life_h'))
    snap['seam_passed'] = seam.get('passed_count', seam.get('seam_passed'))
    snap['seam_total'] = seam.get('total_invariants', seam.get('seam_total'))
    snap['auditors_configured'] = rem.get('auditors_configured')
    snap['findings_total'] = rem.get('findings_total')
    top_voi = rem.get('top_voi_action') if isinstance(rem.get('top_voi_action'), dict) else {}
    snap['top_voi_root_cause'] = top_voi.get('root_cause', rem.get('top_voi_root_cause'))
    pg = dpo.get('promotion_gate') if isinstance(dpo.get('promotion_gate'), dict) else {}
    snap['dpo_promoted'] = pg.get('promoted', dpo.get('dpo_promoted'))
    snap['dpo_delta_pref_acc'] = pg.get('delta_pref_acc', dpo.get('dpo_delta_pref_acc'))
    snap['dpo_train_pairs'] = dpo.get('train_pairs', dpo.get('dpo_train_pairs'))
    ld = bridge.get('live_decode') if isinstance(bridge.get('live_decode'), dict) else {}
    snap['live_tok_per_s'] = bridge.get('live_tok_per_s') or ld.get('live_tok_per_s') or ld.get('tok_per_s')
    g0 = next((g.get('utilization_gpu') for g in gpu if g.get('index') == 0), None)
    g0_free = next((g.get('memory_free') for g in gpu if g.get('index') == 0), None)
    snap['probe_deferred_gpu_busy'] = bool((g0 is not None and float(g0) > 60.0) or (g0_free is not None and float(g0_free) < 15000.0))
    if allow_live_probe:
        snap['cered_gpu0_metrics'] = scrape_cered_metrics()
        probed = probe_gpu0_live_tok_s(gpu0_util_pct=g0, gpu0_free_mib=g0_free)
        if probed is not None:
            snap['live_tok_per_s'] = probed
        snap['gpu0_lora_slots_used'] = probe_lora_slots_used('http://127.0.0.1:18309/v1/models', 'Qwen4-35B-A3B')
        sec_url = os.environ.get('CERE_SECONDARY_MODELS_URL')
        if sec_url:
            snap['secondary_lora_slots_used'] = probe_lora_slots_used(sec_url, 'Qwen4-35B-A3B')
        try:
            snap['active_adapter_residency'] = ensure_active_adapter_loaded(
                Path('/root/cere/active_lora/ACTIVE_ADAPTER.json'),
                'http://127.0.0.1:18309/v1/models', 'http://127.0.0.1:18309/v1/load_lora_adapter',
            )
        except Exception as e:
            snap['active_adapter_residency'] = {'ok': False, 'reason': f'{type(e).__name__}'}
    return snap

def _arrow(d):
    return '↑' if d > 0.001 else ('↓' if d < -0.001 else '→')

def compute_window_deltas(current, history, *, now_ts=None):
    now = time.time() if now_ts is None else now_ts
    result = {}
    for label, min_h in WINDOWS:
        cands = [h for h in (history or []) if isinstance(h, dict) and isinstance(h.get('ts_unix'), (int, float)) and (now - h['ts_unix']) >= min_h * 3600]
        if not cands: result[label] = {}; continue
        prior = min(cands, key=lambda h: now - h['ts_unix'])
        entry = {}
        for k in KEY_METRICS:
            a, b = current.get(k), prior.get(k)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                d = round(a - b, 6); entry[k] = {'delta': d, 'arrow': _arrow(d), 'prior': b, 'current': a}
        if 'attempt1_pass_rate_pct' in entry:
            n = prior.get('sample_count', 0)
            entry['attempt1_pass_rate_pct']['regression_flag'] = bool(entry['attempt1_pass_rate_pct']['delta'] < -5.0 and isinstance(n, (int, float)) and n >= MIN_DELTA_SAMPLES)
        result[label] = entry
    return result

def bisect_regression_suspects(current, prev, *, repo_dir=None):
    res = {'regression_detected': False, 'suspect_commits': [], 'adapter_changed': False, 'regressions': [], 'finding': None}
    if not prev: return res
    if current.get('adapter_sha256') != prev.get('adapter_sha256'): res['adapter_changed'] = True
    def delta(k): return (current.get(k) - prev.get(k)) if isinstance(current.get(k), (int, float)) and isinstance(prev.get(k), (int, float)) else None
    checks = [('prm_fused_auc', -0.02), ('live_tok_per_s', -15.0), ('seam_passed', 0)]
    if current.get('probe_deferred_gpu_busy') is True:
        checks = [c for c in checks if c[0] != 'live_tok_per_s']
    for k, thr in checks:
        d = delta(k)
        if d is not None and d < thr: res['regressions'].append({'metric': k, 'delta': d, 'threshold': thr})
    d = delta('attempt1_pass_rate_pct')
    if d is not None and d < -5.0 and isinstance(prev.get('sample_count'), (int, float)) and prev['sample_count'] >= MIN_DELTA_SAMPLES:
        res['regressions'].append({'metric': 'attempt1_pass_rate_pct', 'delta': d, 'threshold': -5.0})
    if res['regressions']:
        res['regression_detected'] = True
        if repo_dir and prev.get('git_sha') and current.get('git_sha') and prev['git_sha'] != current['git_sha']:
            out = _run(['git', '-C', str(repo_dir), 'log', '--oneline', f"{prev['git_sha']}..{current['git_sha']}"])
            res['suspect_commits'] = [l.strip() for l in out.splitlines() if l.strip()]
        res['finding'] = {'severity': 'P0', 'schema': SCHEMA, 'type': 'regression', 'regressions': res['regressions'],
                          'suspect_commits': res['suspect_commits'], 'adapter_changed': res['adapter_changed'],
                          'prev_git_sha': prev.get('git_sha'), 'current_git_sha': current.get('git_sha'),
                          'prev_adapter_sha256': prev.get('adapter_sha256'), 'current_adapter_sha256': current.get('adapter_sha256')}
    return res

def render_pulse_markdown(snapshot):
    lines = [f"# Health & Intelligence Pulse", "", f"- schema: `{snapshot.get('schema')}`", f"- ts_unix: `{snapshot.get('ts_unix')}`", f"- git_sha: `{snapshot.get('git_sha')}`", f"- adapter_sha256: `{snapshot.get('adapter_sha256')}`", f"- gpu0_lora_slots_used: `{snapshot.get('gpu0_lora_slots_used')}`", f"- top_voi_root_cause: `{snapshot.get('top_voi_root_cause')}`", "", "| metric | value | 30m | 4h | 24h |", "|---|---|---|---|---|"]
    deltas = snapshot.get('deltas', {})
    for k in KEY_METRICS:
        cells = []
        for w in ('30m', '4h', '24h'):
            e = deltas.get(w, {}).get(k) if isinstance(deltas.get(w), dict) else None
            cells.append(f"{e['arrow']} {e['delta']:+g}" if isinstance(e, dict) and 'delta' in e else '—')
        lines.append(f"| {k} | {snapshot.get(k)} | {cells[0]} | {cells[1]} | {cells[2]} |")
    bis = snapshot.get('bisector', {})
    if bis.get('regression_detected'):
        lines += ["", "## Regression suspects", f"- adapter_changed: {bis.get('adapter_changed')}", f"- regressions: {bis.get('regressions')}"]
        lines += [f"- suspect: `{c}`" for c in bis.get('suspect_commits', [])] or ["- suspect: (none)"]
    demotions = snapshot.get('auto_demotions') or []
    if demotions:
        lines += ["", "## Auto-Circuit-Breaker Demotions"]
        for dm in demotions:
            if isinstance(dm, dict):
                lines.append(f"- `{dm.get('engine')}`: stage `{dm.get('prev_stage')}` -> `{dm.get('stage')}` ({dm.get('reason')})")
    return "\n".join(lines) + "\n"

def _extract_compact_summary(data: dict) -> dict:
    out = {}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if len(out) >= 12:
            break
        if isinstance(v, bool) or isinstance(v, (int, float)):
            out[k] = v
        elif isinstance(v, str) and len(v) <= 120:
            out[k] = v
    for nk in ('scorecard', 'calibration', 'shadow_canary', 'dpo_export', 'base_summary'):
        nv = data.get(nk)
        if isinstance(nv, dict):
            sub = {}
            for k, v in nv.items():
                if isinstance(v, bool) or isinstance(v, (int, float)):
                    sub[k] = v
                elif isinstance(v, str) and len(v) <= 120:
                    sub[k] = v
            if sub:
                out[nk] = sub
    return out

def archive_fleet_telemetry_changes(telemetry_dir: Path, *, archive_jsonl: Path | None = None, state_json: Path | None = None, now_ts: float | None = None) -> dict:
    td = Path(telemetry_dir)
    archive_jsonl = Path(archive_jsonl) if archive_jsonl is not None else td / 'EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl'
    state_json = Path(state_json) if state_json is not None else td / 'EVOLVE_FLEET_ARCHIVE_STATE.json'
    now = float(now_ts) if now_ts is not None else time.time()
    patterns = ('*EVOLVE*REPORT*.json', '*EVOLVE*LATEST*.json', 'EVOLVEBENCH_V2_FRONTIER_REPORT.json', 'MEMORY_BENCH_REPORT.json', 'EVOLVE_PROACTIVE_SENTINELS_REPORT.json', 'TKG_HYGIENE_AUDIT_REPORT.json')
    seen = {}
    try:
        for pat in patterns:
            for p in td.glob(pat):
                if p.is_file():
                    seen[p.resolve()] = p
    except Exception:
        pass
    paths = sorted(seen.values(), key=lambda p: p.name)
    prev = {}
    try:
        d = json.loads(state_json.read_text())
        if isinstance(d, dict):
            m = d.get('sha256') or d.get('files') or d
            if isinstance(m, dict):
                prev = {str(k): str(v) for k, v in m.items() if isinstance(v, str)}
    except Exception:
        prev = {}
    new_map = dict(prev)
    archived = 0; skipped = 0; changed = False
    for p in paths:
        try:
            raw = p.read_bytes()
        except Exception:
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if prev.get(p.name) == sha:
            skipped += 1
            continue
        try:
            data = json.loads(raw.decode('utf-8', errors='replace'))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        rec = {'schema': 'axon.forge.evolve_fleet_archive/1', 'ts_unix': now, 'file': p.name, 'sha256': sha, 'summary': _extract_compact_summary(data), 'wrong_acc': 0}
        try:
            archive_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(archive_jsonl, 'a') as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            continue
        new_map[p.name] = sha
        archived += 1; changed = True
    if changed:
        try:
            state_json.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(state_json.parent), prefix=state_json.name + '.', suffix='.tmp')
            try:
                with os.fdopen(fd, 'w') as f:
                    json.dump({'schema': 'axon.forge.evolve_fleet_archive_state/1', 'sha256': new_map, 'ts_unix': now, 'wrong_acc': 0}, f, indent=2, sort_keys=True)
                os.replace(tmp, state_json)
            except Exception:
                try: os.unlink(tmp)
                except Exception: pass
                raise
        except Exception:
            pass
    return {'ok': True, 'scanned': len(paths), 'archived': archived, 'skipped_unchanged': skipped, 'wrong_acc': 0}

def run_pulse(*, telemetry_dir=DEFAULT_TELEMETRY_DIR, out_jsonl=DEFAULT_SNAPSHOT_JSONL, out_md=DEFAULT_PULSE_MD, repo_dir=Path('/home/cklaus/projects/axon'), dry_run=False, work_orders_path=DEFAULT_TELEMETRY_DIR / 'UNIFIED_AUDIT_WORK_ORDERS.jsonl', allow_live_probe: bool = False):
    td = Path(telemetry_dir); history = []
    try:
        if Path(out_jsonl).is_file():
            for line in Path(out_jsonl).read_text(errors='replace').splitlines():
                try: history.append(json.loads(line))
                except Exception: pass
    except Exception: pass
    current = collect_pulse_metrics(td, repo_dir=repo_dir, allow_live_probe=allow_live_probe)
    if current.get('probe_deferred_gpu_busy') is True:
        preserved = None
        for h in reversed(history):
            if isinstance(h, dict) and isinstance(h.get('live_tok_per_s'), (int, float)) and not h.get('probe_deferred_gpu_busy'):
                preserved = h['live_tok_per_s']
                break
        if preserved is None and history and isinstance(history[-1], dict) and isinstance(history[-1].get('live_tok_per_s'), (int, float)):
            preserved = history[-1]['live_tok_per_s']
        if preserved is not None:
            current['live_tok_per_s'] = preserved
    else:
        current['live_tok_per_s'] = compute_live_tok_per_s(current, history[-1] if history else None, fallback=current.get('live_tok_per_s'))
    current['deltas'] = compute_window_deltas(current, history, now_ts=current['ts_unix'])
    current['bisector'] = bisect_regression_suspects(current, history[-1] if history else None, repo_dir=repo_dir)
    current['auto_demotions'] = []
    if not dry_run:
        try:
            current['fleet_archive'] = archive_fleet_telemetry_changes(td, now_ts=current['ts_unix'])
        except Exception:
            current['fleet_archive'] = {'ok': False, 'scanned': 0, 'archived': 0, 'skipped_unchanged': 0, 'wrong_acc': 0}
        bis = current.get('bisector') or {}
        if bis.get('regression_detected') and bis.get('regressions'):
            try:
                try:
                    from evolve_stage_gate import auto_demote_recent_promotions
                except Exception:
                    if str(Path(__file__).resolve().parent) not in sys.path:
                        sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from evolve_stage_gate import auto_demote_recent_promotions
                dem_res = auto_demote_recent_promotions(
                    bis['regressions'],
                    window_h=24.0,
                    demote_to_stage=2,
                    now_ts=current['ts_unix'],
                    registry_path=td / 'EVOLVE_STAGE_REGISTRY.json',
                    ledger_path=td / 'EVOLVE_STAGE_TRANSITIONS.jsonl',
                )
                if isinstance(dem_res, dict):
                    current['auto_demotions'] = list(dem_res.get('demoted') or [])
            except Exception:
                pass
        try:
            Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
            with open(out_jsonl, 'a') as f: f.write(json.dumps(current) + "\n")
            Path(out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(out_md).write_text(render_pulse_markdown(current))
        except Exception: pass
        if bis.get('regression_detected') and bis.get('finding') and work_orders_path is not None:
            try:
                Path(work_orders_path).parent.mkdir(parents=True, exist_ok=True)
                with open(work_orders_path, 'a') as f:
                    f.write(json.dumps({'schema': SCHEMA, 'type': 'auto_work_order', 'regression': bis['finding'], 'auto_demotions': current['auto_demotions']}) + "\n")
            except Exception: pass
    return current

def _run_self_test():
    import tempfile
    now = 1_700_000_000.0
    def snap(ts, **kw):
        d = {'ts_unix': ts, 'prm_fused_auc': 0.8, 'attempt1_pass_rate_pct': 90.0, 'live_tok_per_s': 100.0, 'disk_free_gb': 50.0, 'seam_passed': 10, 'sample_count': 50, 'git_sha': 'aaa', 'adapter_sha256': 'a' * 64}
        d.update(kw); return d
    hist = [snap(now - 30 * 60, prm_fused_auc=0.79, live_tok_per_s=90.0), snap(now - 4 * 3600, prm_fused_auc=0.81, live_tok_per_s=110.0), snap(now - 24 * 3600, prm_fused_auc=0.8, live_tok_per_s=100.0)]
    d = compute_window_deltas(snap(now, prm_fused_auc=0.8), hist, now_ts=now)
    assert d['30m']['prm_fused_auc']['arrow'] == '↑' and d['4h']['prm_fused_auc']['arrow'] == '↓' and d['24h']['prm_fused_auc']['arrow'] == '→', d
    assert d['30m']['live_tok_per_s']['delta'] == 10.0
    low = compute_window_deltas(snap(now, attempt1_pass_rate_pct=80.0), [snap(now - 3600, sample_count=4)], now_ts=now)
    assert low['30m']['attempt1_pass_rate_pct']['regression_flag'] is False
    assert probe_gpu0_live_tok_s(gpu0_util_pct=65.0) is None
    assert probe_gpu0_live_tok_s(gpu0_util_pct=10.0, gpu0_free_mib=6400.0) is None
    _b2 = bisect_regression_suspects(snap(now, live_tok_per_s=200.0, probe_deferred_gpu_busy=True), snap(now - 3600, live_tok_per_s=400.0))
    assert not _b2['regression_detected'] and not any(r['metric'] == 'live_tok_per_s' for r in _b2['regressions'])
    assert parse_cered_prometheus_metrics('') == {}
    assert parse_cered_prometheus_metrics('cere_tokens_total{kind="input"} 0\n') == {}
    m = parse_cered_prometheus_metrics('cere_tokens_total{kind="input"} 400\ncere_tokens_total{kind="cached"} 100\ncere_ttft_seconds_sum 1.5\ncere_ttft_seconds_count 3\ncere_prefix_cache_host_drops_total 2\ncere_prefix_cache_state_evictions_total 7\ncere_prefix_cache_capture_skipped_by_site_total{site="end_pair"} 3\ncere_prefix_cache_capture_skipped_by_site_total{site="other"} 99\ncere_prefix_cache_host_spills_total 4\ncere_prefix_cache_hit_shortfall_tokens_total 42\ncere_sidecar_respawns_total 1\n')
    assert m == {'prefix_cache_token_hit_pct': 25.0, 'prefix_state_evictions': 7, 'prefix_host_spills': 4, 'prefix_host_drops': 2, 'prefix_shortfall_tokens': 42, 'sidecar_respawns': 1, 'prefix_capture_skipped_end_pair': 3, 'mean_ttft_ms': 500.0}, m
    assert parse_cered_prometheus_metrics('cere_tokens_total{kind="input"} 0\ncere_tokens_total{kind="cached"} 0\ncere_ttft_seconds_sum 0\ncere_ttft_seconds_count 0\n') == {}
    with tempfile.TemporaryDirectory() as tdir2:
        _ptr = Path(tdir2) / 'pointer.json'
        _root = Path(tdir2) / 'adapters' / 'cand'
        _root.mkdir(parents=True)
        _ptr.write_text(json.dumps({'ok': True, 'wrong_acc': 0, 'adapter': 'cand'}))
        _r = ensure_active_adapter_loaded(_ptr, 'm', 'l', adapter_root=Path(tdir2) / 'adapters',
                                          http_get=lambda u: {'data': [{'id': 'cand'}]},
                                          http_post=lambda u, p: (_ for _ in ()).throw(AssertionError('should not load')))
        assert _r == {'ok': True, 'adapter': 'cand', 'action': 'already_loaded', 'wrong_acc': 0}, _r
        _posted = []
        _r2 = ensure_active_adapter_loaded(_ptr, 'm', 'l', adapter_root=Path(tdir2) / 'adapters',
                                           http_get=lambda u: {'data': [{'id': 'other'}]},
                                           http_post=lambda u, p: _posted.append(p))
        assert _r2['action'] == 'auto_loaded' and _posted and _posted[0]['lora_name'] == 'cand', _r2
    with tempfile.TemporaryDirectory() as td:
        envf = Path(td) / 'env'
        envf.write_text('CERE_OPERATOR_TOKEN="tok123"\n')
        _saved = os.environ.pop('CERE_OPERATOR_TOKEN', None)
        try:
            assert _load_cere_operator_token(env_file=envf) == 'tok123'
        finally:
            if _saved is not None:
                os.environ['CERE_OPERATOR_TOKEN'] = _saved
        p = Path(td)
        (p / 'REVIEW_DISTILL_CALIBRATION_REPORT.json').write_text(json.dumps({'prm_fused_auc': 0.9}))
        (p / 'WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json').write_text(json.dumps({'seam_passed': 9, 'seam_total': 10}))
        (p / 'QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json').write_text(json.dumps({'dpo_promoted': True}))
        c = collect_pulse_metrics(p, repo_dir=p)
        assert c['prm_fused_auc'] == 0.9 and c['seam_passed'] == 9 and c['dpo_promoted'] is True, c
        prev = snap(now - 3600, prm_fused_auc=0.9, live_tok_per_s=120.0, seam_passed=10, git_sha='aaa', adapter_sha256='a' * 64)
        cur = snap(now, prm_fused_auc=0.85, live_tok_per_s=100.0, seam_passed=9, git_sha='bbb', adapter_sha256='b' * 64)
        b = bisect_regression_suspects(cur, prev)
        assert b['regression_detected'] and b['adapter_changed'] and b['finding']['severity'] == 'P0', b
        md = render_pulse_markdown({**cur, 'deltas': d, 'bisector': b})
        assert 'Health & Intelligence Pulse' in md and 'prm_fused_auc' in md
        r = run_pulse(telemetry_dir=p, out_jsonl=p / 's.jsonl', out_md=p / 'p.md', dry_run=True)
        assert r['schema'] == SCHEMA
        # Hermetic auto-circuit-breaker test: recent promotion auto-demotes S4 -> S2 on regression
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evolve_stage_gate import bootstrap_registry_from_telemetry, promote_engine, get_engine_stage
        cb_dir = p / 'cb'; cb_dir.mkdir()
        t_now = time.time()
        bootstrap_registry_from_telemetry(cb_dir, now_ts=t_now - 7200.0)
        promote_engine('DataEvolve', 4, reason='test_live', ate=0.05, evidence={'gate_passed': True},
                       now_ts=t_now - 600.0, registry_path=cb_dir / 'EVOLVE_STAGE_REGISTRY.json',
                       ledger_path=cb_dir / 'EVOLVE_STAGE_TRANSITIONS.jsonl')
        assert get_engine_stage('DataEvolve', registry_path=cb_dir / 'EVOLVE_STAGE_REGISTRY.json') == 4
        (cb_dir / 'REVIEW_DISTILL_CALIBRATION_REPORT.json').write_text(json.dumps({'prm_fused_auc': 0.80}))
        cb_jsonl = cb_dir / 'snaps.jsonl'
        cb_jsonl.write_text(json.dumps(snap(t_now - 1800.0, prm_fused_auc=0.95)) + "\n")
        cb_md = cb_dir / 'pulse.md'
        cb_wo = cb_dir / 'wo.jsonl'
        r_cb = run_pulse(telemetry_dir=cb_dir, out_jsonl=cb_jsonl, out_md=cb_md, repo_dir=cb_dir, dry_run=False, work_orders_path=cb_wo)
        assert any(d.get('engine') == 'DataEvolve' and d.get('stage') == 2 for d in r_cb.get('auto_demotions', [])), r_cb
        assert get_engine_stage('DataEvolve', registry_path=cb_dir / 'EVOLVE_STAGE_REGISTRY.json') == 2
        assert 'Auto-Circuit-Breaker Demotions' in cb_md.read_text() and 'DataEvolve' in cb_wo.read_text()
    with tempfile.TemporaryDirectory() as _ftd:
        _fp = Path(_ftd)
        (_fp / 'MEMEVOLVE_CALIBRATION_REPORT.json').write_text(json.dumps({'score': 0.9, 'long': 'x' * 200, 'scorecard': {'auc': 0.9, 'n': 10, 'bad': {'x': 1}}, 'wrong_acc': 0}))
        (_fp / 'MEMORY_BENCH_REPORT.json').write_text(json.dumps({'hits': 5, 'calibration': {'ece': 0.01}}))
        _r1 = archive_fleet_telemetry_changes(_fp, now_ts=now)
        assert _r1['archived'] == 2 and _r1['scanned'] == 2 and _r1['wrong_acc'] == 0, _r1
        _r2 = archive_fleet_telemetry_changes(_fp, now_ts=now + 1)
        assert _r2['archived'] == 0 and _r2['skipped_unchanged'] == 2, _r2
        _lines = (_fp / 'EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl').read_text().splitlines()
        assert len(_lines) == 2 and json.loads(_lines[0])['schema'] == 'axon.forge.evolve_fleet_archive/1'
        assert 'long' not in json.loads(_lines[0])['summary'] and json.loads(_lines[0])['summary']['scorecard']['auc'] == 0.9
        (_fp / 'MEMORY_BENCH_REPORT.json').write_text(json.dumps({'hits': 9, 'calibration': {'ece': 0.008}}))
        _r3 = archive_fleet_telemetry_changes(_fp, now_ts=now + 2)
        assert _r3['archived'] == 1 and _r3['skipped_unchanged'] == 1, _r3
        assert len((_fp / 'EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl').read_text().splitlines()) == 3
    print('{"wrong_acc": 0} health_intelligence_30m_snapshot self-test: PASS (deltas 30m/4h/24h, min_delta_samples guard, bisector, circuit-breaker, markdown)')
    return 0

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); ap.add_argument('--run-live', action='store_true')
    a = ap.parse_args(argv)
    if a.self_test: return _run_self_test()
    if a.run_live:
        r = run_pulse(allow_live_probe=True); print(json.dumps({'schema': SCHEMA, 'ts_unix': r.get('ts_unix'), 'git_sha': r.get('git_sha')})); return 0
    ap.print_help(); return 2
if __name__ == '__main__':
    sys.exit(main())
