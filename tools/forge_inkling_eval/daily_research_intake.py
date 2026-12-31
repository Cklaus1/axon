#!/usr/bin/env python3
"""Daily Research & Top-20 Industry Paper Intake Pipeline.

Polite, rate-limited, deduplicated research intake that archives papers to NAS
and emits a structured RSI Loop Intake Queue.

Python 3 stdlib only. Strictly CPU-only. Zero symlinks on NAS/CIFS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants & Taxonomies
# ---------------------------------------------------------------------------

ARCHEVOLVE_DOMAINS = (
    "llm", "world", "verifier", "surrogate", "router", "encoder", "diffusion",
    "control", "codec", "timeseries", "graph", "hypernet",
    "pde_field", "causal_uplift", "formal_prover",
    "speech_duplex", "image_2d_dit", "video_av_dit", "music_sfx",
    "geom_3d_motion", "structured_gen", "bio_materials_gen",
    "vla_action_gen", "tabular_synth_gen",
    "genomic_seq", "human_tom",
    "physio_ode", "neuro_spiking", "virtual_cell",
)

CORE_TRACKS = ("ai", "coding", "math", "science", "industry")

TOP_20_INDUSTRIES: Tuple[str, ...] = (
    "fintech_banking", "healthcare_medtech", "cybersecurity", "manufacturing_robotics",
    "logistics_supply_chain", "government_defense_policy", "energy_utilities_grid",
    "telecom_networking", "automotive_autonomous", "aerospace_satellites",
    "semiconductors_hardware", "retail_ecommerce_ads", "insurance_actuarial",
    "legal_regtech", "media_gaming_3d", "agritech_food", "real_estate_construction",
    "education_edtech", "pharma_biotech", "climate_materials_mining",
)

ARXIV_QUERY_GROUPS: List[Tuple[str, str]] = [
    ("ai_core", "cat:cs.LG OR cat:cs.AI OR cat:cs.CL OR cat:cs.CV OR cat:cs.NE"),
    ("coding_systems", "cat:cs.SE OR cat:cs.PL OR cat:cs.DC OR cat:cs.AR OR cat:cs.OS OR cat:cs.PF"),
    ("math_formal", "cat:math.OC OR cat:math.ST OR cat:math.NA OR cat:math.LO OR cat:stat.ML"),
    ("science_phys_quant", "cat:physics.comp-ph OR cat:cond-mat.mtrl-sci OR cat:quant-ph OR cat:physics.ao-ph"),
    ("fintech_econ", "cat:q-fin.CP OR cat:q-fin.RM OR cat:q-fin.TR OR cat:q-fin.PM OR cat:q-fin.ST OR cat:econ.EM"),
    ("cyber_gov_legal", "cat:cs.CR OR cat:cs.CY"),
    ("robotics_mfg_energy_aero", "cat:cs.RO OR cat:eess.SY OR cat:cs.SY OR cat:cs.GT OR cat:astro-ph.IM"),
    ("telecom_media_retail_ed", "cat:cs.NI OR cat:eess.SP OR cat:cs.GR OR cat:cs.SD OR cat:cs.MM OR cat:cs.IR OR cat:cs.HC"),
    ("bio_pharma_health", "cat:q-bio.BM OR cat:q-bio.GN OR cat:q-bio.QM OR cat:q-bio.NC OR cat:stat.AP"),
]

# ---------------------------------------------------------------------------
# Parsers & Fetchers
# ---------------------------------------------------------------------------

def _extract_code_urls(text: str) -> List[str]:
    """Extract code repository URLs from text using regex."""
    urls = set()
    patterns = [
        r'https?://github\.com/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)?',
        r'https?://gitlab\.com/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)?',
        r'https?://huggingface\.co/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)?',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            urls.add(match.group(0))
    return sorted(list(urls))


def parse_arxiv_atom(xml_text: str) -> List[Dict[str, Any]]:
    """Parse Atom XML from arXiv API into normalized paper dicts."""
    papers = []
    try:
        root = ET.fromstring(xml_text)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        for entry in root.findall('atom:entry', ns):
            # Extract fields
            paper_id_elem = entry.find('atom:id', ns)
            title_elem = entry.find('atom:title', ns)
            summary_elem = entry.find('atom:summary', ns)
            published_elem = entry.find('atom:published', ns)
            updated_elem = entry.find('atom:updated', ns)
            
            if paper_id_elem is None or title_elem is None:
                continue
            
            paper_id = paper_id_elem.text or ""
            # Extract arxiv base_id from URL like http://arxiv.org/abs/2301.12345v1
            arxiv_id_match = re.search(r'arxiv\.org/abs/([0-9.]+(?:v[0-9]+)?)', paper_id)
            arxiv_id = arxiv_id_match.group(1) if arxiv_id_match else paper_id
            
            # Build URLs
            base_id = re.sub(r'v[0-9]+$', '', arxiv_id)
            abs_url = f"https://arxiv.org/abs/{arxiv_id}"
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            
            # Extract authors
            authors = []
            for author in entry.findall('atom:author', ns):
                name_elem = author.find('atom:name', ns)
                if name_elem is not None and name_elem.text:
                    authors.append(name_elem.text.strip())
            
            # Extract categories
            categories = []
            for category in entry.findall('atom:category', ns):
                term = category.get('term')
                if term:
                    categories.append(term)
            
            title = (title_elem.text or "").strip().replace('\n', ' ').replace('\r', '')
            summary = (summary_elem.text or "").strip().replace('\n', ' ').replace('\r', '')
            
            # Extract code URLs from summary
            code_urls = _extract_code_urls(summary)
            
            paper = {
                "paper_id": f"arxiv:{base_id}",
                "arxiv_id": base_id,
                "title": title,
                "authors": authors,
                "published": published_elem.text if published_elem is not None else "",
                "updated": updated_elem.text if updated_elem is not None else "",
                "summary": summary,
                "categories": categories,
                "pdf_url": pdf_url,
                "abs_url": abs_url,
                "source": "arxiv",
                "hf_upvotes": 0,
                "code_urls": code_urls,
            }
            papers.append(paper)
    except Exception as e:
        print(f"Warning: Failed to parse arXiv Atom XML: {e}", file=sys.stderr)
    
    return papers


def parse_hf_daily_papers(json_text: str) -> List[Dict[str, Any]]:
    """Parse HF Daily Papers JSON into normalized paper dicts."""
    papers = []
    try:
        data = json.loads(json_text)
        if not isinstance(data, list):
            return papers
        
        for item in data:
            if not isinstance(item, dict):
                continue
            
            paper_obj = item.get('paper', {})
            if not isinstance(paper_obj, dict):
                continue
            
            # Extract fields
            paper_id = paper_obj.get('id', '')
            title = paper_obj.get('title', '')
            summary = paper_obj.get('summary', '')
            upvotes = paper_obj.get('upvotes', 0)
            
            # Extract code URLs
            code_urls = []
            if 'githubRepo' in paper_obj and paper_obj['githubRepo']:
                gh = paper_obj['githubRepo']
                if not gh.startswith(('http://', 'https://')):
                    code_urls.append(f"https://github.com/{gh}")
                else:
                    code_urls.append(gh)
            if 'projectPage' in paper_obj and paper_obj['projectPage']:
                code_urls.append(paper_obj['projectPage'])
            
            # Extract categories if available
            categories = paper_obj.get('categories', [])
            if not isinstance(categories, list):
                categories = []
            
            # Extract authors
            authors = paper_obj.get('authors', [])
            if not isinstance(authors, list):
                authors = []
            
            paper = {
                "paper_id": f"arxiv:{paper_id}" if paper_id else f"hf:{title[:50]}",
                "arxiv_id": paper_id,
                "title": title,
                "authors": authors,
                "published": paper_obj.get('publishedAt', ''),
                "updated": paper_obj.get('updatedAt', ''),
                "summary": summary,
                "categories": categories,
                "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf" if paper_id else "",
                "abs_url": f"https://arxiv.org/abs/{paper_id}" if paper_id else "",
                "source": "hf_daily",
                "hf_upvotes": int(upvotes) if isinstance(upvotes, (int, float)) else 0,
                "code_urls": code_urls,
            }
            papers.append(paper)
    except Exception as e:
        print(f"Warning: Failed to parse HF Daily Papers JSON: {e}", file=sys.stderr)
    
    return papers


def fetch_arxiv_group(query: str, max_results: int = 25, timeout_s: int = 20) -> List[Dict[str, Any]]:
    """Fetch papers from arXiv API with polite rate limiting."""
    base_url = "http://export.arxiv.org/api/query?"
    params = {
        'search_query': query,
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    }
    
    query_string = '&'.join(f"{k}={urllib.parse.quote(str(v))}" for k, v in params.items())
    url = base_url + query_string
    
    headers = {
        'User-Agent': 'AxonResearchIntake/1.0 (https://github.com/axon-research)',
    }
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            xml_text = response.read().decode('utf-8', errors='replace')
            return parse_arxiv_atom(xml_text)
    except Exception as e:
        print(f"Warning: Failed to fetch arXiv group '{query}': {e}", file=sys.stderr)
        return []


def fetch_hf_daily_papers(timeout_s: int = 20) -> List[Dict[str, Any]]:
    """Fetch HF Daily Papers JSON."""
    url = "https://huggingface.co/api/daily_papers"
    headers = {
        'User-Agent': 'AxonResearchIntake/1.0 (https://github.com/axon-research)',
    }
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            json_text = response.read().decode('utf-8', errors='replace')
            return parse_hf_daily_papers(json_text)
    except Exception as e:
        print(f"Warning: Failed to fetch HF Daily Papers: {e}", file=sys.stderr)
        return []


def fetch_hf_daily_papers_backfill(
    backfill_days: int,
    *,
    step_days: Optional[int] = None,
    sleep_s: float = 0.15,
) -> List[Dict[str, Any]]:
    """Fetch HF Daily Papers for each backfill date, deduplicating by paper_id."""
    dates = generate_backfill_dates(backfill_days, step_days=step_days)
    seen_ids: set = set()
    all_papers: List[Dict[str, Any]] = []
    for date_str in dates:
        url = f"https://huggingface.co/api/daily_papers?date={date_str}"
        headers = {
            'User-Agent': 'AxonResearchIntake/1.0 (https://github.com/axon-research)',
        }
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as response:
                json_text = response.read().decode('utf-8', errors='replace')
                papers = parse_hf_daily_papers(json_text)
                for paper in papers:
                    pid = paper.get('paper_id', '')
                    if pid and pid not in seen_ids:
                        seen_ids.add(pid)
                        all_papers.append(paper)
        except Exception as e:
            print(f"Warning: Skipping HF backfill {date_str}: {e}", file=sys.stderr)
        if sleep_s > 0:
            time.sleep(sleep_s)
    return all_papers

# ---------------------------------------------------------------------------
# Backfill Date Generation
# ---------------------------------------------------------------------------

def generate_backfill_dates(
    backfill_days: int,
    *,
    end_date: Optional[datetime] = None,
    step_days: Optional[int] = None,
) -> List[str]:
    """Return YYYY-MM-DD date strings walking back *backfill_days* calendar days.

    Skips Saturday/Sunday (HF Daily Papers publishes weekdays only).
    Default *step_days* is 2 when *backfill_days* > 90, else 1.
    """
    if step_days is None:
        step_days = 2 if backfill_days > 90 else 1
    if end_date is None:
        end_date = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    dates: List[str] = []
    current = end_date
    remaining = backfill_days
    while remaining > 0:
        if current.weekday() < 5:  # Mon(0)..Fri(4)
            dates.append(current.strftime('%Y-%m-%d'))
            remaining -= 1
        current -= timedelta(days=step_days)
    return dates


# ---------------------------------------------------------------------------
# Multi-Tagging Classifier & Priority Scorer
# ---------------------------------------------------------------------------

_CYBER_STRICT_RX = re.compile(
    r"\b(vulnerabilit\w*|cve-\d{4}-\d+|cwe-\d+|(?:software|browser|kernel|memory|zero[ -]day|0[ -]day|binary|web|heap|buffer|security|cyber|remote|code|vulnerability)[ -]+exploit(?:ation|s)?|exploit[ -]+(?:generation|synthesis|mitigation|detection|chain)|fuzz(?:ing|er|ers)|"
    r"addresssanitizer|memorysanitizer|undefinedbehaviorsanitizer|libfuzzer|afl\+\+|"
    r"prompt injection|indirect prompt|jailbreak\w*|red[- ]?team\w*|cybersecurity|cyber[- ]?security|"
    r"malware|ransomware|backdoor attack|trojan\w*|webshell|rootkit|"
    r"taint analysis|static security|codeql|semgrep|sast\b|dast\b|"
    r"symbolic execution|concolic|binary analysis|reverse engineering|decompil\w*|"
    r"buffer overflow|heap overflow|use-after-free|out-of-bounds|null pointer dereference|integer overflow|"
    r"vulnerability repair|security patch|automated program repair|sec-?bench|cyberseceval|sre-?bench|"
    r"intrusion detection|attack graph|penetration test\w*|pentest\w*|zero-?day|0-?day|"
    r"supply[- ]?chain attack|code audit|security audit|cryptanalysis|side[- ]?channel attack|"
    r"privilege escalation|remote code execution|sql injection|xss\b|ssrf\b|csrf\b)\b",
    re.I,
)

_CYBER_BUCKET_RXS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("vuln_discovery_taint_audit", re.compile(r"vulnerabilit|cve-\d|cwe-\d|taint analysis|codeql|semgrep|sast\b|code audit|security audit|buffer overflow|use-after-free|out-of-bounds|zero-?day|0-?day|sql injection|xss\b|ssrf\b", re.I)),
    ("apr_security_patching", re.compile(r"vulnerability repair|security patch|automated program repair|sec-?bench", re.I)),
    ("fuzzing_symexec_z3_verify", re.compile(r"fuzz(?:ing|er|ers)|symbolic execution|concolic|libfuzzer|afl\+\+|addresssanitizer|(?:software|browser|kernel|memory|zero[ -]day|0[ -]day|binary|web|heap|buffer|security|cyber|remote|code|vulnerability)[ -]+exploit(?:ation|s)?|exploit[ -]+(?:generation|synthesis|mitigation|detection|chain)", re.I)),
    ("ipi_jailbreak_agent_safety", re.compile(r"prompt injection|indirect prompt|jailbreak|red[- ]?team", re.I)),
    ("binary_rev_malware_backdoor", re.compile(r"malware|ransomware|backdoor attack|trojan|binary analysis|reverse engineering|decompil", re.I)),
    ("secops_attack_graph_crypto", re.compile(r"intrusion detection|attack graph|penetration test|pentest|cryptanalysis|side[- ]?channel|supply[- ]?chain attack", re.I)),
)

_NON_CYBER_DOMAIN_RX = re.compile(
    r"vision[- ]language[- ]action|embodied robot\w*|subject[- ]driven image generation|"
    r"sensor network localization|extreme multi[- ]label classification",
    re.I,
)

def _classify_cyber_paper_buckets(title: str, summary: str, categories: list[str]) -> list[str]:
    """Return matched cybersecurity research buckets for arXiv cs.CR / security papers."""
    txt = f"{title or ''} {summary or ''}"
    is_cr = any("cs.cr" in str(c).lower() for c in (categories or []))
    # Guard: non-cs.CR papers in clearly non-security domains (vision/VLA/sensor/etc.)
    # are excluded unless they explicitly match a cybersecurity term.
    if not is_cr and _NON_CYBER_DOMAIN_RX.search(txt) and not _CYBER_STRICT_RX.search(txt):
        return []
    if not is_cr and not _CYBER_STRICT_RX.search(txt):
        return []
    buckets = [name for name, rx in _CYBER_BUCKET_RXS if rx.search(txt)]
    if is_cr and not buckets:
        buckets.append("secops_attack_graph_crypto")
    return buckets


def _word_in_text(word: str, text: str) -> bool:
    """Check if word appears as a whole word in text (word-boundary match)."""
    return bool(re.search(r'\b' + re.escape(word) + r'\b', text))


def classify_paper(paper: Dict[str, Any]) -> Dict[str, Any]:
    """Classify paper with tracks, domains, industries, RSI loops, and priority score."""
    categories = [c.lower() for c in paper.get('categories', [])]
    title_lower = paper.get('title', '').lower()
    summary_lower = paper.get('summary', '').lower()
    combined = title_lower + ' ' + summary_lower
    
    # Tracks classification
    tracks = set()
    if any(cat.startswith('cs.') for cat in categories) or any(_word_in_text(word, combined) 
        for word in ['neural', 'learning', 'ai', 'deep', 'machine', 'transformer']):
        tracks.add('ai')
    if any(cat.startswith('cs.') for cat in categories) or any(_word_in_text(word, combined) 
        for word in ['code', 'compiler', 'software', 'programming', 'system']):
        tracks.add('coding')
    if any(cat.startswith('math.') for cat in categories) or any(_word_in_text(word, combined) 
        for word in ['theorem', 'optimization', 'algebra', 'geometry', 'analysis']):
        tracks.add('math')
    if any(cat.startswith('physics.') or cat.startswith('cond-mat.') or cat.startswith('quant-') 
        for cat in categories) or any(_word_in_text(word, combined) 
        for word in ['physics', 'quantum', 'particle', 'cosmology']):
        tracks.add('science')
    if any(_word_in_text(word, combined) for word in ['industry', 'application', 'deployment']):
        tracks.add('industry')
    
    # ArchEvolve domains
    archevolve_domains = set()
    if any(_word_in_text(word, combined) for word in ['language model', 'llm', 'transformer', 'gpt', 'language']):
        archevolve_domains.add('llm')
    if any(_word_in_text(word, combined) for word in ['world model', 'environment', 'simulation', 'embodied']):
        archevolve_domains.add('world')
    if any(_word_in_text(word, combined) for word in ['verification', 'reward model', 'critic', 'process reward']):
        archevolve_domains.add('verifier')
    if any(_word_in_text(word, combined) for word in ['surrogate', 'cost model', 'proxy', 'approximation']):
        archevolve_domains.add('surrogate')
    if any(_word_in_text(word, combined) for word in ['routing', 'contextual bandit', 'routing policy', 'model selection', 'mixture of experts']):
        archevolve_domains.add('router')
    if any(_word_in_text(word, combined) for word in ['encoder', 'representation', 'embedding', 'contrastive']):
        archevolve_domains.add('encoder')
    if any(_word_in_text(word, combined) for word in ['diffusion', 'generative', 'flow matching', 'denoising']):
        archevolve_domains.add('diffusion')
    if any(_word_in_text(word, combined) for word in ['reinforcement learning', 'mpc', 'policy optimization', 'actor-critic', 'trajectory control', 'optimal control']):
        archevolve_domains.add('control')
    if any(_word_in_text(word, combined) for word in ['tokenizer', 'codec', 'rvq', 'fsq', 'quantization', 'compression', 'bitrate', 'perceiver resampler']):
        archevolve_domains.add('codec')
    if any(_word_in_text(word, combined) for word in ['time series', 'forecasting', 'quantile', 'conformal', 'anomaly detection', 'volatility', 'financial time']):
        archevolve_domains.add('timeseries')
    if any(_word_in_text(word, combined) for word in ['graph neural', 'gnn', 'message passing', 'knowledge graph', 'relational', 'network topology', 'compiler ir']):
        archevolve_domains.add('graph')
    if any(_word_in_text(word, combined) for word in ['hypernetwork', 'lora', 'test-time adaptation', 'fast weight', 'meta-learning', 'adapter generation']):
        archevolve_domains.add('hypernet')
    if any(_word_in_text(word, combined) for word in ['pde', 'fourier neural operator', 'fno', 'pinn', 'navier-stokes', 'fluid', 'advection', 'neural field', 'sdf']):
        archevolve_domains.add('pde_field')
    if any(_word_in_text(word, combined) for word in ['causal inference', 'counterfactual', 'uplift', 'treatment effect', 'cate', 'propensity', 'do-calculus', 'confounding']):
        archevolve_domains.add('causal_uplift')
    if any(_word_in_text(word, combined) for word in ['theorem proving', 'lean 4', 'lean4', 'formal verification', 'smt', 'sat solver', 'proof assistant', 'program synthesis']):
        archevolve_domains.add('formal_prover')
    if any(_word_in_text(word, combined) for word in ['speech', 'voice', 'full-duplex', 'tts', 'asr', 'audio language model', 'spoken dialogue', 'prosody']):
        archevolve_domains.add('speech_duplex')
    if any(_word_in_text(word, combined) for word in ['image generation', 'text-to-image', 'dit', 'mmdit', 'layout', 'typography', 'controlnet', 'super-resolution']):
        archevolve_domains.add('image_2d_dit')
    if any(_word_in_text(word, combined) for word in ['video generation', 'video model', 'lip-sync', 'audio-video', 'spatiotemporal', 'text-to-video']):
        archevolve_domains.add('video_av_dit')
    if any(_word_in_text(word, combined) for word in ['music generation', 'audio synthesis', 'foley', 'sound effect', 'vocoder', 'stem separation', 'acoustics']):
        archevolve_domains.add('music_sfx')
    if any(_word_in_text(word, combined) for word in ['3d generation', 'gaussian splatting', '3dgs', 'mesh', 'pbr', 'skeletal motion', 'human motion', 'avatar']):
        archevolve_domains.add('geom_3d_motion')
    if any(_word_in_text(word, combined) for word in ['code generation', 'svg', 'html', 'react', 'ui generation', 'cad', 'grammar-constrained', 'structured output']):
        archevolve_domains.add('structured_gen')
    if any(_word_in_text(word, combined) for word in ['molecule', 'molecular', 'protein design', 'crystal', 'drug discovery', 'docking', 'alphafold', 'binding affinity', 'catalyst']):
        archevolve_domains.add('bio_materials_gen')
    if any(_word_in_text(word, combined) for word in ['vision-language-action', 'vla', 'robot', 'manipulation', 'locomotion', 'embodied', 'autonomous driving', 'grasping']):
        archevolve_domains.add('vla_action_gen')
    if any(_word_in_text(word, combined) for word in ['tabular', 'synthetic data', 'differential privacy', 'copula', 'structured table', 'imbalanced table']):
        archevolve_domains.add('tabular_synth_gen')
    if any(_word_in_text(word, combined) for word in ['dna', 'rna', 'genome', 'genomic', 'nucleotide', 'crispr', 'gene regulation', 'enhancer', 'sequence biology']):
        archevolve_domains.add('genomic_seq')
    if any(_word_in_text(word, combined) for word in ['theory of mind', 'social simulation', 'multi-agent', 'belief', 'negotiation', 'human behavior', 'persona', 'empathy']):
        archevolve_domains.add('human_tom')
    if any(_word_in_text(word, combined) for word in ['metabolic', 'metabolism', 'pharmacokinetics', 'pk/pd', 'physiology', 'hemodynamics', 'glucose', 'insulin', 'endocrine', 'organ', 'neural ode']):
        archevolve_domains.add('physio_ode')
    if any(_word_in_text(word, combined) for word in ['spiking neural', 'snn', 'leaky integrate', 'eeg', 'bci', 'brain-computer', 'cortex', 'connectome', 'neuroscience', 'neuron']):
        archevolve_domains.add('neuro_spiking')
    if any(_word_in_text(word, combined) for word in ['single-cell', 'scrna', 'virtual cell', 'perturbation', 'tissue', 'microbiome', 'bacteria', 'gut', 'cellular', 'omics']):
        archevolve_domains.add('virtual_cell')
    
    # Industries classification (all 20)
    industries = set()
    
    if any(_word_in_text(word, combined) for word in ['finance', 'banking', 'trading', 'fintech', 'payment']):
        industries.add('fintech_banking')
    if any(_word_in_text(word, combined) for word in ['health', 'medical', 'clinical', 'hospital', 'diagnosis']):
        industries.add('healthcare_medtech')
    if any(_word_in_text(word, combined) for word in ['security', 'cryptograph', 'cyber', 'malware', 'intrusion']):
        industries.add('cybersecurity')
    cyber_buckets = _classify_cyber_paper_buckets(title_lower, summary_lower, categories)
    if cyber_buckets:
        industries.add('cybersecurity')
    if any(_word_in_text(word, combined) for word in ['manufacturing', 'robotics', 'automation', 'industrial']):
        industries.add('manufacturing_robotics')
    if any(_word_in_text(word, combined) for word in ['logistics', 'supply chain', 'transportation', 'delivery']):
        industries.add('logistics_supply_chain')
    if any(_word_in_text(word, combined) for word in ['government', 'defense', 'public policy', 'geopolitical', 'national security', 'military', 'civic']):
        industries.add('government_defense_policy')
    if any(_word_in_text(word, combined) for word in ['energy', 'power grid', 'smart grid', 'utility', 'electricity', 'renewable energy', 'battery']):
        industries.add('energy_utilities_grid')
    if any(_word_in_text(word, combined) for word in ['telecom', 'telecommunication', '5g', '6g', 'wireless network', 'cellular network', 'packet routing']):
        industries.add('telecom_networking')
    if any(_word_in_text(word, combined) for word in ['automotive', 'autonomous', 'vehicle', 'driving']):
        industries.add('automotive_autonomous')
    if any(_word_in_text(word, combined) for word in ['aerospace', 'satellite', 'spacecraft', 'orbital', 'avionics', 'remote sensing']):
        industries.add('aerospace_satellites')
    if any(_word_in_text(word, combined) for word in ['semiconductor', 'hardware', 'chip', 'vlsi', 'processor']):
        industries.add('semiconductors_hardware')
    if any(_word_in_text(word, combined) for word in ['retail', 'ecommerce', 'e-commerce', 'advertising', 'ad-tech', 'click-through', 'product recommendation']):
        industries.add('retail_ecommerce_ads')
    if any(_word_in_text(word, combined) for word in ['insurance', 'actuarial', 'risk assessment']):
        industries.add('insurance_actuarial')
    if any(_word_in_text(word, combined) for word in ['legal', 'regtech', 'law', 'compliance']):
        industries.add('legal_regtech')
    if any(_word_in_text(word, combined) for word in ['media', 'gaming', '3d', 'graphics', 'entertainment']):
        industries.add('media_gaming_3d')
    if any(_word_in_text(word, combined) for word in ['agriculture', 'food', 'farming', 'crop']):
        industries.add('agritech_food')
    if any(_word_in_text(word, combined) for word in ['real estate', 'construction', 'urban planning', 'housing market', 'civil engineering', 'building design']):
        industries.add('real_estate_construction')
    if any(_word_in_text(word, combined) for word in ['education', 'edtech', 'classroom', 'tutoring', 'teaching', 'student', 'pedagogy']):
        industries.add('education_edtech')
    if any(_word_in_text(word, combined) for word in ['pharma', 'biotech', 'drug', 'biology', 'protein']):
        industries.add('pharma_biotech')
    if any(_word_in_text(word, combined) for word in ['climate', 'materials science', 'mining', 'sustainability', 'carbon', 'weather forecasting', 'geology']):
        industries.add('climate_materials_mining')
    
    # Training recipe tags
    recipe_tags = set()
    if any(_word_in_text(word, combined) for word in ['muon', 'soap', 'adamw', 'shampoo', 'prodigy', 'schedule-free', 'schedule free', 'optimizer']):
        recipe_tags.add('optimizer')
    if any(_word_in_text(word, combined) for word in ['grpo', 'dapo', 'ppo', 'rlvr', 'dpo', 'reinforcement learning', 'self-play', 'self play']):
        recipe_tags.add('rl_policy')
    if any(_word_in_text(word, combined) for word in ['calibration', 'ece', 'brier', 'focal', 'temperature scaling', 'label smoothing', 'isotropy', 'sigreg']):
        recipe_tags.add('loss_calibration')
    if any(_word_in_text(word, combined) for word in ['curriculum', 'data filtering', 'synthetic data', 'distillation']):
        recipe_tags.add('curriculum_data')
    if any(_word_in_text(word, combined) for word in ['process reward', 'prm', 'verifier', 'critic', 'reward model']):
        recipe_tags.add('prm_verifier')
    if any(_word_in_text(word, combined) for word in ['test-time', 'test time', 'mcts', 'beam search', 'best-of-n', 'best of n', 'parallel search']):
        recipe_tags.add('test_time_scaling')
    
    # Systems / kernel tags
    systems_tags = set()
    if any(_word_in_text(word, combined) for word in ['fp4', 'fp8', 'int4', 'quantization', 'nvfp4']):
        systems_tags.add('quantization_fp4_fp8')
    if any(_word_in_text(word, combined) for word in ['triton', 'cuda', 'kernel', 'flashattention', 'gemm', 'warp', 'blackwell', 'sm120']):
        systems_tags.add('gpu_kernel_sm120')
    if any(_word_in_text(word, combined) for word in ['kv cache', 'kv-cache', 'pagedattention', 'paged attention', 'compression']):
        systems_tags.add('kv_cache')
    if any(_word_in_text(word, combined) for word in ['speculative decoding', 'speculative', 'draft model', 'eagle', 'medusa']):
        systems_tags.add('speculative_decode')
    if any(_word_in_text(word, combined) for word in ['avx', 'simd', 'vectorization', 'cpu inference']):
        systems_tags.add('avx512_simd')
    if any(_word_in_text(word, combined) for word in ['compiler', 'superoptimization', 'mlir', 'llvm', 'codegen']):
        systems_tags.add('compiler_ir')
    
    # RSI loops
    rsi_loops = set()
    if 'llm' in archevolve_domains or 'verifier' in archevolve_domains:
        rsi_loops.add('axon_archevolve')
    if any(_word_in_text(word, combined) for word in ['small model', 'distillation', 'efficiency', 'quantization']):
        rsi_loops.add('axon_smallmodel_rsi')
    if 'world' in archevolve_domains:
        rsi_loops.add('worldmodel_arch_bench')
    if any(_word_in_text(word, combined) for word in ['theorem', 'proof', 'math', 'formal']):
        rsi_loops.add('cere_math_rsi')
    if any(_word_in_text(word, combined) for word in ['compiler', 'metal', 'gpu', 'kernel']):
        rsi_loops.add('compilebench_metalbench')
    if any(_word_in_text(word, combined) for word in ['3d', 'audio', 'multimodal', 'video']):
        rsi_loops.add('omniworld_3d_audio_taste')
    if any(_word_in_text(word, combined) for word in ['coding', 'tkg', 'knowledge graph']):
        rsi_loops.add('micode_coding_tkg')
    if industries:  # Any industry match
        rsi_loops.add('industry_vertical_tkg')
    if recipe_tags:
        rsi_loops.add('recipe_evolve')
    if cyber_buckets:
        rsi_loops.add('axon_cyber_rsi')
        rsi_loops.add('axon_cyber_discovery')
    
    # Priority score
    has_code = bool(paper.get('code_urls', []))
    priority_score = 0.0
    if has_code:
        priority_score += 3.0
    
    hf_upvotes = paper.get('hf_upvotes', 0)
    if hf_upvotes > 0:
        priority_score += min(5.0, math.log1p(hf_upvotes))
    
    priority_score += len(archevolve_domains) * 1.2
    priority_score += len(rsi_loops) * 0.6
    priority_score += len(industries) * 0.4
    priority_score += len(recipe_tags) * 0.8
    priority_score += len(systems_tags) * 0.8
    
    # Update paper dict
    paper['tracks'] = sorted(list(tracks))
    paper['archevolve_domains'] = sorted(list(archevolve_domains))
    paper['industries'] = sorted(list(industries))
    paper['rsi_loops'] = sorted(list(rsi_loops))
    paper['cyber_buckets'] = sorted(list(cyber_buckets))
    paper['recipe_tags'] = sorted(list(recipe_tags))
    paper['systems_tags'] = sorted(list(systems_tags))
    paper['has_code'] = has_code
    paper['priority_score'] = round(priority_score, 2)
    
    return paper


# ---------------------------------------------------------------------------
# SQLite FTS5 Research TKG Builder
# ---------------------------------------------------------------------------

def build_research_tkg(papers: List[Dict[str, Any]], db_path: Path) -> Dict[str, Any]:
    """Build a SQLite FTS5 research knowledge graph at *db_path*.

    Uses a local temp directory (for CIFS/NAS compatibility) + atomic replace.
    Refuses symlinks and *_baseline.json.
    """
    import sqlite3
    import shutil

    # Guard
    if db_path.name.endswith('_baseline.json'):
        raise ValueError("Refusing to write to _baseline.json files")
    if db_path.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {db_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Use a local temporary directory to build the database, avoiding CIFS/SMB flock issues.
    # Then copy and atomically replace onto the target path.
    with tempfile.TemporaryDirectory(prefix="research_tkg_build_") as local_tmpdir:
        local_db_path = Path(local_tmpdir) / "research_tkg_build.sqlite"
        conn = sqlite3.connect(str(local_db_path))
        cur = conn.cursor()

        # -- papers table --
        cur.execute('''
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                arxiv_id TEXT,
                title TEXT,
                published TEXT,
                summary TEXT,
                abs_url TEXT,
                pdf_url TEXT,
                hf_upvotes INTEGER,
                has_code INTEGER,
                priority_score REAL,
                tracks_json TEXT,
                domains_json TEXT,
                industries_json TEXT,
                rsi_loops_json TEXT,
                recipe_tags_json TEXT,
                systems_tags_json TEXT,
                code_urls_json TEXT
            )
        ''')

        # -- claims table --
        cur.execute('''
            CREATE TABLE IF NOT EXISTS claims (
                claim_id TEXT PRIMARY KEY,
                paper_id TEXT,
                predicate TEXT,
                object TEXT,
                published TEXT,
                confidence REAL
            )
        ''')

        # -- FTS5 table --
        cur.execute('''
            CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
                paper_id UNINDEXED,
                title,
                summary,
                domains,
                industries,
                recipe_tags,
                systems_tags
            )
        ''')

        for paper in papers:
            pid = paper.get('paper_id', '')
            cur.execute(
                'INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (
                    pid,
                    paper.get('arxiv_id', ''),
                    paper.get('title', ''),
                    paper.get('published', ''),
                    paper.get('summary', ''),
                    paper.get('abs_url', ''),
                    paper.get('pdf_url', ''),
                    paper.get('hf_upvotes', 0),
                    1 if paper.get('has_code') else 0,
                    paper.get('priority_score', 0.0),
                    json.dumps(paper.get('tracks', [])),
                    json.dumps(paper.get('archevolve_domains', [])),
                    json.dumps(paper.get('industries', [])),
                    json.dumps(paper.get('rsi_loops', [])),
                    json.dumps(paper.get('recipe_tags', [])),
                    json.dumps(paper.get('systems_tags', [])),
                    json.dumps(paper.get('code_urls', [])),
                ),
            )

            # Typed temporal edges (claims)
            published = paper.get('published', '')
            confidence = min(1.0, paper.get('priority_score', 0.0) / 20.0)

            for domain in paper.get('archevolve_domains', []):
                cid = f"{pid}:TARGETS_DOMAIN:{domain}"
                cur.execute(
                    'INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?)',
                    (cid, pid, 'TARGETS_DOMAIN', domain, published, confidence),
                )

            for industry in paper.get('industries', []):
                cid = f"{pid}:APPLIES_TO_INDUSTRY:{industry}"
                cur.execute(
                    'INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?)',
                    (cid, pid, 'APPLIES_TO_INDUSTRY', industry, published, confidence),
                )

            for rt in paper.get('recipe_tags', []):
                cid = f"{pid}:PROPOSES_RECIPE:{rt}"
                cur.execute(
                    'INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?)',
                    (cid, pid, 'PROPOSES_RECIPE', rt, published, confidence),
                )

            for st in paper.get('systems_tags', []):
                cid = f"{pid}:PROPOSES_SYSTEMS_TRICK:{st}"
                cur.execute(
                    'INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?)',
                    (cid, pid, 'PROPOSES_SYSTEMS_TRICK', st, published, confidence),
                )

            if paper.get('has_code') and paper.get('code_urls'):
                for url in paper['code_urls']:
                    cid = f"{pid}:HAS_CODE_REPO:{url}"
                    cur.execute(
                        'INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?)',
                        (cid, pid, 'HAS_CODE_REPO', url, published, confidence),
                    )

            # FTS5 row
            cur.execute(
                'INSERT OR REPLACE INTO papers_fts VALUES (?,?,?,?,?,?,?)',
                (
                    pid,
                    paper.get('title', ''),
                    paper.get('summary', ''),
                    ' '.join(paper.get('archevolve_domains', [])),
                    ' '.join(paper.get('industries', [])),
                    ' '.join(paper.get('recipe_tags', [])),
                    ' '.join(paper.get('systems_tags', [])),
                ),
            )

        conn.commit()
        conn.close()

        # Copy the completed database to a temporary sibling file in the target directory,
        # then atomically replace onto db_path.
        target_tmp_fd, target_tmp_path_str = tempfile.mkstemp(
            suffix='.sqlite.tmp', dir=str(db_path.parent)
        )
        os.close(target_tmp_fd)
        target_tmp_path = Path(target_tmp_path_str)
        try:
            shutil.copyfile(str(local_db_path), str(target_tmp_path))
            os.replace(str(target_tmp_path), str(db_path))
        finally:
            if target_tmp_path.exists():
                target_tmp_path.unlink()

        return {
            'status': 'success',
            'db_path': str(db_path),
            'papers': len(papers),
        }


# ---------------------------------------------------------------------------
# Deduplication, NAS Archiving & RSI Queue Emission
# ---------------------------------------------------------------------------

def run_intake(
    nas_dir: Path,
    queue_path: Path,
    papers: Optional[List[Dict[str, Any]]] = None,
    max_per_group: int = 20,
    sleep_s: float = 3.0,
    download_top_pdfs: int = 0,
    date_str: Optional[str] = None,
    backfill_days: int = 0,
    hf_step_days: Optional[int] = None,
    tkg_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the complete intake pipeline with deduplication and archiving."""
    
    # Guard against _baseline.json
    if nas_dir.name.endswith('_baseline.json') or queue_path.name.endswith('_baseline.json'):
        raise ValueError("Refusing to write to _baseline.json files")
    
    if date_str is None:
        date_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    
    # Fetch papers if not provided
    if papers is None:
        papers = []
        effective_max = max(max_per_group, 50) if backfill_days > 0 else max_per_group
        for group_name, query in ARXIV_QUERY_GROUPS:
            print(f"Fetching {group_name}...", file=sys.stderr)
            group_papers = fetch_arxiv_group(query, max_results=effective_max)
            papers.extend(group_papers)
            if sleep_s > 0:
                time.sleep(sleep_s)
        
        # Fetch HF Daily Papers
        print("Fetching HF Daily Papers...", file=sys.stderr)
        hf_papers = fetch_hf_daily_papers()
        papers.extend(hf_papers)
        
        # Backfill HF Daily Papers if requested
        if backfill_days > 0:
            print(f"Backfilling {backfill_days} days of HF Daily Papers...", file=sys.stderr)
            backfill_papers = fetch_hf_daily_papers_backfill(
                backfill_days, step_days=hf_step_days, sleep_s=0.15
            )
            papers.extend(backfill_papers)
    
    # Load existing catalog for deduplication
    catalog_path = nas_dir / 'catalog.jsonl'
    existing_catalog = {}
    if catalog_path.exists():
        with open(catalog_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        paper = json.loads(line)
                        existing_catalog[paper['paper_id']] = paper
                    except Exception:
                        pass
    
    # Merge new papers with existing catalog
    merged = dict(existing_catalog)
    for paper in papers:
        paper_id = paper['paper_id']
        if paper_id in merged:
            # Merge fields
            existing = merged[paper_id]
            existing['code_urls'] = sorted(list(set(existing.get('code_urls', []) + paper.get('code_urls', []))))
            existing['hf_upvotes'] = max(existing.get('hf_upvotes', 0), paper.get('hf_upvotes', 0))
            existing['categories'] = sorted(list(set(existing.get('categories', []) + paper.get('categories', []))))
            existing['sources'] = sorted(list(set(existing.get('sources', []) + [s for s in [paper.get('source')] if s is not None])))
        else:
            paper['sources'] = [paper.get('source')]
            merged[paper_id] = paper
    
    # Classify all papers
    all_papers = []
    for paper in merged.values():
        classified = classify_paper(paper)
        all_papers.append(classified)
    
    # Sort by priority score descending
    all_papers.sort(key=lambda p: p.get('priority_score', 0), reverse=True)
    
    # Papers seen today — use the merged/classified dicts, not the raw input
    today_ids = {p["paper_id"] for p in papers}
    today_papers = [merged[pid] for pid in today_ids if pid in merged]
    today_papers.sort(key=lambda p: p.get('priority_score', 0), reverse=True)
    
    # Write catalog
    nas_dir.mkdir(parents=True, exist_ok=True)
    catalog_tmp = catalog_path.with_suffix('.tmp')
    with open(catalog_tmp, 'w', encoding='utf-8') as f:
        for paper in all_papers:
            f.write(json.dumps(paper) + '\n')
    os.replace(catalog_tmp, catalog_path)
    
    # Write by_date
    by_date_dir = nas_dir / 'by_date'
    by_date_dir.mkdir(parents=True, exist_ok=True)
    date_jsonl = by_date_dir / f'{date_str}.jsonl'
    date_tmp = date_jsonl.with_suffix('.tmp')
    with open(date_tmp, 'w', encoding='utf-8') as f:
        for paper in today_papers:
            f.write(json.dumps(paper) + '\n')
    os.replace(date_tmp, date_jsonl)
    
    # Write digest markdown
    digest_path = by_date_dir / f'{date_str}_digest.md'
    digest_tmp = digest_path.with_suffix('.tmp')
    
    with open(digest_tmp, 'w', encoding='utf-8') as f:
        f.write(f"# Daily Research Intake Digest - {date_str}\n\n")
        f.write(f"**Total Papers in Catalog:** {len(all_papers)}\n")
        f.write(f"**New Papers Today:** {len(today_papers)}\n\n")
        
        # Top Code-Backed Papers
        code_papers = [p for p in today_papers if p.get('has_code')]
        if code_papers:
            f.write("## Top Code-Backed Papers\n\n")
            for paper in code_papers[:10]:
                f.write(f"- **{paper['title']}** (Priority: {paper['priority_score']})\n")
                if paper.get('code_urls'):
                    f.write(f"  - Code: {paper['code_urls'][0]}\n")
            f.write("\n")
        
        # ArchEvolve 29-Domain Highlights
        f.write("## ArchEvolve 29-Domain Highlights\n\n")
        for domain in ARCHEVOLVE_DOMAINS:
            domain_papers = [p for p in today_papers if domain in p.get('archevolve_domains', [])]
            if domain_papers:
                f.write(f"### {domain.upper()}\n")
                for paper in domain_papers[:3]:
                    f.write(f"- {paper['title']}\n")
                f.write("\n")
        
        # Core R&D Tracks
        f.write("## Core R&D Tracks\n\n")
        for track in CORE_TRACKS:
            track_papers = [p for p in today_papers if track in p.get('tracks', [])]
            if track_papers:
                f.write(f"### {track.upper()}\n")
                for paper in track_papers[:3]:
                    f.write(f"- {paper['title']}\n")
                f.write("\n")
        
        # Top-20 Industry Breakdown
        f.write("## Top-20 Industry Breakdown\n\n")
        for industry in TOP_20_INDUSTRIES:
            industry_papers = [p for p in today_papers if industry in p.get('industries', [])]
            if industry_papers:
                f.write(f"### {industry}\n")
                for paper in industry_papers[:3]:
                    f.write(f"- {paper['title']}\n")
                f.write("\n")
    
    os.replace(digest_tmp, digest_path)
    
    # Write by_domain
    by_domain_dir = nas_dir / 'by_domain'
    by_domain_dir.mkdir(parents=True, exist_ok=True)
    
    # ArchEvolve domains + coding, math, science
    domain_mapping = {
        **{d: d for d in ARCHEVOLVE_DOMAINS},
        'coding': 'coding',
        'math': 'math',
        'science': 'science',
    }
    
    for domain_file, domain_name in domain_mapping.items():
        domain_papers = [p for p in all_papers if domain_name in p.get('archevolve_domains', []) or domain_name in p.get('tracks', [])]
        domain_jsonl = by_domain_dir / f'{domain_file}.jsonl'
        domain_tmp = domain_jsonl.with_suffix('.tmp')
        with open(domain_tmp, 'w', encoding='utf-8') as f:
            for paper in domain_papers:
                f.write(json.dumps(paper) + '\n')
        os.replace(domain_tmp, domain_jsonl)
    
    # Write by_industry
    by_industry_dir = nas_dir / 'by_industry'
    by_industry_dir.mkdir(parents=True, exist_ok=True)
    
    for industry in TOP_20_INDUSTRIES:
        industry_papers = [p for p in all_papers if industry in p.get('industries', [])]
        industry_jsonl = by_industry_dir / f'{industry}.jsonl'
        industry_tmp = industry_jsonl.with_suffix('.tmp')
        with open(industry_tmp, 'w', encoding='utf-8') as f:
            for paper in industry_papers:
                f.write(json.dumps(paper) + '\n')
        os.replace(industry_tmp, industry_jsonl)
    
    # Download top PDFs if requested
    if download_top_pdfs > 0 and papers is None:
        pdf_dir = nas_dir / 'pdfs' / date_str
        pdf_dir.mkdir(parents=True, exist_ok=True)
        
        top_papers = [p for p in all_papers if p.get('pdf_url')][:download_top_pdfs]
        for paper in top_papers:
            pdf_path = pdf_dir / f"{paper['paper_id'].replace(':', '_').replace('/', '_')}.pdf"
            if pdf_path.exists():
                continue
            
            try:
                print(f"Downloading PDF: {paper['pdf_url']}", file=sys.stderr)
                req = urllib.request.Request(paper['pdf_url'], headers={'User-Agent': 'AxonResearchIntake/1.0'})
                with urllib.request.urlopen(req, timeout=30) as response:
                    pdf_tmp = pdf_path.with_suffix('.tmp')
                    with open(pdf_tmp, 'wb') as f:
                        f.write(response.read())
                    os.replace(pdf_tmp, pdf_path)
            except Exception as e:
                print(f"Warning: Failed to download PDF for {paper['paper_id']}: {e}", file=sys.stderr)
    
    # Emit RSI Queue
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_tmp = queue_path.with_suffix('.tmp')
    
    queue_data = {
        "schema": "axon.rsi_paper_intake_queue/1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "date": date_str,
        "total_catalog": len(all_papers),
        "new_today": len(today_papers),
        "by_rsi_loop": {},
        "by_archevolve_domain": {},
        "by_industry": {},
        "top_code_backed": [],
    }
    
    # Group by RSI loop
    rsi_groups = {}
    for paper in all_papers:
        for loop in paper.get('rsi_loops', []):
            if loop not in rsi_groups:
                rsi_groups[loop] = []
            rsi_groups[loop].append(paper)
    
    for loop, papers_list in rsi_groups.items():
        queue_data['by_rsi_loop'][loop] = [p['paper_id'] for p in papers_list[:10]]
    
    # Group by ArchEvolve domain
    domain_groups = {}
    for paper in all_papers:
        for domain in paper.get('archevolve_domains', []):
            if domain not in domain_groups:
                domain_groups[domain] = []
            domain_groups[domain].append(paper)
    
    for domain, papers_list in domain_groups.items():
        queue_data['by_archevolve_domain'][domain] = [p['paper_id'] for p in papers_list[:10]]
    
    # Group by industry
    industry_groups = {}
    for paper in all_papers:
        for industry in paper.get('industries', []):
            if industry not in industry_groups:
                industry_groups[industry] = []
            industry_groups[industry].append(paper)
    
    for industry, papers_list in industry_groups.items():
        queue_data['by_industry'][industry] = [p['paper_id'] for p in papers_list[:5]]
    
    # Top code-backed
    code_papers = [p for p in all_papers if p.get('has_code')]
    queue_data['top_code_backed'] = [p['paper_id'] for p in code_papers[:20]]
    
    with open(queue_tmp, 'w', encoding='utf-8') as f:
        json.dump(queue_data, f, separators=(',', ':'))
    os.replace(queue_tmp, queue_path)
    
    # Build SQLite FTS5 research TKG
    tkg_db = nas_dir / 'research_tkg.sqlite'
    build_research_tkg(all_papers, tkg_db)
    if tkg_db_path is not None and tkg_db_path != tkg_db:
        build_research_tkg(all_papers, tkg_db_path)
    
    # Emit training_recipes_queue.json
    recipe_papers = [p for p in all_papers if p.get('recipe_tags')][:50]
    recipe_queue_path = queue_path.parent / 'training_recipes_queue.json'
    recipe_queue_tmp = recipe_queue_path.with_suffix('.tmp')
    recipe_queue_data = [
        {
            'paper_id': p['paper_id'],
            'title': p.get('title', ''),
            'published': p.get('published', ''),
            'recipe_tags': p.get('recipe_tags', []),
            'archevolve_domains': p.get('archevolve_domains', []),
            'code_urls': p.get('code_urls', []),
            'priority_score': p.get('priority_score', 0),
            'hf_upvotes': p.get('hf_upvotes', 0),
        }
        for p in recipe_papers
    ]
    with open(recipe_queue_tmp, 'w', encoding='utf-8') as f:
        json.dump(recipe_queue_data, f, indent=2)
    os.replace(recipe_queue_tmp, recipe_queue_path)
    
    # Emit superopt_research_challenger_queue.json
    superopt_papers = [
        p for p in all_papers
        if p.get('systems_tags') or 'compilebench_metalbench' in p.get('rsi_loops', [])
    ][:50]
    lowering_queue_path = queue_path.parent / 'native_kernel_lowering_queue.jsonl'
    lowering_tickets: List[Dict[str, Any]] = []
    if lowering_queue_path.exists():
        with open(lowering_queue_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        lowering_tickets.append(json.loads(line))
                    except Exception:
                        pass
    superopt_queue_path = queue_path.parent / 'superopt_research_challenger_queue.json'
    superopt_queue_tmp = superopt_queue_path.with_suffix('.tmp')
    superopt_queue_data = {
        'papers': [
            {
                'paper_id': p['paper_id'],
                'title': p.get('title', ''),
                'published': p.get('published', ''),
                'systems_tags': p.get('systems_tags', []),
                'rsi_loops': p.get('rsi_loops', []),
                'priority_score': p.get('priority_score', 0),
            }
            for p in superopt_papers
        ],
        'lowering_tickets': lowering_tickets,
    }
    with open(superopt_queue_tmp, 'w', encoding='utf-8') as f:
        json.dump(superopt_queue_data, f, indent=2)
    os.replace(superopt_queue_tmp, superopt_queue_path)
    
    return {
        "status": "success",
        "total_catalog": len(all_papers),
        "new_today": len(today_papers),
        "date": date_str,
        "tkg_db": str(tkg_db),
        "training_recipes_queue": str(recipe_queue_path),
        "superopt_queue": str(superopt_queue_path),
    }

# ---------------------------------------------------------------------------
# Self-Test (100% Offline)
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    """Run 100% offline self-test with synthetic data."""
    
    # Synthetic arXiv Atom XML covering all domains
    synthetic_arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2301.00001v1</id>
    <title>Large Language Model Verification with Process Reward Models</title>
    <summary>We present a novel approach to LLM verification using process reward models. Code available at https://github.com/test/llm-verifier</summary>
    <published>2023-01-01T00:00:00Z</published>
    <updated>2023-01-01T00:00:00Z</updated>
    <author><name>Test Author</name></author>
    <category term="cs.CL"/>
    <category term="cs.AI"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00002v1</id>
    <title>World Models for Embodied AI Agents</title>
    <summary>We develop world models for embodied AI agents in simulation environments.</summary>
    <published>2023-01-02T00:00:00Z</published>
    <updated>2023-01-02T00:00:00Z</updated>
    <author><name>Test Author 2</name></author>
    <category term="cs.AI"/>
    <category term="cs.RO"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00003v1</id>
    <title>Diffusion Models for Image Generation</title>
    <summary>Novel diffusion architecture for high-quality image generation tasks.</summary>
    <published>2023-01-03T00:00:00Z</published>
    <updated>2023-01-03T00:00:00Z</updated>
    <author><name>Test Author 3</name></author>
    <category term="cs.CV"/>
    <category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00004v1</id>
    <title>Fintech Applications of Machine Learning</title>
    <summary>Machine learning applications in banking and financial trading systems.</summary>
    <published>2023-01-04T00:00:00Z</published>
    <updated>2023-01-04T00:00:00Z</updated>
    <author><name>Test Author 4</name></author>
    <category term="q-fin.CP"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00005v1</id>
    <title>Healthcare AI: Medical Diagnosis with Deep Learning</title>
    <summary>Deep learning approaches to medical diagnosis and healthcare applications.</summary>
    <published>2023-01-05T00:00:00Z</published>
    <updated>2023-01-05T00:00:00Z</updated>
    <author><name>Test Author 5</name></author>
    <category term="q-bio.QM"/>
  </entry>
</feed>
"""
    
    # Synthetic HF Daily Papers JSON — covering all 29 ArchEvolve domains
    synthetic_hf_json = json.dumps([
        {
            "paper": {
                "id": "2301.00006",
                "title": "Cybersecurity Threat Detection with Neural Networks",
                "summary": "Neural network approaches to cybersecurity threat detection and intrusion prevention.",
                "upvotes": 42,
                "githubRepo": "test/cybersec-ml",
                "categories": ["cs.CR", "cs.LG"],
                "authors": ["Test Author 6"],
                "publishedAt": "2023-01-06T00:00:00Z",
                "updatedAt": "2023-01-06T00:00:00Z",
            }
        },
        {
            "paper": {
                "id": "2301.00007",
                "title": "Compiler Optimization with Reinforcement Learning",
                "summary": "Reinforcement learning for compiler optimization and code generation.",
                "upvotes": 35,
                "categories": ["cs.PL", "cs.LG"],
                "authors": ["Test Author 7"],
                "publishedAt": "2023-01-07T00:00:00Z",
                "updatedAt": "2023-01-07T00:00:00Z",
            }
        },
        # -- 22 new-domain synthetic papers --
        {"paper": {"id": "2301.00008", "title": "Optimal Control via Policy Optimization", "summary": "Reinforcement learning with actor-critic policy optimization for trajectory control.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T8"], "publishedAt": "2023-01-08T00:00:00Z", "updatedAt": "2023-01-08T00:00:00Z"}},
        {"paper": {"id": "2301.00009", "title": "Neural Audio Codec with RVQ Tokenizer", "summary": "A codec using RVQ and FSQ quantization for high-fidelity audio compression at low bitrate.", "upvotes": 10, "categories": ["cs.SD"], "authors": ["T9"], "publishedAt": "2023-01-09T00:00:00Z", "updatedAt": "2023-01-09T00:00:00Z"}},
        {"paper": {"id": "2301.00010", "title": "Conformal Forecasting for Time Series", "summary": "Quantile-based conformal forecasting with anomaly detection on financial time series.", "upvotes": 10, "categories": ["stat.ML"], "authors": ["T10"], "publishedAt": "2023-01-10T00:00:00Z", "updatedAt": "2023-01-10T00:00:00Z"}},
        {"paper": {"id": "2301.00011", "title": "Graph Neural Message Passing for Compiler IR", "summary": "GNN with message passing on knowledge graph relational network topology for compiler IR optimization.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T11"], "publishedAt": "2023-01-11T00:00:00Z", "updatedAt": "2023-01-11T00:00:00Z"}},
        {"paper": {"id": "2301.00012", "title": "Hypernetwork LoRA for Fast Weight Meta-Learning", "summary": "Hypernetwork with LoRA adapter generation for test-time adaptation and meta-learning.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T12"], "publishedAt": "2023-01-12T00:00:00Z", "updatedAt": "2023-01-12T00:00:00Z"}},
        {"paper": {"id": "2301.00013", "title": "Fourier Neural Operator for Navier-Stokes PDE", "summary": "FNO-based PDE solver for Navier-Stokes fluid advection with neural field PINN surrogate.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T13"], "publishedAt": "2023-01-13T00:00:00Z", "updatedAt": "2023-01-13T00:00:00Z"}},
        {"paper": {"id": "2301.00014", "title": "Causal Inference with Counterfactual Uplift Estimation", "summary": "Treatment effect CATE estimation via do-calculus with propensity confounding adjustment.", "upvotes": 10, "categories": ["stat.ML"], "authors": ["T14"], "publishedAt": "2023-01-14T00:00:00Z", "updatedAt": "2023-01-14T00:00:00Z"}},
        {"paper": {"id": "2301.00015", "title": "Lean 4 Theorem Proving with Formal Verification", "summary": "Automated theorem proving in Lean 4 with SMT and SAT solver proof assistant for program synthesis.", "upvotes": 10, "categories": ["cs.LO"], "authors": ["T15"], "publishedAt": "2023-01-15T00:00:00Z", "updatedAt": "2023-01-15T00:00:00Z"}},
        {"paper": {"id": "2301.00016", "title": "Full-Duplex Speech Voice TTS System", "summary": "ASR and TTS audio language model for spoken dialogue with prosody-aware full-duplex voice synthesis.", "upvotes": 10, "categories": ["cs.SD"], "authors": ["T16"], "publishedAt": "2023-01-16T00:00:00Z", "updatedAt": "2023-01-16T00:00:00Z"}},
        {"paper": {"id": "2301.00017", "title": "DiT for Text-to-Image Generation", "summary": "MMDiT architecture for image generation with layout control and typography via ControlNet.", "upvotes": 10, "categories": ["cs.CV"], "authors": ["T17"], "publishedAt": "2023-01-17T00:00:00Z", "updatedAt": "2023-01-17T00:00:00Z"}},
        {"paper": {"id": "2301.00018", "title": "Spatiotemporal Video Generation Model", "summary": "Text-to-video DiT with lip-sync and audio-video spatiotemporal generation.", "upvotes": 10, "categories": ["cs.CV"], "authors": ["T18"], "publishedAt": "2023-01-18T00:00:00Z", "updatedAt": "2023-01-18T00:00:00Z"}},
        {"paper": {"id": "2301.00019", "title": "Music Generation with Neural Vocoder", "summary": "Audio synthesis for music generation with foley sound effect and stem separation using acoustics-aware vocoder.", "upvotes": 10, "categories": ["cs.SD"], "authors": ["T19"], "publishedAt": "2023-01-19T00:00:00Z", "updatedAt": "2023-01-19T00:00:00Z"}},
        {"paper": {"id": "2301.00020", "title": "3D Gaussian Splatting for Mesh Generation", "summary": "3DGS-based 3D generation with PBR mesh and skeletal motion avatar human motion synthesis.", "upvotes": 10, "categories": ["cs.CV"], "authors": ["T20"], "publishedAt": "2023-01-20T00:00:00Z", "updatedAt": "2023-01-20T00:00:00Z"}},
        {"paper": {"id": "2301.00021", "title": "Grammar-Constrained Code Generation with SVG and HTML", "summary": "Structured output code generation for SVG, HTML, React UI generation and CAD with grammar-constrained decoding.", "upvotes": 10, "categories": ["cs.SE"], "authors": ["T21"], "publishedAt": "2023-01-21T00:00:00Z", "updatedAt": "2023-01-21T00:00:00Z"}},
        {"paper": {"id": "2301.00022", "title": "Molecular Design with AlphaFold for Drug Discovery", "summary": "Protein design and molecular crystal prediction for drug discovery docking with AlphaFold binding affinity and catalyst optimization.", "upvotes": 10, "categories": ["q-bio.BM"], "authors": ["T22"], "publishedAt": "2023-01-22T00:00:00Z", "updatedAt": "2023-01-22T00:00:00Z"}},
        {"paper": {"id": "2301.00023", "title": "Vision-Language-Action Robot Manipulation", "summary": "VLA embodied robot for locomotion manipulation and grasping in autonomous driving scenarios.", "upvotes": 10, "categories": ["cs.RO"], "authors": ["T23"], "publishedAt": "2023-01-23T00:00:00Z", "updatedAt": "2023-01-23T00:00:00Z"}},
        {"paper": {"id": "2301.00024", "title": "Differential Privacy for Tabular Synthetic Data", "summary": "Copula-based synthetic data generation for structured tables with differential privacy on imbalanced tabular data.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T24"], "publishedAt": "2023-01-24T00:00:00Z", "updatedAt": "2023-01-24T00:00:00Z"}},
        {"paper": {"id": "2301.00025", "title": "CRISPR Gene Regulation with Genomic Sequence Models", "summary": "DNA and RNA nucleotide genome analysis with CRISPR gene regulation enhancer prediction via sequence biology models.", "upvotes": 10, "categories": ["q-bio.GN"], "authors": ["T25"], "publishedAt": "2023-01-25T00:00:00Z", "updatedAt": "2023-01-25T00:00:00Z"}},
        {"paper": {"id": "2301.00026", "title": "Theory of Mind in Multi-Agent Social Simulation", "summary": "Multi-agent belief negotiation and human behavior simulation with persona empathy in social simulation.", "upvotes": 10, "categories": ["cs.AI"], "authors": ["T26"], "publishedAt": "2023-01-26T00:00:00Z", "updatedAt": "2023-01-26T00:00:00Z"}},
        {"paper": {"id": "2301.00027", "title": "Pharmacokinetics Modeling with Neural ODE", "summary": "Metabolic physiology hemodynamics modeling with PK/PD glucose insulin endocrine organ simulation via neural ODE.", "upvotes": 10, "categories": ["q-bio.QM"], "authors": ["T27"], "publishedAt": "2023-01-27T00:00:00Z", "updatedAt": "2023-01-27T00:00:00Z"}},
        {"paper": {"id": "2301.00028", "title": "Spiking Neural Network for EEG Brain-Computer Interface", "summary": "SNN with leaky integrate-and-fire neurons for EEG BCI brain-computer cortex connectome neuroscience applications.", "upvotes": 10, "categories": ["cs.NE"], "authors": ["T28"], "publishedAt": "2023-01-28T00:00:00Z", "updatedAt": "2023-01-28T00:00:00Z"}},
        {"paper": {"id": "2301.00029", "title": "Single-Cell Virtual Cell Perturbation Analysis", "summary": "scRNA virtual cell model for tissue perturbation with microbiome bacteria gut cellular omics profiling.", "upvotes": 10, "categories": ["q-bio.CB"], "authors": ["T29"], "publishedAt": "2023-01-29T00:00:00Z", "updatedAt": "2023-01-29T00:00:00Z"}},
        {"paper": {"id": "2301.00030", "title": "Contrastive Representation Learning with Embedding Encoder", "summary": "Contrastive learning for representation embedding with a learned encoder for downstream tasks.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T30"], "publishedAt": "2023-01-30T00:00:00Z", "updatedAt": "2023-01-30T00:00:00Z"}},
        {"paper": {"id": "2301.00031", "title": "Routing Policy Selection with Contextual Bandits", "summary": "We study routing policies for model selection using contextual bandits and mixture of experts.", "upvotes": 10, "categories": ["cs.LG"], "authors": ["T31"], "publishedAt": "2023-01-31T00:00:00Z", "updatedAt": "2023-01-31T00:00:00Z"}},
    ])
    
    # Parse synthetic data
    arxiv_papers = parse_arxiv_atom(synthetic_arxiv_xml)
    hf_papers = parse_hf_daily_papers(synthetic_hf_json)
    
    all_papers = arxiv_papers + hf_papers
    
    # ---- New hermetic tests ----
    
    # Test 1: generate_backfill_dates determinism (no network)
    from datetime import datetime as _dt
    fixed_end = _dt(2023, 6, 15, tzinfo=timezone.utc)  # Thursday
    dates_7 = generate_backfill_dates(7, end_date=fixed_end, step_days=1)
    assert len(dates_7) == 7, f"Expected 7 dates, got {len(dates_7)}"
    # All dates should be weekdays (Mon-Fri)
    for d in dates_7:
        dt = _dt.strptime(d, '%Y-%m-%d')
        assert dt.weekday() < 5, f"Backfill date {d} is a weekend day"
    # Deterministic: running again with same end_date gives same result
    dates_7b = generate_backfill_dates(7, end_date=fixed_end, step_days=1)
    assert dates_7 == dates_7b, "generate_backfill_dates not deterministic"
    # Large backfill should use step_days=2 by default
    dates_100 = generate_backfill_dates(100, end_date=fixed_end)
    # step_days=2 means we skip every other day, so 100 weekday dates span more calendar days
    assert len(dates_100) == 100, f"Expected 100 dates, got {len(dates_100)}"
    
    # Test 2: classify_paper detects recipe_tags and systems_tags
    test_paper = {
        'paper_id': 'arxiv:test_recipe',
        'title': 'Muon Optimizer with GRPO and FP8 Quantization',
        'summary': 'We use muon optimizer with GRPO reinforcement learning and fp8 quantization for efficient training with triton kernels.',
        'categories': ['cs.LG'],
        'code_urls': [],
        'hf_upvotes': 0,
    }
    classified = classify_paper(dict(test_paper))
    assert 'optimizer' in classified.get('recipe_tags', []), f"Missing optimizer tag: {classified.get('recipe_tags')}"
    assert 'rl_policy' in classified.get('recipe_tags', []), f"Missing rl_policy tag: {classified.get('recipe_tags')}"
    assert 'quantization_fp4_fp8' in classified.get('systems_tags', []), f"Missing quantization tag: {classified.get('systems_tags')}"
    assert 'gpu_kernel_sm120' in classified.get('systems_tags', []), f"Missing gpu_kernel tag: {classified.get('systems_tags')}"
    assert 'recipe_evolve' in classified.get('rsi_loops', []), f"Missing recipe_evolve in rsi_loops: {classified.get('rsi_loops')}"

    # Test 2b: classify_paper routes cs.CR / defensive cyber papers to axon_cyber_rsi & axon_cyber_discovery
    cyber_paper = {
        'paper_id': 'arxiv:test_cyber_apr',
        'title': 'Cheap Crash-Site Vulnerability Repair with Sanitizer Fuzzing and Prompt Injection Defense',
        'summary': 'Automated program repair for buffer overflow CVE vulnerabilities using AddressSanitizer fuzzing and hierarchy-aware indirect prompt injection guards.',
        'categories': ['cs.CR', 'cs.SE'],
        'code_urls': ['https://github.com/test/cyber-apr'],
        'hf_upvotes': 12,
    }
    cyber_classified = classify_paper(dict(cyber_paper))
    assert 'axon_cyber_rsi' in cyber_classified.get('rsi_loops', []), f"Missing axon_cyber_rsi: {cyber_classified.get('rsi_loops')}"
    assert 'axon_cyber_discovery' in cyber_classified.get('rsi_loops', []), f"Missing axon_cyber_discovery: {cyber_classified.get('rsi_loops')}"
    assert 'cybersecurity' in cyber_classified.get('industries', []), f"Missing cybersecurity industry: {cyber_classified.get('industries')}"
    assert len(cyber_classified.get('cyber_buckets', [])) >= 3, f"Expected >=3 cyber buckets: {cyber_classified.get('cyber_buckets')}"
    
    # Test 3: run_intake with SQLite TKG, training_recipes_queue, and superopt queue
    # Create a synthetic paper with recipe_tags and systems_tags that will survive classification
    recipe_paper = {
        'paper_id': 'arxiv:test_systems',
        'title': 'CUDA Kernel Optimization with Compiler IR',
        'summary': 'We optimize CUDA kernels using compiler IR techniques with speculative decoding via draft model for faster inference.',
        'categories': ['cs.PL', 'cs.AR'],
        'code_urls': ['https://github.com/test/kernel-opt'],
        'hf_upvotes': 15,
    }
    recipe_classified = classify_paper(dict(recipe_paper))
    
    # Create a temp native_kernel_lowering_queue.jsonl
    import sqlite3
    with tempfile.TemporaryDirectory() as tmpdir2:
        nas_dir2 = Path(tmpdir2) / 'nas2'
        queue_path2 = Path(tmpdir2) / 'queue.json'
        lowering_path = Path(tmpdir2) / 'native_kernel_lowering_queue.jsonl'
        
        # Write a lowering ticket
        with open(lowering_path, 'w') as f:
            f.write(json.dumps({'ticket_id': 'TKT-001', 'kernel': 'flash_attn', 'status': 'pending'}) + '\n')
        
        # Run intake with synthetic papers + a tkg_db_path
        tkg_db_path = Path(tmpdir2) / 'custom_tkg.sqlite'
        result3 = run_intake(
            nas_dir=nas_dir2,
            queue_path=queue_path2,
            papers=[recipe_classified],
            date_str='2023-06-15',
            tkg_db_path=tkg_db_path,
        )
        
        # Verify SQLite TKG was built and queryable via FTS5
        assert (nas_dir2 / 'research_tkg.sqlite').exists(), "research_tkg.sqlite missing in nas_dir"
        assert tkg_db_path.exists(), "custom tkg_db_path not created"
        
        conn = sqlite3.connect(str(nas_dir2 / 'research_tkg.sqlite'))
        cur = conn.cursor()
        # Verify FTS5 MATCH works
        cur.execute("SELECT paper_id FROM papers_fts WHERE papers_fts MATCH 'CUDA'")
        fts_rows = cur.fetchall()
        conn.close()
        assert len(fts_rows) > 0, "FTS5 MATCH 'CUDA' returned no results"
        
        # Verify training_recipes_queue.json exists
        recipe_queue = queue_path2.parent / 'training_recipes_queue.json'
        assert recipe_queue.exists(), "training_recipes_queue.json missing"
        with open(recipe_queue) as f:
            rq_data = json.load(f)
            assert isinstance(rq_data, list), "training_recipes_queue should be a list"
        
        # Verify superopt_research_challenger_queue.json exists and includes lowering ticket
        superopt_queue = queue_path2.parent / 'superopt_research_challenger_queue.json'
        assert superopt_queue.exists(), "superopt_research_challenger_queue.json missing"
        with open(superopt_queue) as f:
            sq_data = json.load(f)
            assert 'lowering_tickets' in sq_data, "superopt queue missing lowering_tickets"
            assert len(sq_data['lowering_tickets']) >= 1, "lowering ticket not included"
            assert sq_data['lowering_tickets'][0]['ticket_id'] == 'TKT-001'
    
    # Test 4: Industry classification doesn't falsely match on generic ML words
    # and archevolve domain 'router' correctly maps to routing policy instead of RL policy
    ml_heavyword_paper = {
        'paper_id': 'arxiv:test_router_and_heavywords',
        'title': 'Routing Policy Selection with Contextual Bandits and Mixture of Experts',
        'summary': 'We study router systems for model selection via routing policy, contextual bandits, and mixture of experts for complex pipelines.',
        'categories': ['cs.LG'],
        'code_urls': [],
        'hf_upvotes': 0,
    }
    classified_router = classify_paper(dict(ml_heavyword_paper))
    assert 'router' in classified_router.get('archevolve_domains', []), "Missing expected router domain"

    # Test 5: Industry classification doesn't falsely match on generic ML words
    ml_heavyword_paper = {
        'paper_id': 'arxiv:test_ml_heavywords',
        'title': 'Reinforcement Learning Policy in Latent Space with Neural Networks for Building Properties',
        'summary': 'We study reinforcement learning policy optimization in latent space using neural networks to predict mathematical properties of building models in simulated environments with expressive power evaluation.',
        'categories': ['cs.LG'],
        'code_urls': [],
        'hf_upvotes': 0,
    }
    classified_ml = classify_paper(dict(ml_heavyword_paper))
    for industry in ['education_edtech', 'government_defense_policy', 'aerospace_satellites', 'telecom_networking', 'real_estate_construction']:
        assert industry not in classified_ml.get('industries', []), f"Falsely tagged with {industry}"
    assert 'router' not in classified_ml.get('archevolve_domains', []), "Falsely tagged as router due to RL policy"

    # ---- End new hermetic tests ----
    
    # Run intake twice to test deduplication
    with tempfile.TemporaryDirectory() as tmpdir:
        nas_dir = Path(tmpdir) / 'nas'
        queue_path = Path(tmpdir) / 'queue.json'
        
        # First run
        result1 = run_intake(
            nas_dir=nas_dir,
            queue_path=queue_path,
            papers=all_papers,
            date_str='2023-01-01',
        )
        
        # Verify files exist
        assert (nas_dir / 'catalog.jsonl').exists(), "catalog.jsonl missing"
        assert (nas_dir / 'by_date' / '2023-01-01.jsonl').exists(), "date jsonl missing"
        assert (nas_dir / 'by_date' / '2023-01-01_digest.md').exists(), "digest missing"
        assert queue_path.exists(), "queue json missing"
        
        # Verify JSON validity
        with open(nas_dir / 'catalog.jsonl', 'r') as f:
            catalog_lines = f.readlines()
            assert len(catalog_lines) > 0, "catalog empty"
            for line in catalog_lines:
                json.loads(line)  # Should not raise
        
        with open(queue_path, 'r') as f:
            queue_data = json.load(f)
            assert queue_data['schema'] == 'axon.rsi_paper_intake_queue/1', "queue schema wrong"
            assert queue_data['total_catalog'] > 0, "queue total_catalog wrong"
        
        # Second run (should deduplicate)
        result2 = run_intake(
            nas_dir=nas_dir,
            queue_path=queue_path,
            papers=all_papers,
            date_str='2023-01-01',
        )
        
        # Verify deduplication
        assert result2['total_catalog'] == result1['total_catalog'], "deduplication failed"
        
        # Verify ARCHEVOLVE_DOMAINS has exactly 29 domains
        assert len(ARCHEVOLVE_DOMAINS) == 29, f"ARCHEVOLVE_DOMAINS has {len(ARCHEVOLVE_DOMAINS)} entries, expected 29"
        
        # Verify all 29 domain keys appear in queue["by_archevolve_domain"]
        with open(queue_path, 'r') as f:
            queue_data = json.load(f)
        by_domain = queue_data.get('by_archevolve_domain', {})
        missing = [d for d in ARCHEVOLVE_DOMAINS if d not in by_domain]
        assert not missing, f"domains missing from queue by_archevolve_domain: {missing}"
        
        # Test _baseline.json guard
        try:
            run_intake(
                nas_dir=Path(tmpdir) / 'test_baseline.json',
                queue_path=queue_path,
                papers=[],
            )
            assert False, "_baseline.json guard did not trigger"
        except ValueError:
            pass  # Expected
    
    return {
        "self_test": "PASS",
        "wrong_acc": 0,
        "total_papers": len(all_papers),
        "arxiv_papers": len(arxiv_papers),
        "hf_papers": len(hf_papers),
    }

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Daily Research & Top-20 Industry Paper Intake Pipeline"
    )
    parser.add_argument('--self-test', action='store_true', help="Run 100%% offline self-test")
    parser.add_argument('--nas-dir', type=Path, default=Path('/mnt/nas/AI-Dev/research/daily_papers'),
                        help="NAS directory for paper archive")
    parser.add_argument('--queue-path', type=Path, 
                        default=Path('/var/lib/axon-forge/telemetry/rsi_paper_intake_queue.json'),
                        help="RSI Loop Intake Queue path")
    parser.add_argument('--max-per-group', type=int, default=20,
                        help="Maximum papers per arXiv query group")
    parser.add_argument('--sleep-s', type=float, default=3.0,
                        help="Sleep duration between API calls (polite rate limiting)")
    parser.add_argument('--download-top-pdfs', type=int, default=5,
                        help="Download top N highest-priority PDFs (0 to disable)")
    parser.add_argument('--backfill-days', type=int, default=0,
                        help="Number of days to backfill HF Daily Papers (0 = no backfill)")
    parser.add_argument('--hf-step-days', type=int, default=None,
                        help="Step days between backfill dates (default: 2 if backfill_days>90, else 1)")
    parser.add_argument('--tkg-db', type=Path, default=Path('/var/lib/axon-forge/kg/research_tkg.sqlite'),
                        help="Path to custom research_tkg.sqlite (default: /var/lib/axon-forge/kg/research_tkg.sqlite)")
    parser.add_argument('--rebuild-from-catalog', action='store_true',
                        help="Rebuild queues and TKG from existing catalog.jsonl (no network fetching)")
    parser.add_argument('--json', action='store_true', help="Output results as JSON")
    
    args = parser.parse_args()
    
    if args.self_test:
        result = run_self_test()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Self-test: {result['self_test']}")
            print(f"Total papers: {result['total_papers']}")
            print(f"  - arXiv: {result['arxiv_papers']}")
            print(f"  - HF Daily: {result['hf_papers']}")
        return 0
    
    # Run actual intake
    try:
        # If --rebuild-from-catalog is passed, skip fetching and rebuild from existing catalog
        papers_to_fetch = [] if args.rebuild_from_catalog else None
        
        result = run_intake(
            nas_dir=args.nas_dir,
            queue_path=args.queue_path,
            papers=papers_to_fetch,
            max_per_group=args.max_per_group,
            sleep_s=args.sleep_s,
            download_top_pdfs=args.download_top_pdfs,
            backfill_days=args.backfill_days,
            hf_step_days=args.hf_step_days,
            tkg_db_path=args.tkg_db,
        )
        
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Intake complete: {result['status']}")
            print(f"Total catalog: {result['total_catalog']} papers")
            print(f"New today: {result['new_today']} papers")
            print(f"Date: {result['date']}")
        
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())