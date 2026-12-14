#!/usr/bin/env python3
"""cereworld_voice_mixer_atlas — 100-Voice Procedural Kokoro Library + 48-Accent / 30-Language Atlas.

Provides legally clean, infinite unique NPC voices & World Creator Studio voice mixing
built strictly on open-license models already on NAS (no scraped YouTube/celebrity likeness):
  * Real 54-Tensor Kokoro-82M style vector loader & convex latent blender
    (`/mnt/nas/Models/hf-research/hexgrad--Kokoro-82M/voices/*.pt`)
  * Real 5-axis PCA macro creator sliders (`warmth`, `depth_gender_axis`,
    `articulation_crispness`, `cadence_energy`, `resonance_age`)
  * 100 cosine-separated procedural NPC voice presets (`voice_001`..`voice_100`)
    enforcing `max_single_weight <= 0.65` so no preset clones a single base voice
  * 30 Native Languages (23 Tier-1 NAS Kokoro/Chatterbox-V3 + 7 Tier-2 Indic/SEA)
  * 48 Curated Regional Accents (Korean, Thai, Mexican, Chilean, Argentine, Colombian,
    North/South/West/East/Punjabi Indian English, Scottish, Irish, Australian, Nigerian,
    Kenyan, Japanese, Cantonese, Vietnamese, Filipino, Egyptian, Levantine, etc.)
  * Creator Voice Mixer API (`mix_voice_recipe`, `synthesize_blended_style_tensor`,
    `assign_unique_world_voices`, `export_voice_atlas`)

Safety: CPU-only / GPU-0 safe; all output paths checked with assert_safe_target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.voice_mixer_atlas.v1"
KOKORO_VOICES_DIR = Path("/mnt/nas/Models/hf-research/hexgrad--Kokoro-82M/voices")
DEFAULT_VOICE_OUT_DIR = Path("/var/lib/axon-forge/voices")

ROOM_FX_PRESETS: Tuple[str, ...] = (
    "clean",
    "warm_hearth",
    "catacombs_reverb",
    "helmet_visor",
    "cyber_radio_comms",
    "spirit_echo",
    "droid_vocoder",
)

EMOTION_TAGS: Tuple[str, ...] = (
    "neutral",
    "warm",
    "cheerful",
    "urgent",
    "whisper",
    "menacing",
    "solemn",
    "excited",
)

PCA_SLIDER_NAMES: Tuple[str, ...] = (
    "warmth",
    "depth_gender_axis",
    "articulation_crispness",
    "cadence_energy",
    "resonance_age",
)

# 30 High-ROI Native Languages (~97% global gaming reach)
NATIVE_LANGUAGES_30: Tuple[Dict[str, Any], ...] = (
    # Tier 1: 23 native languages already on NAS (Kokoro-82M + Chatterbox Multilingual V3)
    {"code": "en", "name": "English", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "es", "name": "Spanish", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "zh", "name": "Chinese (Mandarin)", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "hi", "name": "Hindi", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "ja", "name": "Japanese", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "ko", "name": "Korean", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "pt", "name": "Portuguese", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "fr", "name": "French", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "de", "name": "German", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "it", "name": "Italian", "tier": 1, "engine": "kokoro_82m+chatterbox_v3_mtl", "nas_ready": True},
    {"code": "ar", "name": "Arabic", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "ru", "name": "Russian", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "tr", "name": "Turkish", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "pl", "name": "Polish", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "nl", "name": "Dutch", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "sv", "name": "Swedish", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "da", "name": "Danish", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "no", "name": "Norwegian", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "fi", "name": "Finnish", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "el", "name": "Greek", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "he", "name": "Hebrew", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "ms", "name": "Malay", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    {"code": "sw", "name": "Swahili", "tier": 1, "engine": "chatterbox_v3_mtl", "nas_ready": True},
    # Tier 2: 7 high-ROI regional Indian + Southeast Asian native languages
    {"code": "ta", "name": "Tamil", "tier": 2, "engine": "indic_parler_tts", "nas_ready": False},
    {"code": "te", "name": "Telugu", "tier": 2, "engine": "indic_parler_tts", "nas_ready": False},
    {"code": "bn", "name": "Bengali", "tier": 2, "engine": "indic_parler_tts", "nas_ready": False},
    {"code": "mr", "name": "Marathi", "tier": 2, "engine": "indic_parler_tts", "nas_ready": False},
    {"code": "pa", "name": "Punjabi", "tier": 2, "engine": "indic_parler_tts", "nas_ready": False},
    {"code": "th", "name": "Thai", "tier": 2, "engine": "mms_tts_thai_or_f5_thai", "nas_ready": False},
    {"code": "vi", "name": "Vietnamese", "tier": 2, "engine": "mms_tts_vi", "nas_ready": False},
)

# 48 Curated Regional Accents (peak perceptual ROI without menu bloat)
REGIONAL_ACCENTS_48: Tuple[Dict[str, Any], ...] = (
    # English Regional (10)
    {"id": "en_us_general", "label": "US General", "region": "North America", "lang": "en", "route": "kokoro_blend", "cfg": 0.50, "ref": "Kokoro_Apache2"},
    {"id": "en_us_south", "label": "US Southern", "region": "North America", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_CC0"},
    {"id": "en_us_ny", "label": "US Northeast / Metro", "region": "North America", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_CC0"},
    {"id": "en_ca", "label": "Canadian English", "region": "North America", "lang": "en", "route": "kokoro_blend", "cfg": 0.50, "ref": "CommonVoice_CC0"},
    {"id": "en_gb_rp", "label": "British RP", "region": "Europe", "lang": "en", "route": "kokoro_blend", "cfg": 0.50, "ref": "Kokoro_Apache2"},
    {"id": "en_gb_scottish", "label": "Scottish English", "region": "Europe", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_CC0"},
    {"id": "en_ie_irish", "label": "Irish English", "region": "Europe", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_CC0"},
    {"id": "en_gb_welsh", "label": "Welsh English", "region": "Europe", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_CC0"},
    {"id": "en_au", "label": "Australian English", "region": "Oceania", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_CC0"},
    {"id": "en_nz", "label": "New Zealand English", "region": "Oceania", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_CC0"},
    # Latin America & Iberia (7)
    {"id": "es_mx", "label": "Mexican Spanish / MX-EN", "region": "Latin America", "lang": "es", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "OpenSLR_SLR73_MX"},
    {"id": "es_cl", "label": "Chilean Spanish / CL-EN", "region": "Latin America", "lang": "es", "route": "chatterbox_v3_crosslingual", "cfg": 0.62, "ref": "OpenSLR_SLR71_CL"},
    {"id": "es_ar", "label": "Argentine Rioplatense", "region": "Latin America", "lang": "es", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "OpenSLR_SLR61_AR"},
    {"id": "es_co", "label": "Colombian Spanish", "region": "Latin America", "lang": "es", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "OpenSLR_SLR72_CO"},
    {"id": "es_es", "label": "Castilian Spanish", "region": "Europe", "lang": "es", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_Apache2"},
    {"id": "pt_br", "label": "Brazilian Portuguese", "region": "Latin America", "lang": "pt", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_Apache2"},
    {"id": "pt_pt", "label": "European Portuguese", "region": "Europe", "lang": "pt", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_CC0"},
    # Indian Regional (6)
    {"id": "en_in_north", "label": "North Indian / Delhi (HI-EN)", "region": "South Asia", "lang": "hi", "route": "kokoro_blend", "cfg": 0.58, "ref": "Kokoro_HI+IndicVoices"},
    {"id": "en_in_south", "label": "South Indian / Chennai-Bengaluru (TA/TE-EN)", "region": "South Asia", "lang": "ta", "route": "chatterbox_v3_crosslingual", "cfg": 0.62, "ref": "AI4Bharat_IndicVoices"},
    {"id": "en_in_west", "label": "West Indian / Mumbai (MR/GU-EN)", "region": "South Asia", "lang": "mr", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "AI4Bharat_IndicVoices"},
    {"id": "en_in_east", "label": "East Indian / Kolkata (BN-EN)", "region": "South Asia", "lang": "bn", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "AI4Bharat_IndicVoices"},
    {"id": "en_in_punjabi", "label": "Punjabi / Chandigarh (PA-EN)", "region": "South Asia", "lang": "pa", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "AI4Bharat_IndicVoices"},
    {"id": "en_in_kerala", "label": "Malayalam / Kerala (ML-EN)", "region": "South Asia", "lang": "hi", "route": "chatterbox_v3_crosslingual", "cfg": 0.62, "ref": "AI4Bharat_IndicVoices"},
    # East & Southeast Asia (8)
    {"id": "ko_en", "label": "Korean / Seoul (KO-EN)", "region": "East Asia", "lang": "ko", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_KO_CC0"},
    {"id": "ja_en", "label": "Japanese / Tokyo (JA-EN)", "region": "East Asia", "lang": "ja", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_JA+CommonVoice"},
    {"id": "zh_mandarin_en", "label": "Mandarin Chinese (ZH-EN)", "region": "East Asia", "lang": "zh", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_ZH+CommonVoice"},
    {"id": "zh_cantonese_en", "label": "Cantonese / HK (YUE-EN)", "region": "East Asia", "lang": "zh", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_YUE_CC0"},
    {"id": "th_en", "label": "Thai / Bangkok (TH-EN)", "region": "Southeast Asia", "lang": "th", "route": "chatterbox_v3_crosslingual", "cfg": 0.62, "ref": "CommonVoice_TH_CC0"},
    {"id": "vi_en", "label": "Vietnamese (VI-EN)", "region": "Southeast Asia", "lang": "vi", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_VI_CC0"},
    {"id": "fil_en", "label": "Filipino / Manila (TL-EN)", "region": "Southeast Asia", "lang": "ms", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "OpenSLR_SLR36_PH"},
    {"id": "id_ms_en", "label": "Indonesian / Malay / Singlish", "region": "Southeast Asia", "lang": "ms", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_ID_CC0"},
    # Europe (10)
    {"id": "fr_paris", "label": "French / Parisian", "region": "Europe", "lang": "fr", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_FR"},
    {"id": "fr_quebec", "label": "Quebecois French", "region": "North America", "lang": "fr", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_FR_CA"},
    {"id": "de_standard", "label": "German / Hochdeutsch", "region": "Europe", "lang": "de", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_DE_CC0"},
    {"id": "it_standard", "label": "Italian", "region": "Europe", "lang": "it", "route": "kokoro_blend", "cfg": 0.55, "ref": "Kokoro_IT"},
    {"id": "nl_dutch", "label": "Dutch", "region": "Europe", "lang": "nl", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_NL_CC0"},
    {"id": "sv_nordic", "label": "Swedish / Nordic", "region": "Europe", "lang": "sv", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_SV_CC0"},
    {"id": "no_nordic", "label": "Norwegian", "region": "Europe", "lang": "no", "route": "chatterbox_v3_crosslingual", "cfg": 0.55, "ref": "CommonVoice_NO_CC0"},
    {"id": "pl_slavic", "label": "Polish", "region": "Europe", "lang": "pl", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_PL_CC0"},
    {"id": "ru_slavic", "label": "Russian / Eastern Slavic", "region": "Europe", "lang": "ru", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_RU_CC0"},
    {"id": "el_greek", "label": "Greek / Mediterranean", "region": "Europe", "lang": "el", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_EL_CC0"},
    # Africa & Middle East (7)
    {"id": "en_za", "label": "South African English", "region": "Africa", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_ZA_CC0"},
    {"id": "en_ng", "label": "Nigerian / West African", "region": "Africa", "lang": "en", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "OpenSLR_SLR70_NG"},
    {"id": "sw_ke", "label": "Kenyan / East African", "region": "Africa", "lang": "sw", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_SW_CC0"},
    {"id": "ar_egypt", "label": "Egyptian Arabic", "region": "MENA", "lang": "ar", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_AR_CC0"},
    {"id": "ar_levant", "label": "Levantine Arabic", "region": "MENA", "lang": "ar", "route": "chatterbox_v3_crosslingual", "cfg": 0.60, "ref": "CommonVoice_AR_CC0"},
    {"id": "tr_turkish", "label": "Turkish / Anatolian", "region": "MENA", "lang": "tr", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_TR_CC0"},
    {"id": "he_israeli", "label": "Hebrew / Israeli", "region": "MENA", "lang": "he", "route": "chatterbox_v3_crosslingual", "cfg": 0.58, "ref": "CommonVoice_HE_CC0"},
)

ACCENT_BY_ID: Dict[str, Dict[str, Any]] = {a["id"]: a for a in REGIONAL_ACCENTS_48}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Real Kokoro-82M 54-Tensor Loader & PCA Basis ─────────────────────────
def load_kokoro_base_embeddings(
    voices_dir: Path = KOKORO_VOICES_DIR,
) -> Tuple[List[str], np.ndarray, bool]:
    """Load all Kokoro-82M .pt voice tensors and mean-pool each to a normalized 256-d vector."""
    if voices_dir.is_dir():
        pts = sorted(voices_dir.glob("*.pt"))
        if len(pts) >= 10:
            names: List[str] = []
            vecs: List[np.ndarray] = []
            for p in pts:
                t = torch.load(p, map_location="cpu", weights_only=True)
                arr = t.detach().float().numpy()
                vec = arr.reshape(-1, arr.shape[-1]).mean(axis=0).astype(np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    vec /= norm
                names.append(p.stem)
                vecs.append(vec)
            return names, np.asarray(vecs, dtype=np.float32), True

    # Deterministic synthetic fallback for offline CI only
    rng = np.random.default_rng(82)
    fallback_names = [f"syn_v{i:02d}" for i in range(24)]
    vecs_arr = rng.normal(0.0, 1.0, size=(len(fallback_names), 256)).astype(np.float32)
    vecs_arr /= np.linalg.norm(vecs_arr, axis=1, keepdims=True) + 1e-6
    return fallback_names, vecs_arr, False


def compute_pca_basis(vecs: np.ndarray, n_components: int = 5) -> Dict[str, Any]:
    """Compute top-5 PCA axes across Kokoro base voice embeddings for macro creator sliders."""
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_components, vt.shape[0])
    var = (s ** 2)
    evr = (var[:k] / max(1e-9, float(var.sum()))).tolist()
    return {
        "n_components": k,
        "sliders": [
            {"axis": i, "name": PCA_SLIDER_NAMES[i], "explained_variance_ratio": round(float(evr[i]), 4)}
            for i in range(k)
        ],
        "cumulative_explained_variance": round(float(sum(evr)), 4),
    }


def mix_voice_recipe(
    base_weights: Dict[str, float],
    *,
    accent_id: str = "en_us_general",
    accent_strength: float = 0.35,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    formant_shift_pct: float = 0.0,
    emotion: str = "neutral",
    exaggeration: float = 0.5,
    room_fx: str = "clean",
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and normalize a Creator Voice Mixer recipe."""
    if not base_weights or len(base_weights) < 1:
        raise ValueError("base_weights must contain at least 1 base Kokoro voice")
    clean_w = {str(k): max(0.0, float(v)) for k, v in base_weights.items() if float(v) > 0.0}
    total_w = sum(clean_w.values())
    if total_w <= 1e-6:
        raise ValueError("base_weights sum must be > 0")
    norm_w = {k: round(v / total_w, 4) for k, v in clean_w.items()}
    # Re-adjust largest key so sum == 1.0000 exactly
    max_k = max(norm_w, key=lambda k: norm_w[k])
    diff = round(1.0 - sum(norm_w.values()), 4)
    norm_w[max_k] = round(norm_w[max_k] + diff, 4)

    if accent_id not in ACCENT_BY_ID:
        raise ValueError(f"Unknown accent_id: {accent_id}")
    if emotion not in EMOTION_TAGS:
        raise ValueError(f"Unknown emotion: {emotion}")
    if room_fx not in ROOM_FX_PRESETS:
        raise ValueError(f"Unknown room_fx: {room_fx}")

    return {
        "label": label or f"mix_{'_'.join(sorted(norm_w.keys())[:2])}",
        "base_weights": norm_w,
        "accent_id": accent_id,
        "accent_route": ACCENT_BY_ID[accent_id]["route"],
        "accent_strength": round(float(np.clip(accent_strength, 0.0, 1.0)), 3),
        "speed": round(float(np.clip(speed, 0.75, 1.35)), 3),
        "pitch_semitones": round(float(np.clip(pitch_semitones, -5.0, 5.0)), 2),
        "formant_shift_pct": round(float(np.clip(formant_shift_pct, -15.0, 15.0)), 2),
        "emotion": emotion,
        "exaggeration": round(float(np.clip(exaggeration, 0.0, 1.0)), 3),
        "room_fx": room_fx,
    }


def synthesize_blended_style_tensor(
    recipe: Dict[str, Any],
    voices_dir: Path = KOKORO_VOICES_DIR,
) -> torch.Tensor:
    """Compute the exact blended Kokoro-82M style tensor (510, 1, 256) for live TTS synthesis."""
    weights: Dict[str, float] = recipe.get("base_weights") or {}
    if not weights:
        raise ValueError("Recipe missing base_weights")
    acc: Optional[torch.Tensor] = None
    total = 0.0
    for vname, w in weights.items():
        p = voices_dir / f"{vname}.pt"
        if not p.is_file():
            raise FileNotFoundError(f"Kokoro voice tensor not found: {p}")
        t = torch.load(p, map_location="cpu", weights_only=True).float()
        acc = (t * float(w)) if acc is None else (acc + t * float(w))
        total += float(w)
    assert acc is not None and total > 0.0
    return acc / total


def build_100_unique_voices(
    voices_dir: Path = KOKORO_VOICES_DIR,
    count: int = 100,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Generate 100 genuinely unique, cosine-separated procedural NPC voice presets.
    Enforces max_single_weight <= 0.65 so no preset clones a single base speaker."""
    names, vecs, real_kokoro = load_kokoro_base_embeddings(voices_dir)
    pca = compute_pca_basis(vecs, n_components=5)
    rng = np.random.default_rng(seed)

    # Greedy farthest-point sampling over 2,000 candidate 2-to-3 voice blends
    n_base = len(names)
    candidates_recipes: List[Dict[str, Any]] = []
    candidates_vecs: List[np.ndarray] = []

    archetypes = [
        ("warm_guide", "warm", 0.96, 0.0, 0.0, "warm_hearth"),
        ("stoic_warden", "solemn", 0.92, -1.8, -5.0, "clean"),
        ("nimble_scout", "cheerful", 1.08, 1.5, 4.0, "clean"),
        ("cyber_fixer", "neutral", 1.04, -0.8, -2.0, "cyber_radio_comms"),
        ("ancient_sage", "solemn", 0.86, -2.5, -8.0, "catacombs_reverb"),
        ("race_chief", "urgent", 1.12, -0.5, 0.0, "helmet_visor"),
        ("mystic_oracle", "whisper", 0.90, 0.8, 3.0, "spirit_echo"),
        ("arena_herald", "excited", 1.06, -1.2, -3.0, "clean"),
    ]

    for c_i in range(max(count * 18, 1800)):
        k = 2 if (c_i % 3 == 0) else 3
        chosen = rng.choice(n_base, size=min(k, n_base), replace=False)
        if len(chosen) == 2:
            w0 = float(rng.uniform(0.38, 0.62))
            raw = np.array([w0, 1.0 - w0], dtype=np.float64)
        else:
            raw = rng.dirichlet(np.ones(len(chosen)) * 3.5)
            # Enforce max_single_weight <= 0.62 while preserving sum == 1.0
            for _ in range(4):
                excess = np.maximum(0.0, raw - 0.60)
                if excess.sum() <= 1e-9:
                    break
                raw = np.minimum(raw, 0.60)
                under = raw < 0.58
                if under.any():
                    raw[under] += excess.sum() / float(under.sum())
            raw = raw / raw.sum()
        w_map = {names[int(idx)]: float(w) for idx, w in zip(chosen, raw)}

        blended = np.zeros(vecs.shape[1], dtype=np.float32)
        for idx, w in zip(chosen, raw):
            blended += vecs[int(idx)] * float(w)
        blended /= float(np.linalg.norm(blended)) + 1e-6

        arch_name, emo, spd, pit, fmt, fx = archetypes[c_i % len(archetypes)]
        acc = REGIONAL_ACCENTS_48[c_i % len(REGIONAL_ACCENTS_48)]
        rec = mix_voice_recipe(
            w_map,
            accent_id=acc["id"],
            accent_strength=float(rng.uniform(0.20, 0.65)),
            speed=spd + float(rng.uniform(-0.06, 0.06)),
            pitch_semitones=pit + float(rng.uniform(-0.9, 0.9)),
            formant_shift_pct=fmt + float(rng.uniform(-3.0, 3.0)),
            emotion=emo,
            exaggeration=float(rng.uniform(0.35, 0.72)),
            room_fx=fx,
            label=f"{arch_name}_{acc['id']}",
        )
        candidates_recipes.append(rec)
        candidates_vecs.append(blended)

    cand_mat = np.asarray(candidates_vecs, dtype=np.float32)
    selected_idx: List[int] = [0]
    min_dists = 1.0 - (cand_mat @ cand_mat[0])

    for _ in range(1, count):
        best_i = int(np.argmax(min_dists))
        selected_idx.append(best_i)
        d_new = 1.0 - (cand_mat @ cand_mat[best_i])
        min_dists = np.minimum(min_dists, d_new)
        min_dists[best_i] = -1.0

    sel_mat = cand_mat[selected_idx]
    cos_sim = sel_mat @ sel_mat.T
    iu = np.triu_indices(len(selected_idx), k=1)
    pair_dists = 1.0 - cos_sim[iu]

    voices: List[Dict[str, Any]] = []
    for rank, idx in enumerate(selected_idx, start=1):
        rec = dict(candidates_recipes[idx])
        rec["voice_id"] = f"cw_voice_{rank:03d}"
        voices.append(rec)

    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "real_kokoro_tensors_used": real_kokoro,
        "base_kokoro_voice_count": len(names),
        "unique_blended_voices_count": len(voices),
        "pairwise_cosine_distance_min": round(float(pair_dists.min()), 4),
        "pairwise_cosine_distance_mean": round(float(pair_dists.mean()), 4),
        "max_single_base_weight": round(max(max(v["base_weights"].values()) for v in voices), 4),
        "pca_sliders": pca,
        "native_languages_count": len(NATIVE_LANGUAGES_30),
        "regional_accents_count": len(REGIONAL_ACCENTS_48),
        "room_fx_presets": list(ROOM_FX_PRESETS),
        "emotion_tags": list(EMOTION_TAGS),
        "native_languages": list(NATIVE_LANGUAGES_30),
        "regional_accents": list(REGIONAL_ACCENTS_48),
        "voices": voices,
    }


def assign_unique_world_voices(
    world_id: str,
    npc_ids: Sequence[str],
    atlas: Dict[str, Any],
) -> Dict[str, str]:
    """Deterministically assign distinct voice_ids to every NPC in a world (0 duplicates)."""
    voices = atlas.get("voices") or []
    if len(npc_ids) > len(voices):
        raise ValueError(f"Requested {len(npc_ids)} unique voices but atlas has {len(voices)}")
    seed_int = int(hashlib.sha256(world_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)
    perm = rng.permutation(len(voices))
    return {str(npc): str(voices[int(perm[i])]["voice_id"]) for i, npc in enumerate(npc_ids)}


def export_voice_atlas(
    out_dir: str | Path = DEFAULT_VOICE_OUT_DIR,
    voices_dir: Path = KOKORO_VOICES_DIR,
) -> Path:
    """Build and atomically write voice_accent_atlas_v1.json."""
    out_p = Path(out_dir)
    assert_safe_target(out_p, "voice_out_dir")
    out_p.mkdir(parents=True, exist_ok=True)
    atlas = build_100_unique_voices(voices_dir=voices_dir)
    target = out_p / "voice_accent_atlas_v1.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def _self_test() -> bool:
    print("[self-test] Running CereWorld 100-Voice / 48-Accent / 30-Language Atlas tests...")
    t0 = time.perf_counter()
    atlas = build_100_unique_voices()
    assert atlas["unique_blended_voices_count"] == 100
    assert atlas["native_languages_count"] == 30
    assert atlas["regional_accents_count"] == 48
    assert atlas["max_single_base_weight"] <= 0.66
    assert atlas["pairwise_cosine_distance_mean"] > 0.15

    # Verify requested accents are all present
    for req in ("ko_en", "th_en", "es_mx", "es_cl", "en_in_north", "en_in_south", "en_in_west", "en_in_east", "en_in_punjabi"):
        assert req in ACCENT_BY_ID, f"Missing required accent {req}"

    # Verify real Kokoro-82M style tensor blending if NAS mounted
    if atlas["real_kokoro_tensors_used"]:
        blended_t = synthesize_blended_style_tensor(atlas["voices"][0])
        assert blended_t.ndim == 3 and blended_t.shape[-1] == 256, f"Unexpected Kokoro tensor shape: {blended_t.shape}"

    # Verify Creator Voice Mixer + World NPC Uniqueness Guard
    custom = mix_voice_recipe(
        {"af_bella": 0.45, "bm_george": 0.35, "hf_alpha": 0.20},
        accent_id="es_cl", accent_strength=0.45, speed=1.05, pitch_semitones=-1.0,
        formant_shift_pct=-4.0, emotion="urgent", exaggeration=0.65, room_fx="cyber_radio_comms",
    )
    assert abs(sum(custom["base_weights"].values()) - 1.0) < 1e-3

    assigned = assign_unique_world_voices("aethergate_frontier", [f"npc_{i}" for i in range(30)], atlas)
    assert len(set(assigned.values())) == 30

    with tempfile.TemporaryDirectory(prefix="cw_voice_st_") as td:
        p = export_voice_atlas(out_dir=td)
        assert p.is_file() and p.stat().st_size > 10000

    print(
        f"[self-test] PASS (100 voices, 48 accents, 30 langs, real_kokoro={atlas['real_kokoro_tensors_used']}, "
        f"mean_cos_dist={atlas['pairwise_cosine_distance_mean']:.4f}, {time.perf_counter()-t0:.2f}s)."
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Build and export voice_accent_atlas_v1.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_VOICE_OUT_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if _self_test() else 1)

    if args.build:
        out_path = export_voice_atlas(out_dir=args.out_dir)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        summary = {k: v for k, v in data.items() if k not in ("voices", "native_languages", "regional_accents")}
        summary["atlas_path"] = str(out_path)
        print(json.dumps(summary, indent=2))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
