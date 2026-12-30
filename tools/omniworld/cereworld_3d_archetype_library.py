#!/usr/bin/env python3
"""CereWorld Modular 3D Archetype Library + Live PBR Color/Material/VFX Tinting Engine.

Generates `/v1/media/vendor/cereworld_archetypes.js`, a lightweight, zero-dependency
Three.js ES module (~28 KB) that gives ALL 1,824 items in `cereworld_theme_catalog.py`
(plus creator-minted custom items!) genuinely distinct 3D silhouettes, PBR materials,
emissive rarity VFX, and crisp SVG catalog thumbnails:
  - 12 distinct 3D Weapon/Tool silhouettes (sword, greatsword, katana, plasma blade,
    axe, staff, bow, dagger/gauntlet, hammer/wrench, polearm, shield, rail pistol, tome)
  - 9 distinct 3D Vehicle/Mount silhouettes (GT coupe, superbike/hoverbike, rally truck/APC,
    open-wheel formula, warhorse/wolf mount, arcane skiff/VTOL spinner, cedar skiff/galleon,
    carriage/palanquin, bipedal recon mech) — all grounded flush at y=0.0 & click-drivable!
  - 14 distinct 3D World Prop silhouettes (Torii gate/start gantry/laser arch/Gothic arch,
    pagoda/timing/cyber/watchtower, teahouse/pit garage/hab pod/lodge, stone/LED/neon lamp,
    treasure/tool/tansu/loot chest, anvil/workbench, banner/holo billboard, fountain, obelisk,
    market/ramen/vending stall, barrel/tire stack, statue/podium/bonsai, cauldron/med-bay, crystal)
  - Live 3D Outfit tinting + shoulder crest / rarity aura overlay on the playable hero!
  - Crisp theme-colored SVG preview icons for every category & sub-type in the catalog UI.

Strictly CPU/GPU-0 browser rendering. Hard-refuses GPU-1 tokens.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.3d_archetype_library.v1"
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)


CLAYMATION_STOPMOTION_STYLE_PRESET: dict[str, Any] = {
    "style_id": "claymation_stopmotion",
    "fps_stepped": 12,
    "roughness": 0.82,
    "metalness": 0.0,
    "clearcoat": 0.08,
    "clearcoat_roughness": 0.65,
    "handmade_jitter_amp": 0.012,
    "fingerprint_whorl_freq": 95.0,
    "subsurface_edge_warmth": 0.18,
    "lighting_preset": "studio_miniature_warm",
    "backdrop_hex": "#f3c871",
    "tilt_shift_macro_blur": 0.35,
}


def render_archetypes_module_js() -> str:
    """Return the self-contained ES module JS for modular 3D archetypes & live PBR tinting."""
    return r"""// CereWorld Modular 3D Archetype Library + Live PBR Color/Material/VFX Engine
import * as THREE from 'three';

function parseHex(hex, fallback) {
  try {
    if (typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex.trim())) {
      return new THREE.Color(hex.trim());
    }
  } catch (_) {}
  return new THREE.Color(fallback || 0x2dd4bf);
}

export function makeArchetypeMaterials(spec) {
  const s = spec || {};
  const primary = parseHex(s.primary_hex, '#2dd4bf');
  const accent = parseHex(s.accent_hex, '#fde047');
  const style = String(s.material_style || '').toLowerCase();
  const rarity = String(s.rarity || 'common').toLowerCase();

  let rough = 0.46, metal = 0.28, clearcoat = 0.15, emissiveInt = 0.0;
  if (style.includes('lacquer') || style.includes('gloss') || style.includes('pearl') || style.includes('livery') || style.includes('clearcoat')) {
    rough = 0.20; metal = 0.48; clearcoat = 0.85;
  } else if (style.includes('chrome') || style.includes('silver') || style.includes('gold') || style.includes('brass') || style.includes('mithril') || style.includes('steel')) {
    rough = 0.18; metal = 0.90; clearcoat = 0.35;
  } else if (style.includes('carbon') || style.includes('stealth') || style.includes('matte') || style.includes('oak') || style.includes('cedar')) {
    rough = 0.72; metal = 0.12; clearcoat = 0.0;
  } else if (style.includes('crystal') || style.includes('holo') || style.includes('hardlight') || style.includes('zero_point') || style.includes('astral')) {
    rough = 0.14; metal = 0.25; clearcoat = 0.95; emissiveInt = 0.55;
  } else if (style.includes('volcanic') || style.includes('reactor') || style.includes('scale')) {
    rough = 0.36; metal = 0.62; emissiveInt = 0.22;
  } else if (style.includes('clay') || style.includes('stopmotion') || style.includes('plasticine')) {
    rough = 0.82; metal = 0.0; clearcoat = 0.08;
  }

  const rarityGlow = rarity === 'legendary' ? 0.55 : (rarity === 'epic' ? 0.32 : (rarity === 'rare' ? 0.16 : 0.0));
  const isClay = style.includes('clay') || style.includes('stopmotion') || style.includes('plasticine');
  const primaryMat = new THREE.MeshPhysicalMaterial({
    color: primary,
    roughness: rough,
    metalness: metal,
    clearcoat,
    clearcoatRoughness: isClay ? 0.65 : Math.max(0.06, rough * 0.4),
    emissive: emissiveInt > 0 ? primary : new THREE.Color(0x000000),
    emissiveIntensity: emissiveInt,
    ...(isClay ? { sheen: 0.25, sheenRoughness: 0.85 } : {}),
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: accent,
    roughness: 0.24,
    metalness: 0.78,
    emissive: accent,
    emissiveIntensity: Math.max(0.18, rarityGlow),
  });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x191d26, roughness: 0.78, metalness: 0.18 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x15161a, roughness: 0.92, metalness: 0.02 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xd8dee6, roughness: 0.18, metalness: 0.92 });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x0a1322, roughness: 0.08, metalness: 0.82, clearcoat: 1.0, clearcoatRoughness: 0.05 });
  const woodMat = new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.80, metalness: 0.05 });
  const glowMat = new THREE.MeshStandardMaterial({
    color: accent,
    emissive: accent,
    emissiveIntensity: Math.max(0.85, 0.7 + rarityGlow * 1.4),
    roughness: 0.14,
    metalness: 0.15,
  });

  return { primaryMat, accentMat, darkMat, tireMat, rimMat, glassMat, woodMat, glowMat, primary, accent, rarityGlow };
}

export function getClaymationStylePreset() {
  return {
    style_id: 'claymation_stopmotion',
    fps_stepped: 12,
    roughness: 0.82,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoat_roughness: 0.65,
    handmade_jitter_amp: 0.012,
    fingerprint_whorl_freq: 95.0,
    subsurface_edge_warmth: 0.18,
    lighting_preset: 'studio_miniature_warm',
    backdrop_hex: '#f3c871',
    tilt_shift_macro_blur: 0.35,
  };
}

export function stepClaymationClock(tSeconds, fps = 12) {
  return Math.floor(Math.max(0, Number(tSeconds) || 0) * fps) / fps;
}

export function applyClaymationSquash(obj, amount = 0) {
  if (!obj || !obj.scale) return obj;
  const sy = Math.max(0.55, Math.min(1.65, 1 + amount));
  const sxz = 1 / Math.sqrt(sy);
  obj.scale.set(sxz, sy, sxz);
  return obj;
}

function groundGroup(g) {
  g.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(g);
  if (isFinite(box.min.y)) {
    g.position.y -= box.min.y;
  }
  g.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return g;
}

// ---------------------------------------------------------------------------
// 1. 12 Distinct 3D Weapon & Tool Silhouettes
// ---------------------------------------------------------------------------
export function buildWeaponArchetype3D(spec) {
  const s = spec || {};
  const m = makeArchetypeMaterials(s);
  const g = new THREE.Group();
  const sub = String(s.sub_type || '').toLowerCase();
  const meshKey = String(s.archetype_mesh || '').toLowerCase();
  const theme = String(s.theme || 'high_fantasy').toLowerCase();

  const hilt = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.24, 10), m.darkMat);
  const pommel = new THREE.Mesh(new THREE.OctahedronGeometry(0.032, 0), m.accentMat);
  pommel.position.y = -0.13;

  if (meshKey.includes('katana') || meshKey.includes('odachi') || meshKey.includes('waki')) {
    // Curved Japanese Katana / Odachi with round tsuba guard
    const len = meshKey.includes('odachi') ? 1.18 : (meshKey.includes('waki') ? 0.64 : 0.96);
    const tsuba = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.016, 16), m.accentMat);
    tsuba.position.y = 0.12;
    const shape = new THREE.Shape();
    shape.moveTo(-0.016, 0); shape.lineTo(0.018, 0);
    shape.quadraticCurveTo(0.055, len * 0.55, 0.012, len);
    shape.lineTo(-0.012, len * 0.94);
    shape.quadraticCurveTo(0.022, len * 0.52, -0.016, 0);
    const bGeo = new THREE.ExtrudeGeometry(shape, { depth: 0.010, bevelEnabled: true, bevelThickness: 0.004, bevelSize: 0.003, bevelSegments: 2 });
    bGeo.translate(0, 0, -0.005);
    const blade = new THREE.Mesh(bGeo, m.primaryMat);
    blade.position.y = 0.13;
    g.add(hilt, pommel, tsuba, blade);
  } else if (meshKey.includes('plasma') || meshKey.includes('ion') || theme === 'cyberpunk_scifi' && sub === 'sword') {
    // Cyberpunk glowing plasma energy blade + machined emitter hilt
    const emitter = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.14, 0.07), m.darkMat);
    emitter.position.y = 0.14;
    const core = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.96, 0.014), m.glowMat);
    core.position.y = 0.68;
    const edge = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.92, 0.008), m.primaryMat);
    edge.position.y = 0.66;
    g.add(hilt, emitter, edge, core);
  } else if (sub === 'axe' || meshKey.includes('axe')) {
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 1.05, 10), m.woodMat);
    shaft.position.y = 0.42;
    const headShape = new THREE.Shape();
    headShape.moveTo(0, -0.14); headShape.quadraticCurveTo(0.24, -0.22, 0.28, 0);
    headShape.quadraticCurveTo(0.24, 0.22, 0, 0.14); headShape.closePath();
    const hGeo = new THREE.ExtrudeGeometry(headShape, { depth: 0.032, bevelEnabled: true, bevelThickness: 0.008, bevelSize: 0.006, bevelSegments: 2 });
    hGeo.translate(0, 0, -0.016);
    const headR = new THREE.Mesh(hGeo, m.primaryMat); headR.position.set(0.02, 0.82, 0);
    const headL = headR.clone(); headL.rotation.y = Math.PI; headL.position.x = -0.02;
    const collar = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.18, 0.06), m.accentMat); collar.position.y = 0.82;
    g.add(shaft, collar, headR, headL);
  } else if (sub === 'staff' || meshKey.includes('staff')) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.025, 1.38, 10), m.woodMat);
    pole.position.y = 0.56;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.018, 10, 24), m.accentMat);
    ring.position.y = 1.32;
    const orb = new THREE.Mesh(new THREE.OctahedronGeometry(0.075, 1), m.glowMat);
    orb.position.y = 1.32;
    g.add(pole, ring, orb);
  } else if (sub === 'bow' || meshKey.includes('bow')) {
    const arc = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.022, 10, 28, Math.PI * 1.12), m.primaryMat);
    arc.rotation.z = -Math.PI * 0.56;
    arc.position.set(-0.22, 0.52, 0);
    const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.18, 8), m.accentMat);
    grip.position.set(0.32, 0.52, 0);
    const str = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 1.04, 6), m.glowMat);
    str.position.set(-0.28, 0.52, 0);
    g.add(arc, grip, str);
  } else if (sub === 'shield' || meshKey.includes('shield')) {
    const sh = new THREE.Shape();
    sh.moveTo(0, -0.44); sh.lineTo(0.28, -0.10); sh.lineTo(0.30, 0.34);
    sh.lineTo(0, 0.40); sh.lineTo(-0.30, 0.34); sh.lineTo(-0.28, -0.10); sh.closePath();
    const sGeo = new THREE.ExtrudeGeometry(sh, { depth: 0.045, bevelEnabled: true, bevelThickness: 0.012, bevelSize: 0.010, bevelSegments: 2 });
    const body = new THREE.Mesh(sGeo, m.primaryMat);
    body.position.set(0, 0.12, 0);
    const emblem = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), m.accentMat);
    emblem.scale.set(1, 1.3, 0.4); emblem.position.set(0, 0.18, 0.06);
    g.add(body, emblem);
  } else if (sub === 'ranged' || meshKey.includes('gun') || sub === 'gadget') {
    const rec = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.13, 0.52), m.primaryMat);
    rec.position.set(0, 0.14, 0.18);
    const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.44, 10), m.darkMat);
    barrel.rotation.x = Math.PI / 2; barrel.position.set(0, 0.16, 0.46);
    const coil = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.04, 0.28), m.glowMat);
    coil.position.set(0, 0.18, 0.34);
    const handle = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.18, 0.09), m.darkMat);
    handle.rotation.x = 0.25; handle.position.set(0, 0.02, 0.0);
    g.add(rec, barrel, coil, handle);
  } else if (sub === 'mace' || sub === 'tool' || meshKey.includes('wrench') || meshKey.includes('hammer')) {
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.024, 0.88, 10), m.darkMat);
    shaft.position.y = 0.34;
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.16, 0.16), m.primaryMat);
    head.position.y = 0.78;
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.10, 0.18, 0.18), m.accentMat);
    band.position.y = 0.78;
    g.add(shaft, head, band);
  } else if (sub === 'polearm' || meshKey.includes('halberd') || meshKey.includes('nagi')) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.020, 0.022, 1.48, 10), m.woodMat);
    pole.position.y = 0.62;
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.34, 6), m.primaryMat);
    tip.position.y = 1.48;
    const hook = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.16, 0.022), m.accentMat);
    hook.position.set(0.09, 1.28, 0);
    g.add(pole, tip, hook);
  } else if (sub === 'focus' || sub === 'emblem' || meshKey.includes('tome') || meshKey.includes('trophy')) {
    const book = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.34, 0.08), m.primaryMat);
    book.position.y = 0.20;
    const clasp = new THREE.Mesh(new THREE.OctahedronGeometry(0.07, 0), m.glowMat);
    clasp.position.set(0, 0.20, 0.06);
    g.add(book, clasp);
  } else {
    // Classic beveled Fantasy Longsword / Greatsword / Dagger
    const isDagger = sub === 'dagger';
    const len = isDagger ? 0.52 : (String(s.name || '').toLowerCase().includes('great') ? 1.08 : 0.88);
    const guard = new THREE.Mesh(new THREE.BoxGeometry(isDagger ? 0.15 : 0.26, 0.042, 0.052), m.accentMat);
    guard.position.y = 0.115;
    const shape = new THREE.Shape();
    shape.moveTo(-0.042, 0); shape.lineTo(0.042, 0); shape.lineTo(0.028, len * 0.78);
    shape.lineTo(0, len); shape.lineTo(-0.028, len * 0.78); shape.closePath();
    const bGeo = new THREE.ExtrudeGeometry(shape, { depth: 0.015, bevelEnabled: true, bevelThickness: 0.006, bevelSize: 0.005, bevelSegments: 2 });
    bGeo.translate(0, 0, -0.0075);
    const blade = new THREE.Mesh(bGeo, m.primaryMat);
    blade.position.y = 0.13;
    const fuller = new THREE.Mesh(new THREE.BoxGeometry(0.012, len * 0.68, 0.028), m.glowMat);
    fuller.position.y = 0.13 + len * 0.36;
    g.add(hilt, pommel, guard, blade, fuller);
  }
  g.userData.itemSpec = s;
  return g;
}

// ---------------------------------------------------------------------------
// 2. 9 Distinct 3D Vehicle & Mount Silhouettes (All Grounded y=0, Click-Drivable!)
// ---------------------------------------------------------------------------
function addWheel(g, x, y, z, r, w, tireMat, rimMat) {
  const t = new THREE.Mesh(new THREE.CylinderGeometry(r, r, w, 24), tireMat);
  t.rotation.z = Math.PI / 2;
  t.position.set(x, y, z);
  const rim = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.64, r * 0.64, w + 0.014, 16), rimMat);
  rim.rotation.z = Math.PI / 2;
  rim.position.set(x, y, z);
  g.add(t, rim);
}

export function buildVehicleArchetype3D(spec) {
  const s = spec || {};
  const m = makeArchetypeMaterials(s);
  const g = new THREE.Group();
  const sub = String(s.sub_type || '').toLowerCase();
  const meshKey = String(s.archetype_mesh || '').toLowerCase();

  if (sub === 'mount' || meshKey.includes('horse') || meshKey.includes('wolf') || meshKey.includes('fox')) {
    // Sculpted Armored Fantasy Warhorse / Dire Wolf / Spirit Fox Mount
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.42, 1.15, 8, 16), m.primaryMat);
    torso.rotation.x = Math.PI / 2; torso.position.set(0, 1.18, 0);
    const chest = new THREE.Mesh(new THREE.SphereGeometry(0.44, 14, 12), m.accentMat);
    chest.position.set(0, 1.24, 0.56);
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.28, 0.72, 12), m.primaryMat);
    neck.rotation.x = 0.42; neck.position.set(0, 1.60, 0.76);
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.30, 0.54), m.primaryMat);
    head.rotation.x = 0.22; head.position.set(0, 1.88, 1.02);
    const crest = new THREE.Mesh(new THREE.BoxGeometry(0.10, 0.14, 0.36), m.glowMat);
    crest.position.set(0, 2.04, 0.96);
    const saddle = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.18, 0.68), m.accentMat);
    saddle.position.set(0, 1.56, -0.05);
    g.add(torso, chest, neck, head, crest, saddle);
    for (const [lx, lz] of [[-0.28, 0.52], [0.28, 0.52], [-0.28, -0.56], [0.28, -0.56]]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.068, 1.02, 10), m.darkMat);
      leg.position.set(lx, 0.51, lz);
      g.add(leg);
    }
  } else if (sub === 'moto' || meshKey.includes('bike')) {
    const isHover = meshKey.includes('hover');
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.46, 1.95), m.primaryMat);
    body.position.set(0, 0.66, 0);
    const cowl = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.85, 10), m.primaryMat);
    cowl.rotation.x = Math.PI / 2; cowl.position.set(0, 0.78, 0.95);
    const screen = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.28, 0.48), m.glassMat);
    screen.rotation.x = -0.45; screen.position.set(0, 0.98, 0.56);
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.82, 8), m.rimMat);
    bar.rotation.z = Math.PI / 2; bar.position.set(0, 1.02, 0.46);
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.08, 1.65), m.glowMat);
    stripe.position.set(0, 0.66, 0);
    g.add(body, cowl, screen, bar, stripe);
    if (isHover) {
      for (const hz of [-0.78, 0.78]) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.07, 10, 24), m.glowMat);
        ring.rotation.x = Math.PI / 2; ring.position.set(0, 0.28, hz);
        g.add(ring);
      }
    } else {
      addWheel(g, 0, 0.36, 0.86, 0.36, 0.18, m.tireMat, m.rimMat);
      addWheel(g, 0, 0.36, -0.82, 0.36, 0.24, m.tireMat, m.rimMat);
    }
  } else if (sub === 'boat' || meshKey.includes('boat') || meshKey.includes('skiff') && !meshKey.includes('aether')) {
    const hull = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.46, 3.85), m.primaryMat);
    hull.position.set(0, 0.30, 0);
    const bow = new THREE.Mesh(new THREE.ConeGeometry(0.92, 1.25, 4), m.primaryMat);
    bow.rotation.x = Math.PI / 2; bow.rotation.y = Math.PI / 4; bow.position.set(0, 0.32, 2.35);
    const deck = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.10, 3.45), m.woodMat);
    deck.position.set(0, 0.52, 0);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.07, 2.4, 8), m.woodMat);
    mast.position.set(0, 1.72, 0.25);
    const sail = new THREE.Mesh(new THREE.BoxGeometry(1.45, 1.55, 0.04), m.accentMat);
    sail.position.set(0, 1.95, 0.32);
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.14, 10, 10), m.glowMat);
    lamp.position.set(0, 0.88, 2.55);
    g.add(hull, bow, deck, mast, sail, lamp);
  } else if (sub === 'flying' || sub === 'airship' || meshKey.includes('skiff') || meshKey.includes('spinner') || meshKey.includes('glider')) {
    const hull = new THREE.Mesh(new THREE.CylinderGeometry(0.52, 0.72, 3.4, 12), m.primaryMat);
    hull.rotation.x = Math.PI / 2; hull.position.set(0, 0.88, 0);
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.58, 16, 12), m.glassMat);
    canopy.scale.set(1.0, 0.65, 1.65); canopy.position.set(0, 1.26, 0.15);
    const wing = new THREE.Mesh(new THREE.BoxGeometry(3.85, 0.08, 1.05), m.accentMat);
    wing.position.set(0, 0.88, -0.15);
    const core = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.06, 10, 24), m.glowMat);
    core.rotation.x = Math.PI / 2; core.position.set(0, 0.36, 0);
    g.add(hull, canopy, wing, core);
  } else if (sub === 'mech' || meshKey.includes('mech')) {
    const pod = new THREE.Mesh(new THREE.BoxGeometry(1.35, 1.15, 1.25), m.primaryMat);
    pod.position.set(0, 2.05, 0);
    const visor = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.36, 0.22), m.glowMat);
    visor.position.set(0, 2.18, 0.62);
    const cannonL = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 1.15, 10), m.darkMat);
    cannonL.rotation.x = Math.PI / 2; cannonL.position.set(-0.82, 2.15, 0.35);
    const cannonR = cannonL.clone(); cannonR.position.x = 0.82;
    g.add(pod, visor, cannonL, cannonR);
    for (const sx of [-0.48, 0.48]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.32, 1.48, 0.38), m.accentMat);
      leg.position.set(sx, 0.82, 0);
      const foot = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.18, 0.72), m.darkMat);
      foot.position.set(sx, 0.09, 0.12);
      g.add(leg, foot);
    }
  } else if (sub === 'wagon' || meshKey.includes('carriage') || meshKey.includes('rickshaw')) {
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.65, 1.35, 2.25), m.primaryMat);
    cabin.position.set(0, 1.25, 0);
    const roof = new THREE.Mesh(new THREE.CylinderGeometry(0.88, 1.02, 2.38, 8), m.accentMat);
    roof.rotation.x = Math.PI / 2; roof.scale.set(1.0, 0.38, 1.0); roof.position.set(0, 2.05, 0);
    const win = new THREE.Mesh(new THREE.BoxGeometry(1.70, 0.52, 0.95), m.glassMat);
    win.position.set(0, 1.38, 0);
    g.add(cabin, roof, win);
    for (const [wx, wz] of [[-0.92, 0.88], [0.92, 0.88], [-0.92, -0.88], [0.92, -0.88]]) {
      addWheel(g, wx, 0.52, wz, 0.52, 0.12, m.woodMat, m.accentMat);
    }
  } else if (sub === 'offroad' || sub === 'suv' || sub === 'truck' || meshKey.includes('apc')) {
    const body = new THREE.Mesh(new THREE.BoxGeometry(2.05, 0.76, 4.35), m.primaryMat);
    body.position.set(0, 0.86, 0);
    const cab = new THREE.Mesh(new THREE.BoxGeometry(1.82, 0.68, 2.05), m.primaryMat);
    cab.position.set(0, 1.54, -0.15);
    const glass = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.48, 1.85), m.glassMat);
    glass.position.set(0, 1.56, -0.10);
    const lightbar = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.10, 0.14), m.glowMat);
    lightbar.position.set(0, 1.94, 0.72);
    g.add(body, cab, glass, lightbar);
    for (const [wx, wz] of [[-1.02, 1.42], [1.02, 1.42], [-1.02, -1.36], [1.02, -1.36]]) {
      addWheel(g, wx, 0.48, wz, 0.48, 0.36, m.tireMat, m.rimMat);
    }
  } else if (sub === 'formula' || meshKey.includes('formula')) {
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.42, 3.85, 8), m.primaryMat);
    nose.rotation.x = Math.PI / 2; nose.scale.set(1.25, 0.55, 1.0); nose.position.set(0, 0.44, 0.25);
    const fw = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.06, 0.42), m.accentMat); fw.position.set(0, 0.22, 1.98);
    const rw = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.06, 0.44), m.accentMat); rw.position.set(0, 0.88, -1.78);
    const halo = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.04, 8, 18, Math.PI), m.darkMat);
    halo.rotation.x = Math.PI / 2; halo.position.set(0, 0.78, 0.05);
    g.add(nose, fw, rw, halo);
    for (const [wx, wz] of [[-0.92, 1.38], [0.92, 1.38], [-0.96, -1.35], [0.96, -1.35]]) {
      addWheel(g, wx, 0.36, wz, 0.36, 0.34, m.tireMat, m.rimMat);
    }
  } else {
    // Sleek Clearcoat Sports GT Coupe / Muscle / Drift / Roadster tinted in item's exact primary_hex & accent_hex!
    const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.52, 4.18), m.primaryMat);
    chassis.position.set(0, 0.48, 0);
    const hood = new THREE.Mesh(new THREE.BoxGeometry(1.72, 0.24, 1.55), m.primaryMat);
    hood.rotation.x = 0.08; hood.position.set(0, 0.72, 1.12);
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.025, 4.12), m.accentMat);
    stripe.position.set(0, 0.76, 0);
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.84, 20, 14), m.glassMat);
    canopy.scale.set(0.95, 0.56, 1.35); canopy.position.set(0, 0.86, -0.12);
    const wing = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.05, 0.30), m.darkMat);
    wing.position.set(0, 1.02, -1.94);
    const headL = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.08, 0.12), m.glowMat); headL.position.set(-0.62, 0.56, 2.08);
    const headR = headL.clone(); headR.position.x = 0.62;
    const tail = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.07, 0.08), new THREE.MeshStandardMaterial({ color: 0xff2233, emissive: 0xff1122, emissiveIntensity: 1.8 }));
    tail.position.set(0, 0.62, -2.09);
    g.add(chassis, hood, stripe, canopy, wing, headL, headR, tail);
    for (const [wx, wz] of [[-0.90, 1.30], [0.90, 1.30], [-0.92, -1.26], [0.92, -1.26]]) {
      addWheel(g, wx, 0.35, wz, 0.35, 0.28, m.tireMat, m.rimMat);
    }
  }
  g.userData.itemSpec = s;
  return groundGroup(g);
}

// ---------------------------------------------------------------------------
// 3. 14 Distinct 3D World Prop Silhouettes (Theme-Aware & Grounded y=0!)
// ---------------------------------------------------------------------------
export function buildPropArchetype3D(spec) {
  const s = spec || {};
  const m = makeArchetypeMaterials(s);
  const g = new THREE.Group();
  const mk = String(s.archetype_mesh || '').toLowerCase();
  const theme = String(s.theme || 'high_fantasy').toLowerCase();

  if (mk === 'arch') {
    // Torii Gate (Zen) / Start Gantry (Racing) / Laser Arch (Cyber) / Gothic Arch (Fantasy)
    for (const sx of [-1.85, 1.85]) {
      const col = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.24, 3.8, 12), m.primaryMat);
      col.position.set(sx, 1.9, 0);
      g.add(col);
    }
    const topBeam = new THREE.Mesh(new THREE.BoxGeometry(4.85, 0.28, 0.42), m.primaryMat);
    topBeam.position.set(0, 3.85, 0);
    const subBeam = new THREE.Mesh(new THREE.BoxGeometry(4.15, 0.18, 0.26), m.accentMat);
    subBeam.position.set(0, 3.25, 0);
    g.add(topBeam, subBeam);
    if (theme === 'cyberpunk_scifi' || theme === 'modern_racing') {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.14, 0.46), m.glowMat);
      strip.position.set(0, 3.85, 0);
      g.add(strip);
    }
  } else if (mk === 'tower') {
    const base = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.38, 4.4, 12), m.primaryMat);
    base.position.y = 2.2;
    const tier = new THREE.Mesh(new THREE.ConeGeometry(1.75, 1.85, theme === 'zen_historical' ? 4 : 12), m.accentMat);
    tier.position.y = 5.2;
    const beacon = new THREE.Mesh(new THREE.OctahedronGeometry(0.32, 0), m.glowMat);
    beacon.position.y = 6.35;
    g.add(base, tier, beacon);
  } else if (mk === 'house') {
    const walls = new THREE.Mesh(new THREE.BoxGeometry(3.8, 2.5, 3.2), m.primaryMat);
    walls.position.y = 1.25;
    const roof = new THREE.Mesh(
      theme === 'modern_racing' || theme === 'cyberpunk_scifi'
        ? new THREE.BoxGeometry(4.1, 0.28, 3.5)
        : new THREE.ConeGeometry(3.05, 1.75, 4),
      m.accentMat
    );
    if (!(theme === 'modern_racing' || theme === 'cyberpunk_scifi')) roof.rotation.y = Math.PI / 4;
    roof.position.y = (theme === 'modern_racing' || theme === 'cyberpunk_scifi') ? 2.64 : 3.35;
    const door = new THREE.Mesh(new THREE.BoxGeometry(1.55, 1.85, 0.12), m.darkMat);
    door.position.set(0, 0.92, 1.62);
    const sign = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.26, 0.14), m.glowMat);
    sign.position.set(0, 2.22, 1.65);
    g.add(walls, roof, door, sign);
  } else if (mk === 'lamp') {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.14, 3.2, 10), m.primaryMat);
    post.position.y = 1.6;
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.75, 0.09, 0.09), m.darkMat);
    arm.position.set(0.32, 3.15, 0);
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.22, 12, 12), m.glowMat);
    bulb.position.set(0.62, 3.02, 0);
    g.add(post, arm, bulb);
  } else if (mk === 'chest') {
    const box = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.72, 0.78), m.primaryMat);
    box.position.y = 0.36;
    const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.39, 0.39, 1.15, 12, 1, false, 0, Math.PI), m.primaryMat);
    lid.rotation.z = Math.PI / 2; lid.position.y = 0.72;
    const trim = new THREE.Mesh(new THREE.BoxGeometry(1.20, 0.12, 0.82), m.accentMat);
    trim.position.y = 0.72;
    const lock = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.22, 0.08), m.glowMat);
    lock.position.set(0, 0.66, 0.41);
    g.add(box, lid, trim, lock);
  } else if (mk === 'table' || mk === 'anvil') {
    const top = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.18, 0.92), m.primaryMat);
    top.position.y = 0.88;
    const base = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.82, 0.68), m.darkMat);
    base.position.y = 0.41;
    const prop = new THREE.Mesh(new THREE.OctahedronGeometry(0.18, 0), m.glowMat);
    prop.position.set(0.35, 1.12, 0);
    g.add(base, top, prop);
  } else if (mk === 'banner') {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.08, 3.8, 8), m.darkMat);
    pole.position.y = 1.9;
    const cloth = new THREE.Mesh(new THREE.BoxGeometry(1.55, 1.95, 0.06), m.primaryMat);
    cloth.position.set(0, 2.65, 0.08);
    const frame = new THREE.Mesh(new THREE.BoxGeometry(1.68, 0.14, 0.12), m.glowMat);
    frame.position.set(0, 3.65, 0.08);
    g.add(pole, cloth, frame);
  } else if (mk === 'fountain') {
    const basin = new THREE.Mesh(new THREE.CylinderGeometry(1.65, 1.45, 0.55, 20), m.primaryMat);
    basin.position.y = 0.275;
    const water = new THREE.Mesh(new THREE.CylinderGeometry(1.45, 1.45, 0.10, 20), m.glowMat);
    water.position.y = 0.52;
    const spire = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.36, 1.55, 12), m.accentMat);
    spire.position.y = 1.15;
    g.add(basin, water, spire);
  } else if (mk === 'obelisk') {
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.58, 3.4, 4), m.primaryMat);
    shaft.rotation.y = Math.PI / 4; shaft.position.y = 1.7;
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.46, 0.65, 4), m.glowMat);
    cap.rotation.y = Math.PI / 4; cap.position.y = 3.72;
    g.add(shaft, cap);
  } else if (mk === 'stall') {
    const counter = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.0, 1.15), m.woodMat);
    counter.position.y = 0.5;
    const awning = new THREE.Mesh(new THREE.BoxGeometry(2.65, 0.16, 1.45), m.primaryMat);
    awning.rotation.x = 0.16; awning.position.set(0, 2.35, 0.08);
    for (const sx of [-1.12, 1.12]) {
      const p = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 2.35, 8), m.accentMat);
      p.position.set(sx, 1.18, -0.45);
      g.add(p);
    }
    g.add(counter, awning);
  } else if (mk === 'barrel' || mk === 'cauldron') {
    const b = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.42, 1.05, 14), m.primaryMat);
    b.position.y = 0.525;
    const hoop = new THREE.Mesh(new THREE.TorusGeometry(0.46, 0.04, 8, 20), m.accentMat);
    hoop.rotation.x = Math.PI / 2; hoop.position.y = 0.78;
    const glow = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.36, 0.08, 14), m.glowMat);
    glow.position.y = 1.04;
    g.add(b, hoop, glow);
  } else if (mk === 'statue') {
    const plinth = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.85, 1.35), m.darkMat);
    plinth.position.y = 0.425;
    const fig = new THREE.Mesh(new THREE.CapsuleGeometry(0.34, 1.15, 8, 14), m.primaryMat);
    fig.position.y = 1.75;
    const crown = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.05, 8, 20), m.glowMat);
    crown.position.y = 2.65;
    g.add(plinth, fig, crown);
  } else if (mk === 'pad' || mk === 'wall' || mk === 'cone') {
    const geom = mk === 'cone'
      ? new THREE.ConeGeometry(0.36, 0.95, 12)
      : (mk === 'pad' ? new THREE.BoxGeometry(2.8, 0.14, 3.6) : new THREE.BoxGeometry(3.2, 1.45, 0.32));
    const mesh = new THREE.Mesh(geom, m.primaryMat);
    mesh.position.y = mk === 'pad' ? 0.07 : (mk === 'cone' ? 0.475 : 0.725);
    const trim = new THREE.Mesh(new THREE.BoxGeometry(mk === 'cone' ? 0.42 : 2.6, 0.12, mk === 'pad' ? 3.2 : 0.38), m.glowMat);
    trim.position.y = mk === 'pad' ? 0.16 : 0.65;
    g.add(mesh, trim);
  } else {
    // Glowing Crystal / Shrine Default
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.85, 0.65, 12), m.darkMat);
    ped.position.y = 0.325;
    const cry = new THREE.Mesh(new THREE.OctahedronGeometry(0.68, 1), m.primaryMat);
    cry.scale.set(0.78, 1.45, 0.78); cry.position.y = 1.65;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.95, 0.04, 8, 28), m.glowMat);
    ring.rotation.x = Math.PI / 2; ring.position.y = 1.65;
    g.add(ped, cry, ring);
  }
  g.userData.itemSpec = s;
  return groundGroup(g);
}

// ---------------------------------------------------------------------------
// 4. Live 3D Outfit PBR Tint + Rarity Aura Overlay on Player Hero
// ---------------------------------------------------------------------------
export function applyOutfitArchetype3D(playerRig, spec) {
  if (!playerRig || !spec) return;
  const m = makeArchetypeMaterials(spec);
  // Subtle blended tint so face/details remain crisp while outfit shifts to item's theme palette!
  const tint = new THREE.Color(0xffffff).lerp(m.primary, 0.42);
  playerRig.traverse((o) => {
    if (o.isMesh && o.material && !o.userData.isOutfitOverlay && !o.parent?.userData?.isWeapon) {
      if (o.material.color) o.material.color.copy(tint);
    }
  });
  const old = playerRig.getObjectByName('__cereOutfitOverlay');
  if (old) playerRig.remove(old);
  const ov = new THREE.Group();
  ov.name = '__cereOutfitOverlay';
  // Sleek glowing theme shoulder pauldrons / crest ring matching outfit's primary & accent colors!
  const pauldronGeo = new THREE.SphereGeometry(0.14, 12, 10, 0, Math.PI * 2, 0, Math.PI * 0.55);
  for (const sx of [-0.26, 0.26]) {
    const p = new THREE.Mesh(pauldronGeo, m.primaryMat);
    p.position.set(sx, 1.42, 0);
    p.userData.isOutfitOverlay = true;
    ov.add(p);
  }
  if (m.rarityGlow > 0.1) {
    const aura = new THREE.Mesh(new THREE.RingGeometry(0.48, 0.62, 28), new THREE.MeshBasicMaterial({
      color: m.accent, transparent: true, opacity: 0.48, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    aura.rotation.x = -Math.PI / 2;
    aura.position.y = 0.04;
    aura.userData.isOutfitOverlay = true;
    ov.add(aura);
  }
  playerRig.add(ov);
}

// ---------------------------------------------------------------------------
// 5. Crisp Theme-Colored SVG Preview Thumbnails for All 1,824 Catalog Cards
// ---------------------------------------------------------------------------
export function renderItemThumbSvg(spec) {
  const s = spec || {};
  const p = /^#[0-9a-fA-F]{6}$/.test(String(s.primary_hex || '')) ? s.primary_hex : '#2dd4bf';
  const a = /^#[0-9a-fA-F]{6}$/.test(String(s.accent_hex || '')) ? s.accent_hex : '#fde047';
  const cat = String(s.category || 'prop');
  const sub = String(s.sub_type || '');
  let body = `<polygon points="24,6 38,24 24,42 10,24" fill="${p}" stroke="${a}" stroke-width="2"/>`;
  if (cat === 'weapon') {
    if (sub === 'bow') body = `<path d="M16,8 Q34,24 16,40" fill="none" stroke="${p}" stroke-width="3.5"/><line x1="16" y1="8" x2="16" y2="40" stroke="${a}" stroke-width="1.5"/>`;
    else if (sub === 'shield') body = `<path d="M24,6 L38,12 L36,28 L24,42 L12,28 L10,12 Z" fill="${p}" stroke="${a}" stroke-width="2"/>`;
    else if (sub === 'axe') body = `<line x1="24" y1="8" x2="24" y2="42" stroke="#94a3b8" stroke-width="3"/><path d="M24,14 Q38,10 38,22 Q38,30 24,26 Z" fill="${p}" stroke="${a}" stroke-width="1.5"/>`;
    else if (sub === 'ranged') body = `<rect x="10" y="18" width="28" height="9" rx="2" fill="${p}" stroke="${a}" stroke-width="1.5"/><rect x="14" y="27" width="7" height="11" rx="1" fill="#475569"/>`;
    else body = `<line x1="12" y1="38" x2="36" y2="10" stroke="${p}" stroke-width="4" stroke-linecap="round"/><line x1="14" y1="28" x2="22" y2="36" stroke="${a}" stroke-width="3" stroke-linecap="round"/>`;
  } else if (cat === 'vehicle') {
    if (sub === 'mount') body = `<ellipse cx="24" cy="24" rx="12" ry="7" fill="${p}" stroke="${a}" stroke-width="1.8"/><circle cx="35" cy="15" r="5" fill="${p}" stroke="${a}" stroke-width="1.5"/><line x1="16" y1="29" x2="16" y2="40" stroke="${a}" stroke-width="2.5"/><line x1="32" y1="29" x2="32" y2="40" stroke="${a}" stroke-width="2.5"/>`;
    else if (sub === 'moto') body = `<circle cx="13" cy="33" r="6" fill="#111827" stroke="${a}" stroke-width="2"/><circle cx="35" cy="33" r="6" fill="#111827" stroke="${a}" stroke-width="2"/><path d="M13,33 L22,20 L34,24 L35,33" fill="none" stroke="${p}" stroke-width="4" stroke-linecap="round"/>`;
    else if (sub === 'boat') body = `<path d="M8,30 L40,30 L34,38 L14,38 Z" fill="${p}" stroke="${a}" stroke-width="1.8"/><polygon points="24,10 35,28 24,28" fill="${a}"/>`;
    else body = `<path d="M8,29 L13,20 L31,20 L40,29 L40,34 L8,34 Z" fill="${p}" stroke="${a}" stroke-width="1.6"/><circle cx="15" cy="35" r="4.5" fill="#111827" stroke="#e2e8f0" stroke-width="1.8"/><circle cx="33" cy="35" r="4.5" fill="#111827" stroke="#e2e8f0" stroke-width="1.8"/>`;
  } else if (cat === 'outfit') {
    body = `<path d="M16,10 L32,10 L40,18 L35,24 L32,21 L32,40 L16,40 L16,21 L13,24 L8,18 Z" fill="${p}" stroke="${a}" stroke-width="1.8"/><circle cx="24" cy="18" r="3" fill="${a}"/>`;
  } else {
    body = `<rect x="11" y="20" width="26" height="20" rx="2" fill="${p}" stroke="${a}" stroke-width="1.8"/><polygon points="8,20 24,8 40,20" fill="${a}"/>`;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="34" height="34" style="flex:0 0 34px;border-radius:8px;background:radial-gradient(circle at 50% 35%, ${a}28, #070d19 78%);border:1px solid ${a}55;">${body}</svg>`;
}
"""


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}
    js = render_archetypes_module_js()

    # 1. Safety: zero GPU-1 tokens
    low = js.lower()
    checks["zero_gpu1_tokens"] = not any(tok in low for tok in FORBIDDEN_GPU1_TOKENS)
    if not checks["zero_gpu1_tokens"]:
        wrong_acc += 1

    # 2. Syntax check under Node ES module parser
    cp = subprocess.run(["node", "--input-type=module", "--check"], input=js, text=True, capture_output=True)
    checks["node_esm_syntax_ok"] = cp.returncode == 0
    if not checks["node_esm_syntax_ok"]:
        wrong_acc += 1

    # 3. Export completeness
    required_exports = (
        "export function makeArchetypeMaterials",
        "export function buildWeaponArchetype3D",
        "export function buildVehicleArchetype3D",
        "export function buildPropArchetype3D",
        "export function applyOutfitArchetype3D",
        "export function renderItemThumbSvg",
        "export function getClaymationStylePreset",
        "export function stepClaymationClock",
        "export function applyClaymationSquash",
    )
    checks["all_exports_present"] = all(tok in js for tok in required_exports)
    if not checks["all_exports_present"]:
        wrong_acc += 1

    checks["claymation_preset"] = (
        CLAYMATION_STOPMOTION_STYLE_PRESET.get("style_id") == "claymation_stopmotion"
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("fps_stepped") == 12
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("roughness") == 0.82
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("metalness") == 0.0
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("clearcoat") == 0.08
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("clearcoat_roughness") == 0.65
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("handmade_jitter_amp") == 0.012
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("fingerprint_whorl_freq") == 95.0
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("subsurface_edge_warmth") == 0.18
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("lighting_preset") == "studio_miniature_warm"
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("backdrop_hex") == "#f3c871"
        and CLAYMATION_STOPMOTION_STYLE_PRESET.get("tilt_shift_macro_blur") == 0.35
        and "claymation_stopmotion" in js
        and "sheen: 0.25" in js
        and "sheenRoughness: 0.85" in js
    )
    if not checks["claymation_preset"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "js_bytes": len(js.encode("utf-8")),
        "node_stderr": cp.stderr.strip(),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Modular 3D Archetype Library")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
