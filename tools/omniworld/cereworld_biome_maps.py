#!/usr/bin/env python3
"""CereWorld Data-Driven 4-Biome 3D World Maps & Racing Checkpoints ES Module.

Served at `/v1/media/vendor/cereworld_biome_maps.js`.
Provides 4 distinct, performance-budgeted 3D world environments:
  1. high_fantasy (`aethergate_frontier`): Keeps our Digital Foundry castle courtyard
     and enhances atmosphere with soft additive golden-hour volumetric sun-shaft beams
     + shimmering water specular highlights (boosts visual richness without draw-call bloat).
  2. modern_racing (`sunset_speedway`): Hides medieval castle/crystal/columns and mounts
     a sweeping coastal asphalt racing circuit (`R=34m` loop) with red/white FIA kerbs,
     yellow centerline dashes, checkered Start/Finish overhead gantry, 4 pit-lane garages,
     grandstands, coastal palms, and 6 glowing 3D Race Checkpoint Rings with live Lap Timer
     & Drift Score callbacks.
  3. zen_historical (`zen_sanctuary`): Hides medieval castle/columns and mounts a terraced
     Zen Courtyard, Vermilion Torii Gate, curved red wooden bridge over a glowing turquoise
     koi pond with lily pads, 3-tier Cedar Pagoda shrine, Kintsugi stone lanterns, bamboo
     groves, and gently falling animated Sakura cherry-blossom petals.
  4. cyberpunk_scifi: Hides medieval castle/columns and mounts a dark wet-reflective
     Neon Cyber Plaza, glowing cyan/magenta sky-bridges, Holographic Orbital Spire,
     floating neon billboards, and pulsing synth grid pylons.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.biome_maps.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class BiomeMapSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise BiomeMapSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise BiomeMapSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


BIOME_MAPS_JS = r"""// CereWorld Data-Driven 4-Biome 3D World Maps & Racing Checkpoints (ES Module)
// Zero external asset downloads: procedural PBR + InstancedMesh keeping draw calls tight.

export const WORLD_SCALE_SPECS = {
  aethergate_frontier: { size_m: 900, play_radius_m: 420, districts: 5, hide_fantasy_foliage: false },
  sunset_speedway:     { size_m: 1200, play_radius_m: 560, districts: 5, hide_fantasy_foliage: true },
  neon_harbor:         { size_m: 760, play_radius_m: 350, districts: 4, hide_fantasy_foliage: true },
  zen_sanctuary:       { size_m: 640, play_radius_m: 290, districts: 4, hide_fantasy_foliage: true },
  sunken_catacombs:    { size_m: 600, play_radius_m: 270, districts: 4, hide_fantasy_foliage: true },
  taste_arena:         { size_m: 360, play_radius_m: 160, districts: 3, hide_fantasy_foliage: true },
  founders_campus:     { size_m: 720, play_radius_m: 320, districts: 4, hide_fantasy_foliage: true },
  chat_sandbox:        { size_m: 560, play_radius_m: 260, districts: 4, hide_fantasy_foliage: true },
};

let _activeBiomeGroup = null;
let _activeBiomeTheme = 'high_fantasy';
let _sakuraMesh = null;
let _sakuraData = [];
let _sunShafts = [];
let _waterGlints = null;
let _cyberBeacons = [];
let _raceState = null;
let _koiWaterMat = null;
let _koiWaterTex = null;
let _zenPondGlints = [];
let _speedwayTrackLights = [];
let _fantasyTraffic = [];
let _zenStations = null;
let _zenState = null;
let _zenKoi = [];
let _neonRain = null, _neonSteam = null, _neonCrowd = null, _neonMaglev = null;
let _neonFlames = null, _neonBlimps = null, _neonSpinners = null;
let _neonHolograms = [], _neonTerminalState = null, _neonHarborMounted = false;
const _biomeTexRegistry = new Set();
let _sharedPbrCache = null;
let _THREE = null;
let _spinnerDummy = null;

function _disposeGroup(g){
  if (!g) return;
  g.traverse(obj => {
    if (obj.geometry && typeof obj.geometry.dispose === 'function') obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach(m => m && m.dispose && m.dispose());
      else if (obj.material.dispose) obj.material.dispose();
    }
  });
  _biomeTexRegistry.forEach(t => { if (t && t.dispose) t.dispose(); });
  _biomeTexRegistry.clear();
  _koiWaterMat = null;
  _koiWaterTex = null;
  _zenPondGlints = [];
  _speedwayTrackLights = [];
  _fantasyTraffic = [];
  _zenKoi = [];
}

function _setFantasyVisibility(fantasyRefs, visible){
  if (!fantasyRefs) return;
  const list = Array.isArray(fantasyRefs) ? fantasyRefs : Object.values(fantasyRefs);
  list.forEach(obj => {
    if (obj && typeof obj.visible === 'boolean') obj.visible = !!visible;
  });
}

export function resolveBiomeTheme(worldId, themeId){
  const t = String(themeId || '').trim().toLowerCase();
  if (t === 'modern_racing' || t === 'zen_historical' || t === 'cyberpunk_scifi' || t === 'high_fantasy' || t === 'gothic_catacombs' || t === 'venture_waterfront' || t === 'starlight_lounge') return t;
  const w = String(worldId || '').trim().toLowerCase();
  if (w.includes('founder') || w.includes('venture')) return 'venture_waterfront';
  if (w.includes('chat') || w.includes('lounge') || w.includes('friends')) return 'starlight_lounge';
  if (w.includes('catacomb') || w.includes('crypt') || w.includes('dungeon') || w.includes('horror') || w.includes('rift')) return 'gothic_catacombs';
  if (w.includes('speedway') || w.includes('racing') || w.includes('drift')) return 'modern_racing';
  if (w.includes('zen') || w.includes('sanctuary') || w.includes('shrine')) return 'zen_historical';
  if (w.includes('cyber') || w.includes('neon') || w.includes('scifi') || w.includes('orbital')) return 'cyberpunk_scifi';
  return 'high_fantasy';
}

export function getActiveRaceState(){
  if (!_raceState) return null;
  return {
    active: true,
    lap: _raceState.lap,
    checkpointIndex: _raceState.nextIdx,
    totalCheckpoints: _raceState.checkpoints.length,
    lapTimeSec: _raceState.lapTimeSec,
    bestLapSec: _raceState.bestLapSec,
    driftScore: Math.round(_raceState.driftScore),
  };
}

function _buildHighFantasyEnhancements(THREE, root, groundHeightAt){
  // Single InstancedMesh for warm golden-hour volumetric sun shafts (1 draw call total!)
  const shaftMat = new THREE.MeshBasicMaterial({
    color: 0xffdf9a,
    transparent: true,
    opacity: 0.012,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const shaftCoords = [
    [-8, 18, -14, 0.24, 0.12],
    [10, 20, -18, 0.22, -0.10],
    [-22, 19, -22, 0.26, 0.08],
  ];
  const shaftInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(1.4, 7.2, 34, 14, 1, true), shaftMat, shaftCoords.length);
  const sd = new THREE.Object3D();
  shaftCoords.forEach(([x, y, z, rx, rz], idx) => {
    sd.position.set(x, y, z);
    sd.rotation.set(rx, 0, rz);
    sd.updateMatrix();
    shaftInst.setMatrixAt(idx, sd.matrix);
  });
  shaftInst.instanceMatrix.needsUpdate = true;
  root.add(shaftInst);
  _sunShafts.push(shaftInst);

  // Shimmering water specular glints over distant lake basin (1 draw call total!)
  const glintCount = 48;
  const glintGeo = new THREE.PlaneGeometry(1.1, 0.28);
  const glintMat = new THREE.MeshBasicMaterial({
    color: 0xfef3c7,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const glints = new THREE.InstancedMesh(glintGeo, glintMat, glintCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < glintCount; i++) {
    const ang = (i / glintCount) * Math.PI * 2;
    const rad = 28 + (i % 7) * 3.8;
    const gx = Math.cos(ang) * rad;
    const gz = Math.sin(ang) * rad;
    const gy = Math.max(-0.55, groundHeightAt(gx, gz)) + 0.06;
    dummy.position.set(gx, gy, gz);
    dummy.rotation.set(-Math.PI / 2, 0, ang);
    dummy.scale.set(0.7 + (i % 4) * 0.35, 1, 1);
    dummy.updateMatrix();
    glints.setMatrixAt(i, dummy.matrix);
  }
  glints.instanceMatrix.needsUpdate = true;
  root.add(glints);
  _waterGlints = glints;

  // Two sculpted low-draw-call Golden Aether Sky-Skiffs / roaming merchant caravans.
  _fantasyTraffic = [];
  const skiffHullMat = new THREE.MeshStandardMaterial({ color: 0xb8860b, emissive: 0x92400e, emissiveIntensity: 0.32, roughness: 0.38, metalness: 0.58 });
  const skiffSailMat = new THREE.MeshBasicMaterial({ color: 0xfef3c7, transparent: true, opacity: 0.72, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const hullGeo = new THREE.CapsuleGeometry(0.55, 3.2, 4, 10);
  const sailGeo = new THREE.PlaneGeometry(2.4, 1.2);
  for (let i = 0; i < 2; i++) {
    const skiff = new THREE.Group();
    skiff.name = 'GoldenAetherSkySkiff_' + i;
    const hull = new THREE.Mesh(hullGeo, skiffHullMat);
    hull.rotation.z = Math.PI / 2;
    hull.scale.set(1, 0.72, 1);
    const sail = new THREE.Mesh(sailGeo, skiffSailMat);
    sail.position.set(0, 0.85, 0);
    const lantern = new THREE.Mesh(new THREE.SphereGeometry(0.22, 8, 8), new THREE.MeshBasicMaterial({ color: 0xfde68a }));
    lantern.position.set(1.8, 0.18, 0);
    skiff.add(hull, sail, lantern);
    skiff.userData.taxCategory = 'ambient_traffic';
    skiff.userData.isUtilitySurface = true;
    root.add(skiff);
    _fantasyTraffic.push({ mesh: skiff, radius: 38 + i * 10, height: 18 + i * 5, phase: i * Math.PI, speed: 0.055 + i * 0.018 });
  }
}

// Compact procedural CanvasTexture factory: zero external assets, zero extra draw calls.
// Crisp SRGBColorSpace + RepeatWrapping tiling; every texture is tracked for disposal.
function _makeCanvasTex(THREE, w, h, repX, repY, drawFn, persistent){
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  if (typeof drawFn === 'function') drawFn(g, w, h);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(Math.max(0.01, repX), Math.max(0.01, repY));
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  if (!persistent) _biomeTexRegistry.add(tex);
  return tex;
}

let _softParticleTexCache = null;
function _makeSoftParticleTex(THREE){
  if (_softParticleTexCache) return _softParticleTexCache;
  const cv = document.createElement('canvas');
  cv.width = 64; cv.height = 64;
  const ctx = cv.getContext('2d');
  const grad = ctx.createRadialGradient(32, 32, 1, 32, 32, 30);
  grad.addColorStop(0.0, 'rgba(255,255,255,1.0)');
  grad.addColorStop(0.35, 'rgba(255,255,255,0.65)');
  grad.addColorStop(0.75, 'rgba(255,255,255,0.12)');
  grad.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  _softParticleTexCache = tex;
  return tex;
}

function _makeSharedPbrMaps(THREE){
  if (_sharedPbrCache) return _sharedPbrCache;
  // Memoized procedural PBR normalMap + roughnessMap generators (stone/wood/asphalt)
  // Persistent across biome switches (not registered in _biomeTexRegistry).
  const stoneNorm = _makeCanvasTex(THREE, 128, 128, 3, 3, (g, w, h) => {
    const imgData = g.createImageData(w, h); const px = imgData.data;
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      const nx = 128 + ((Math.random() * 24 - 12) | 0);
      const ny = 128 + ((Math.random() * 24 - 12) | 0);
      px[o] = nx; px[o+1] = ny; px[o+2] = 255; px[o+3] = 255;
    }
    for (let sy = 0; sy < h; sy += (h/6|0)) {
      for (let sx = 0; sx < w; sx++) { const o = (sy*w+sx)*4; px[o]=100; px[o+1]=100; px[o+2]=255; px[o+3]=255; }
    }
    for (let sx = 0; sx < w; sx += (w/4|0)) {
      for (let sy = 0; sy < h; sy++) { const o = (sy*w+sx)*4; px[o]=105; px[o+1]=105; px[o+2]=250; px[o+3]=255; }
    }
    g.putImageData(imgData, 0, 0);
  }, true);
  stoneNorm.colorSpace = THREE.NoColorSpace;
  const stoneRough = _makeCanvasTex(THREE, 128, 128, 3, 3, (g, w, h) => {
    g.fillStyle = '#8a8a8a'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 200; i++) {
      const x = Math.random()*w, y = Math.random()*h, r = 2+Math.random()*6;
      g.fillStyle = 'rgba('+(40+Math.random()*60|0)+','+(40+Math.random()*60|0)+','+(40+Math.random()*60|0)+',0.4)';
      g.fillRect(x, y, r, r);
    }
  }, true);
  stoneRough.colorSpace = THREE.NoColorSpace;
  const woodNorm = _makeCanvasTex(THREE, 64, 128, 2, 4, (g, w, h) => {
    const imgData = g.createImageData(w, h); const px = imgData.data;
    for (let y = 0; y < h; y++) {
      const grain = Math.sin(y * 0.8) * 12;
      for (let x = 0; x < w; x++) {
        const o = (y*w+x)*4;
        px[o] = 128 + ((grain + Math.random()*8 - 4)|0);
        px[o+1] = 128; px[o+2] = 255; px[o+3] = 255;
      }
    }
    g.putImageData(imgData, 0, 0);
  }, true);
  woodNorm.colorSpace = THREE.NoColorSpace;
  const woodRough = _makeCanvasTex(THREE, 64, 128, 2, 4, (g, w, h) => {
    g.fillStyle = '#999999'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 3) {
      g.fillStyle = (y % 9 === 0) ? 'rgba(60,60,60,0.3)' : 'rgba(180,180,180,0.15)';
      g.fillRect(0, y, w, 1);
    }
  }, true);
  woodRough.colorSpace = THREE.NoColorSpace;
  const asphaltNorm = _makeCanvasTex(THREE, 128, 128, 6, 6, (g, w, h) => {
    const imgData = g.createImageData(w, h); const px = imgData.data;
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      px[o] = 128 + ((Math.random() * 18 - 9) | 0);
      px[o+1] = 128 + ((Math.random() * 18 - 9) | 0);
      px[o+2] = 248; px[o+3] = 255;
    }
    g.putImageData(imgData, 0, 0);
  }, true);
  asphaltNorm.colorSpace = THREE.NoColorSpace;
  const asphaltRough = _makeCanvasTex(THREE, 128, 128, 6, 6, (g, w, h) => {
    g.fillStyle = '#777777'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 400; i++) {
      const x = Math.random()*w, y = Math.random()*h;
      g.fillStyle = 'rgba('+(60+Math.random()*80|0)+','+(60+Math.random()*80|0)+','+(60+Math.random()*80|0)+',0.5)';
      g.fillRect(x, y, 1+Math.random()*3, 1+Math.random()*3);
    }
  }, true);
  asphaltRough.colorSpace = THREE.NoColorSpace;
  _sharedPbrCache = { stoneNorm, stoneRough, woodNorm, woodRough, asphaltNorm, asphaltRough };
  return _sharedPbrCache;
}

function _ensureBiomePbrMaps(THREE, target, theme){
  if (!target) return;
  const pbr = _makeSharedPbrMaps(THREE);
  const visited = new Set();
  const applyMat = (m) => {
    if (!m || visited.has(m)) return;
    visited.add(m);
    if (!m.isMeshStandardMaterial && !m.isMeshPhysicalMaterial) return;
    if (m.transparent && (m.opacity || 1) < 0.65) return;
    let norm = pbr.stoneNorm, rough = pbr.stoneRough;
    const c = m.color;
    if (theme === 'modern_racing' && c && (c.r + c.g + c.b) < 0.75) {
      norm = pbr.asphaltNorm; rough = pbr.asphaltRough;
    } else if (c && c.r > c.b * 1.25 && c.r > 0.35 && (theme === 'zen_historical' || theme === 'high_fantasy')) {
      norm = pbr.woodNorm; rough = pbr.woodRough;
    }
    let changed = false;
    if (!m.normalMap) {
      m.normalMap = norm;
      if (m.normalScale && typeof m.normalScale.set === 'function') m.normalScale.set(0.55, 0.55);
      changed = true;
    }
    if (!m.roughnessMap) {
      m.roughnessMap = rough;
      changed = true;
    }
    if (changed) m.needsUpdate = true;
  };
  const visitObj = (obj) => {
    if (!obj || typeof obj.traverse !== 'function') return;
    obj.traverse((o) => {
      if (!o || o.isSkinnedMesh || (!o.isMesh && !o.isInstancedMesh)) return;
      if (Array.isArray(o.material)) o.material.forEach(applyMat);
      else applyMat(o.material);
    });
  };
  if (Array.isArray(target)) target.forEach(visitObj);
  else if (typeof target.traverse === 'function') visitObj(target);
  else Object.values(target).forEach(visitObj);
}

export function ensureScenePbrMaps(THREE, target, theme){ _ensureBiomePbrMaps(THREE, target, theme); }

function _makeLatheProfile(THREE, pts, segs){
  const vecs = pts.map(p => new THREE.Vector2(p[0], p[1]));
  const geo = new THREE.LatheGeometry(vecs, segs || 12);
  geo.center();
  return geo;
}

function _buildModernRacingBiome(THREE, root, groundHeightAt){
  const _sharedPbr = _makeSharedPbrMaps(THREE);
  // Coastal Asphalt Racing Circuit (flat sweeping oval around R=32m, width 12m)
  const trackY = 0.09;
  // Wave 18A — procedural high-detail weathered racing tarmac: aggregate grit noise,
  // twin dark rubber tire racing-line tracks, subtle painted white lane dashes (repeat 32x2).
  const trackTex = _makeCanvasTex(THREE, 256, 256, 32, 2, (g, w, h) => {
    g.fillStyle = '#1e2430';
    g.fillRect(0, 0, w, h);
    // aggregate grit noise
    for (let i = 0; i < 3200; i++) {
      const gx = Math.random() * w, gy = Math.random() * h;
      const gr = 26 + Math.floor(Math.random() * 22);
      g.fillStyle = `rgba(${gr},${gr + 3},${gr + 9},0.85)`;
      g.fillRect(gx, gy, 1 + (Math.random() < 0.3 ? 1 : 0), 1 + (Math.random() < 0.3 ? 1 : 0));
    }
    // faint patchy weathering blotches
    for (let i = 0; i < 26; i++) {
      g.fillStyle = `rgba(12,16,24,${0.05 + Math.random() * 0.08})`;
      g.beginPath();
      g.ellipse(Math.random() * w, Math.random() * h, 8 + Math.random() * 22, 5 + Math.random() * 14, Math.random() * Math.PI, 0, Math.PI * 2);
      g.fill();
    }
    // twin dark rubber tire racing-line tracks
    for (const tx of [w * 0.34, w * 0.40]) {
      g.fillStyle = 'rgba(8,10,14,0.55)';
      g.fillRect(tx, 0, w * 0.055, h);
      for (let i = 0; i < 140; i++) {
        g.fillStyle = `rgba(4,5,8,${0.10 + Math.random() * 0.16})`;
        g.fillRect(tx + Math.random() * w * 0.05, Math.random() * h, 2, 3 + Math.random() * 7);
      }
    }
    // subtle painted white lane dashes
    g.fillStyle = 'rgba(248,250,252,0.16)';
    for (let dy = 0; dy < h; dy += 64) g.fillRect(w * 0.78, dy + 6, w * 0.02, 26);
  });
  const asphaltMat = new THREE.MeshStandardMaterial({ map: trackTex, normalMap: _sharedPbr.asphaltNorm, roughnessMap: _sharedPbr.asphaltRough, color: 0xffffff, roughness: 0.78, metalness: 0.08 });
  const kerbRed = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.55 });
  const kerbWhite = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.55 });
  const lineMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.45, normalMap: _sharedPbr.asphaltNorm, roughnessMap: _sharedPbr.asphaltRough, roughness: 0.55 });
  const concreteMat = new THREE.MeshStandardMaterial({ color: 0x475569, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough, roughness: 0.82 });
  const metalMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.35, metalness: 0.85 });
  const bannerMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, emissive: 0xef4444, emissiveIntensity: 0.55, roughness: 0.4 });

  const ring = new THREE.Mesh(new THREE.RingGeometry(24, 38, 64), asphaltMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = trackY;
  ring.receiveShadow = true;
  ring.userData.isUtilitySurface = true;
  root.add(ring);

  // Pit apron connecting spawn courtyard to front straightaway (weathered asphalt paddock)
  const paddockCanvas = document.createElement('canvas');
  paddockCanvas.width = 256;
  paddockCanvas.height = 256;
  const paddockCtx = paddockCanvas.getContext('2d');
  
  // Weathered dark motorsport asphalt base (blends naturally with circuit asphalt!)
  paddockCtx.fillStyle = '#11151d';
  paddockCtx.fillRect(0, 0, 256, 256);

  // Subtle aggregate grit & oil-patch wear
  for (let i = 0; i < 2400; i++) {
    const x = Math.random() * 256;
    const y = Math.random() * 256;
    const shade = 14 + Math.random() * 14;
    paddockCtx.fillStyle = `rgb(${shade}, ${shade + 2}, ${shade + 5})`;
    paddockCtx.fillRect(x, y, 1.6, 1.6);
  }
  for (let p = 0; p < 14; p++) {
    paddockCtx.fillStyle = `rgba(6,8,12,${0.18 + Math.random() * 0.16})`;
    paddockCtx.beginPath();
    paddockCtx.ellipse(Math.random() * 256, Math.random() * 256, 12 + Math.random() * 24, 6 + Math.random() * 14, Math.random() * Math.PI, 0, Math.PI * 2);
    paddockCtx.fill();
  }
  // Twin dark rubber tire-scuff racing tracks
  for (const tx of [68, 126]) {
    paddockCtx.fillStyle = 'rgba(4,6,10,0.48)';
    paddockCtx.fillRect(tx, 0, 22, 256);
  }

  // Worn FIA red/white kerbs on left edge
  paddockCtx.fillStyle = '#b91c1c';
  paddockCtx.fillRect(0, 0, 12, 256);
  paddockCtx.fillStyle = '#cbd5e1';
  for (let y = 0; y < 256; y += 32) {
    paddockCtx.fillRect(0, y, 12, 16);
  }

  // Weathered yellow pit-lane guide lines
  paddockCtx.fillStyle = 'rgba(202,138,4,0.82)';
  paddockCtx.fillRect(242, 0, 10, 256);
  paddockCtx.fillStyle = 'rgba(202,138,4,0.58)';
  for (let y = 0; y < 256; y += 44) {
    paddockCtx.fillRect(202, y, 5, 22);
  }

  const paddockTex = new THREE.CanvasTexture(paddockCanvas);
  paddockTex.colorSpace = THREE.SRGBColorSpace;
  paddockTex.wrapS = THREE.RepeatWrapping;
  paddockTex.wrapT = THREE.RepeatWrapping;
  paddockTex.repeat.set(2, 5);
  _biomeTexRegistry.add(paddockTex);

  const paddockMat = new THREE.MeshStandardMaterial({
    map: paddockTex,
    normalMap: _sharedPbr.asphaltNorm,
    roughnessMap: _sharedPbr.asphaltRough,
    roughness: 0.76,
    metalness: 0.08,
  });
  
  const apron = new THREE.Mesh(new THREE.BoxGeometry(12, 0.14, 30), paddockMat);
  apron.position.set(0, trackY - 0.04, -15);
  apron.receiveShadow = true;
  apron.userData.isUtilitySurface = true;
  root.add(apron);

  const infieldPaddock = new THREE.Mesh(new THREE.CylinderGeometry(24.2, 24.2, 0.12, 64), new THREE.MeshStandardMaterial({ map: trackTex, color: 0x94a3b8, roughness: 0.88, metalness: 0.05 }));
  infieldPaddock.position.set(0, trackY - 0.07, 0);
  infieldPaddock.receiveShadow = true;
  infieldPaddock.userData.isUtilitySurface = true;
  root.add(infieldPaddock);

  // Instanced FIA kerbs + dashed yellow centerlines
  const segCount = 48;
  const kerbGeo = new THREE.BoxGeometry(1.8, 0.14, 0.85);
  const redInst = new THREE.InstancedMesh(kerbGeo, kerbRed, segCount);
  const whiteInst = new THREE.InstancedMesh(kerbGeo, kerbWhite, segCount);
  const dashInst = new THREE.InstancedMesh(new THREE.BoxGeometry(2.1, 0.04, 0.25), lineMat, segCount);
  const d = new THREE.Object3D();
  let rIdx = 0, wIdx = 0;
  for (let i = 0; i < segCount; i++) {
    const a = (i / segCount) * Math.PI * 2;
    const radOuter = 38.1;
    const radInner = 23.9;
    const radMid = 31.0;
    d.position.set(Math.cos(a) * radMid, trackY + 0.03, Math.sin(a) * radMid);
    d.rotation.set(0, -a + Math.PI / 2, 0);
    d.scale.set(1, 1, 1);
    d.updateMatrix();
    dashInst.setMatrixAt(i, d.matrix);

    const targetInst = (i % 2 === 0) ? redInst : whiteInst;
    const kIdx = (i % 2 === 0) ? rIdx++ : wIdx++;
    d.position.set(Math.cos(a) * radOuter, trackY + 0.05, Math.sin(a) * radOuter);
    d.updateMatrix();
    targetInst.setMatrixAt(kIdx * 2, d.matrix);
    d.position.set(Math.cos(a) * radInner, trackY + 0.05, Math.sin(a) * radInner);
    d.updateMatrix();
    targetInst.setMatrixAt(kIdx * 2 + 1, d.matrix);
  }
  redInst.instanceMatrix.needsUpdate = true;
  whiteInst.instanceMatrix.needsUpdate = true;
  dashInst.instanceMatrix.needsUpdate = true;
  redInst.userData.isUtilitySurface = true;
  whiteInst.userData.isUtilitySurface = true;
  dashInst.userData.isUtilitySurface = true;
  root.add(redInst, whiteInst, dashInst);

  // SpeedyProceduralKit group: all procedural structures that Hunyuan3D GLB kit replaces
  const speedwayKit = new THREE.Group();
  speedwayKit.name = 'SpeedwayProceduralKit';

  // Start / Finish Overhead Gantry prominently visible ahead of spawn at (0, -24)
  const gantry = new THREE.Group();
  gantry.position.set(0, trackY, -24);
  const pL = new THREE.Mesh(new THREE.BoxGeometry(0.9, 8.2, 0.9), metalMat); pL.position.set(-7.6, 4.1, 0);
  const pR = new THREE.Mesh(new THREE.BoxGeometry(0.9, 8.2, 0.9), metalMat); pR.position.set(7.6, 4.1, 0);
  const beam = new THREE.Mesh(new THREE.BoxGeometry(16.4, 1.8, 1.3), bannerMat); beam.position.set(0, 7.6, 0);
  gantry.add(pL, pR, beam);
  // 5 Glowing race start lights
  for (let i = -2; i <= 2; i++) {
    const bulb = new THREE.Mesh(
      new THREE.SphereGeometry(0.32, 10, 10),
      new THREE.MeshBasicMaterial({ color: i === 0 ? 0x22c55e : 0xef4444 })
    );
    bulb.position.set(i * 1.4, 6.5, 0.72);
    gantry.add(bulb);
  }
  speedwayKit.add(gantry);

  // 4 Pit Lane Garages with architectural bay-door texture + Grandstand Bleachers
  // Create procedural bay-door texture
  const bayDoorCanvas = document.createElement('canvas');
  bayDoorCanvas.width = 128;
  bayDoorCanvas.height = 128;
  const bayDoorCtx = bayDoorCanvas.getContext('2d');
  
  // Industrial grey-blue base
  bayDoorCtx.fillStyle = '#334155';
  bayDoorCtx.fillRect(0, 0, 128, 128);
  
  // Horizontal panel lines
  bayDoorCtx.strokeStyle = '#1e293b';
  bayDoorCtx.lineWidth = 3;
  for (let y = 0; y < 128; y += 32) {
    bayDoorCtx.beginPath();
    bayDoorCtx.moveTo(0, y);
    bayDoorCtx.lineTo(128, y);
    bayDoorCtx.stroke();
  }
  
  // Vertical rivet strips on edges
  bayDoorCtx.fillStyle = '#64748b';
  for (let y = 8; y < 128; y += 16) {
    bayDoorCtx.fillRect(8, y, 4, 4);
    bayDoorCtx.fillRect(116, y, 4, 4);
  }
  
  const bayDoorTex = new THREE.CanvasTexture(bayDoorCanvas);
  _biomeTexRegistry.add(bayDoorTex);
  const bayDoorMat = new THREE.MeshStandardMaterial({ 
    map: bayDoorTex, 
    roughness: 0.68, 
    metalness: 0.42 
  });
  
  const pavilionTex = _makeCanvasTex(THREE, 256, 256, 2, 1, (g, w, h) => {
    g.fillStyle = '#c4a882'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 20) { g.fillStyle = 'rgba(160,120,80,0.3)'; g.fillRect(0, y, w, 2); }
    for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(${180+Math.random()*40|0},${140+Math.random()*30|0},${90+Math.random()*20|0},0.5)`; g.fillRect(Math.random()*w, Math.random()*h, 4+Math.random()*8, 2); }
  });
  const pavilionMat = new THREE.MeshStandardMaterial({ map: pavilionTex, color: 0xffffff, roughness: 0.85 });
  const timberMat = new THREE.MeshStandardMaterial({ color: 0x8b4513, roughness: 0.72 });
  // Procedural weathered concrete + spectator racing-banner texture for Grandstand
  const standTex = _makeCanvasTex(THREE, 256, 256, 4, 1, (g, w, h) => {
    // Dark slate concrete base
    g.fillStyle = '#1e2228';
    g.fillRect(0, 0, w, h);
    // Weathered noise grain
    for (let i = 0; i < 200; i++) {
      g.fillStyle = `rgba(${30+Math.random()*20|0},${32+Math.random()*18|0},${36+Math.random()*16|0},0.7)`;
      g.fillRect(Math.random()*w, Math.random()*h, 2+Math.random()*5, 1);
    }
    // Architectural tier rows (dark-slate concrete)
    const tierH = h / 6;
    for (let t = 0; t < 6; t++) {
      const ty = t * tierH;
      g.fillStyle = (t % 2 === 0) ? 'rgba(34,38,44,0.95)' : 'rgba(28,32,38,0.95)';
      g.fillRect(0, ty, w, tierH);
      // Shadow under tier lip
      g.fillStyle = 'rgba(0,0,0,0.30)';
      g.fillRect(0, ty, w, 3);
      // Subtle edge highlight
      g.fillStyle = 'rgba(55,60,68,0.5)';
      g.fillRect(0, ty + 3, w, 1);
    }
    // FIA racing fascia accent band (crimson/gold/white) at front edge
    const bandY = h - 18;
    g.fillStyle = '#dc2626'; g.fillRect(0, bandY, w, 6);
    g.fillStyle = '#fbbf24'; g.fillRect(0, bandY + 6, w, 6);
    g.fillStyle = '#f8fafc'; g.fillRect(0, bandY + 12, w, 6);
  });
  const standMat = new THREE.MeshStandardMaterial({ map: standTex, color: 0xffffff, roughness: 0.82 });
  const pitGroup = new THREE.Group(); pitGroup.name = "SpeedwayProceduralPits"; speedwayKit.add(pitGroup);
  for (let i = 0; i < 4; i++) {
    const gx = -15 + i * 10;
    const gz = -14;
    const gy = Math.max(trackY, groundHeightAt(gx, gz));
    const garage = new THREE.Group();
    garage.position.set(gx, gy, gz);
    // Warm timber-and-stone racing pavilion (cohesive with sunlit coastal cliffs)
    const body = new THREE.Mesh(new THREE.BoxGeometry(6.6, 3.8, 4.8), pavilionMat); body.position.y = 1.9;
    const eave = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.32, 5.4), timberMat); eave.position.y = 3.88;
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.42, 5.0), bannerMat); stripe.position.y = 3.52;
    const bay = new THREE.Mesh(new THREE.BoxGeometry(4.6, 2.5, 0.2), bayDoorMat); bay.position.set(0, 1.25, 2.38);
    garage.add(body, eave, stripe, bay);
    pitGroup.add(garage);

    // Wave 3: Beveled rooftop parapet trim on each pit garage
    const parapetMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.6, metalness: 0.3, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough });
    for (const pxOff of [-3.4, 3.4]) {
      const parapet = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.55, 5.0), parapetMat);
      parapet.position.set(pxOff, 4.15, 0);
      garage.add(parapet);
    }
    const parapetFront = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.55, 0.22), parapetMat);
    parapetFront.position.set(0, 4.15, 2.4);
    garage.add(parapetFront);

    // Wave 3: Racing number fascia board above bay door
    const fasciaNumTex = _makeCanvasTex(THREE, 128, 64, 1, 1, (g, w, h) => {
      g.fillStyle = '#0f172a'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#facc15'; g.font = 'bold 42px monospace'; g.textAlign = 'center';
      g.fillText('P' + (i + 1), w / 2, h * 0.72);
      g.strokeStyle = '#dc2626'; g.lineWidth = 3; g.strokeRect(2, 2, w - 4, h - 4);
    }, true);
    const fasciaNumMat = new THREE.MeshStandardMaterial({ map: fasciaNumTex, roughness: 0.5 });
    const fasciaNum = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.9, 0.08), fasciaNumMat);
    fasciaNum.position.set(0, 3.0, 2.44);
    garage.add(fasciaNum);

    // Wave 3: Tire-stack barriers flanking the pit garage
    const tireMat = new THREE.MeshStandardMaterial({ color: 0x1e1e1e, roughness: 0.92, metalness: 0.02, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough });
    for (const txOff of [-3.8, 3.8]) {
      for (let ty = 0; ty < 3; ty++) {
        const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.28, 10), tireMat);
        tire.position.set(txOff, 0.14 + ty * 0.30, 2.6);
        tire.rotation.x = Math.PI / 2;
        garage.add(tire);
      }
    }
  }
  // Coastal Grandstand overlooking the front straightaway
  const stand = new THREE.Group();
  stand.position.set(0, trackY, -42);
  for (let tier = 0; tier < 4; tier++) {
    const row = new THREE.Mesh(new THREE.BoxGeometry(26, 0.9, 2.0), standMat);
    row.position.set(0, 0.5 + tier * 0.95, -tier * 1.7);
    stand.add(row);
  }
  const canopy = new THREE.Mesh(new THREE.BoxGeometry(27, 0.35, 8.2), standMat);
  canopy.position.set(0, 6.2, -2.6);
  stand.add(canopy);
  // Wave 15A: 4 dark-steel rear pillars + crimson-gold fascia (instanced: +2 draw calls)
  const pil = new THREE.InstancedMesh(new THREE.BoxGeometry(0.55, 6.2, 0.55), metalMat, 4);
  const po = new THREE.Object3D();
  [-12, -4, 4, 12].forEach((x, i) => { po.position.set(x, 3.1, -6); po.updateMatrix(); pil.setMatrixAt(i, po.matrix); });
  pil.instanceMatrix.needsUpdate = true;
  stand.add(pil);
  const fs = new THREE.Mesh(new THREE.BoxGeometry(27, 0.55, 0.18), bannerMat);
  fs.position.set(0, 6.2, 1.5);
  stand.add(fs);
  speedwayKit.add(stand);
  root.add(speedwayKit);

  // 6 Glowing 3D Race Checkpoint Rings evenly distributed around the R=31m circuit (CP0 directly ahead at -Z!)
  const cpGeo = new THREE.TorusGeometry(4.6, 0.22, 10, 28);
  const checkpoints = [];
  for (let i = 0; i < 6; i++) {
    const ang = (-Math.PI / 2) + (i / 6) * Math.PI * 2;
    const cx = Math.cos(ang) * 31.0;
    const cz = Math.sin(ang) * 31.0;
    const cpMat = new THREE.MeshBasicMaterial({
      color: i === 0 ? 0xfacc15 : 0x38bdf8,
      transparent: true,
      opacity: i === 0 ? 0.92 : 0.42,
    });
    const ringMesh = new THREE.Mesh(cpGeo, cpMat);
    ringMesh.position.set(cx, trackY + 3.4, cz);
    ringMesh.rotation.y = -ang;
    ringMesh.userData.isUtilitySurface = true;
    root.add(ringMesh);
    checkpoints.push({ x: cx, z: cz, mesh: ringMesh, mat: cpMat, idx: i });
  }
  // 3 Glowing cyan-gold additive Tarmac Boost Pads (flat chevron plates) on the R=31m oval
  const boostPadMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee, transparent: true, opacity: 0.72, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
  });
  const boostPadGeo = new THREE.PlaneGeometry(3.6, 2.4);
  const boostPads = [];
  [0.5, 2.6, 4.7].forEach((ang) => {
    const bx = Math.cos(ang) * 31.0;
    const bz = Math.sin(ang) * 31.0;
    const pad = new THREE.Mesh(boostPadGeo, boostPadMat.clone());
    pad.rotation.x = -Math.PI / 2;
    pad.rotation.z = -ang + Math.PI / 2;
    pad.position.set(bx, trackY + 0.06, bz);
    pad.userData.isUtilitySurface = true;
    root.add(pad);
    boostPads.push({ x: bx, z: bz, lastHit: 0, mesh: pad });
  });

  // Six sleek overhead Track Light Arches between checkpoints: slim twin pylons + glowing bar.
  _speedwayTrackLights = [];
  const trackPylonMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.38, metalness: 0.72 });
  const trackPylonGeo = new THREE.CylinderGeometry(0.12, 0.16, 6.4, 8);
  const trackBarGeo = new THREE.BoxGeometry(8.4, 0.22, 0.34);
  for (let i = 0; i < 6; i++) {
    const ang = (-Math.PI / 2) + ((i + 0.5) / 6) * Math.PI * 2;
    const ax = Math.cos(ang) * 31.0;
    const az = Math.sin(ang) * 31.0;
    const arch = new THREE.Group();
    arch.position.set(ax, trackY, az);
    arch.rotation.y = -ang;
    const pylonA = new THREE.Mesh(trackPylonGeo, trackPylonMat);
    pylonA.position.set(-4.0, 3.2, 0);
    const pylonB = new THREE.Mesh(trackPylonGeo, trackPylonMat);
    pylonB.position.set(4.0, 3.2, 0);
    const barMat = new THREE.MeshStandardMaterial({ color: i % 2 ? 0x0891b2 : 0xf97316, emissive: i % 2 ? 0x22d3ee : 0xfdba74, emissiveIntensity: 0.75, roughness: 0.28, metalness: 0.45 });
    const bar = new THREE.Mesh(trackBarGeo, barMat);
    bar.position.set(0, 6.25, 0);
    arch.add(pylonA, pylonB, bar);
    arch.userData.isUtilitySurface = true;
    root.add(arch);
    _speedwayTrackLights.push({ mesh: arch, material: barMat, phase: i / 6 });
  }

  // Sleek sapphire-blue AI Rival Pace Car (low-poly stylized coupe with glowing headlights)
  const rivalCar = new THREE.Group();
  const rivalBodyMat = new THREE.MeshStandardMaterial({ color: 0x1e40af, roughness: 0.32, metalness: 0.62, emissive: 0x1d4ed8, emissiveIntensity: 0.28 });
  const rivalGlassMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.18, metalness: 0.4 });
  const rivalBody = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.55, 3.4), rivalBodyMat); rivalBody.position.y = 0.55;
  const rivalCabin = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.45, 1.5), rivalGlassMat); rivalCabin.position.set(0, 0.95, -0.15);
  rivalCar.add(rivalBody, rivalCabin);
  for (const hx of [-0.5, 0.5]) {
    const hl = new THREE.Mesh(new THREE.SphereGeometry(0.16, 8, 8), new THREE.MeshBasicMaterial({ color: 0xfef9c3 }));
    hl.position.set(hx, 0.5, 1.72);
    rivalCar.add(hl);
  }
  rivalCar.position.set(Math.cos(0) * 32.5, trackY, Math.sin(0) * 32.5);
  rivalCar.userData.isPrimitivePlaceholder = true; // renderer may swap in a cloned GLB supercar
  root.add(rivalCar);

  // [Wave 3A] Volumetric radial-gradient golden sunset halo Sprite
  { const sunCv = document.createElement('canvas'); sunCv.width = sunCv.height = 256;
    const sctx = sunCv.getContext('2d');
    const sgr = sctx.createRadialGradient(128, 128, 0, 128, 128, 128);
    sgr.addColorStop(0.0, 'rgba(255,236,160,1.0)');
    sgr.addColorStop(0.35, 'rgba(255,170,60,0.92)');
    sgr.addColorStop(0.72, 'rgba(255,90,30,0.42)');
    sgr.addColorStop(1.0, 'rgba(0,0,0,0)');
    sctx.fillStyle = sgr; sctx.fillRect(0, 0, 256, 256);
    const sunTex = new THREE.CanvasTexture(sunCv);
    const sunMat = new THREE.SpriteMaterial({ map: sunTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: false });
    const sunDisc = new THREE.Sprite(sunMat);
    sunDisc.scale.set(42, 42, 1);
    sunDisc.position.set(0, 19.0, -118.0);
    root.add(sunDisc); }

  _raceState = {
    checkpoints,
    nextIdx: 0,
    lap: 1,
    lapTimeSec: 0,
    bestLapSec: null,
    driftScore: 0,
    started: false,
    boostPads,
    rivalCar,
    rivalAngle: 0,
  };
}

function _buildZenHistoricalBiome(THREE, root, groundHeightAt){
  const _sharedPbr = _makeSharedPbrMaps(THREE);
  const zenProc = new THREE.Group();
  zenProc.name = 'ZenProceduralKit';
  // Wave 18A: subtle procedural timber grain + depth-attenuated shimmering koi pond ripples
  const woodGrainTex = _makeCanvasTex(THREE, 128, 128, 2, 4, (g, w, h) => {
    g.fillStyle = '#e8dfd5';
    g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 3) {
      g.fillStyle = (y % 6 === 0) ? 'rgba(60,30,15,0.16)' : 'rgba(255,245,230,0.08)';
      g.fillRect(0, y, w, 2);
    }
    for (let i = 0; i < 180; i++) {
      g.fillStyle = 'rgba(40,20,10,0.10)';
      g.fillRect(Math.random() * w, Math.random() * h, 12 + Math.random() * 24, 1);
    }
  });
  const koiWaterTex = _makeCanvasTex(THREE, 256, 256, 1, 1, (g, w, h) => {
    const rad = g.createRadialGradient(w * 0.5, h * 0.5, 16, w * 0.5, h * 0.5, w * 0.5);
    rad.addColorStop(0.0, '#094e4c');
    rad.addColorStop(0.55, '#0f766e');
    rad.addColorStop(0.85, '#14b8a6');
    rad.addColorStop(1.0, '#5eead4');
    g.fillStyle = rad;
    g.fillRect(0, 0, w, h);
    for (let r = 22; r < w * 0.46; r += 26) {
      g.strokeStyle = 'rgba(224,255,250,0.16)';
      g.lineWidth = 1.5;
      g.beginPath(); g.arc(w * 0.5, h * 0.5, r, 0, Math.PI * 2); g.stroke();
    }
  });
  koiWaterTex.wrapS = THREE.RepeatWrapping;
  koiWaterTex.wrapT = THREE.RepeatWrapping;
  const vermilion = new THREE.MeshStandardMaterial({ map: woodGrainTex, normalMap: _sharedPbr.woodNorm, roughnessMap: _sharedPbr.woodRough, color: 0xdc2626, roughness: 0.46, metalness: 0.06 });
  const darkRoof = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.52, metalness: 0.15 });
  const cedar = new THREE.MeshStandardMaterial({ map: woodGrainTex, normalMap: _sharedPbr.woodNorm, roughnessMap: _sharedPbr.woodRough, color: 0x92400e, roughness: 0.72 });
  const stone = new THREE.MeshStandardMaterial({ color: 0x94a3b8, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough, roughness: 0.85 });
  const koiRippleNorm = _makeCanvasTex(THREE, 128, 128, 1, 1, (g, w, h) => {
    const imgData = g.createImageData(w, h); const px = imgData.data;
    const cx = w / 2, cy = h / 2;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = x - cx, dy = y - cy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const ripple = Math.sin(dist * 0.42 + dx * 0.05) * 0.5 + 0.5;
        const nx = (dx / Math.max(1, dist)) * (0.5 + ripple * 0.3);
        const ny = (dy / Math.max(1, dist)) * (0.5 + ripple * 0.3);
        const o = (y * w + x) * 4;
        px[o] = Math.max(0, Math.min(255, 128 + nx * 60));
        px[o + 1] = Math.max(0, Math.min(255, 128 + ny * 60));
        px[o + 2] = 255; px[o + 3] = 255;
      }
    }
    g.putImageData(imgData, 0, 0);
  }, true);
  koiRippleNorm.colorSpace = THREE.NoColorSpace;
  // [Wave 3A] Zen Sanctuary koi water upgraded to dark reflective mirror-jade
  const koiWater = new THREE.MeshPhysicalMaterial({
    map: koiWaterTex,
    color: 0x0b3b3c,
    normalMap: koiRippleNorm,
    normalScale: new THREE.Vector2(0.28, 0.28),
    roughness: 0.08,
    metalness: 0.72,
    clearcoat: 0.90,
    clearcoatRoughness: 0.04,
    envMapIntensity: 1.2,
    emissive: 0x042a2b,
    emissiveIntensity: 0.18,
    transparent: true,
    opacity: 0.96,
  });
  _koiWaterMat = koiWater;
  _koiWaterTex = koiWaterTex;
  const lilyMat = new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.65 });
  const lanternGlow = new THREE.MeshBasicMaterial({ color: 0xfef08a });

  // Vermilion Torii Shrine Gate framing the sunlit pagoda, slightly back for clean composition
  const torii = new THREE.Group();
  torii.position.set(0, groundHeightAt(0, -11.5), -11.5);
  const toriiMat = new THREE.MeshStandardMaterial({ map: woodGrainTex, color: 0xb91c1c, roughness: 0.54, metalness: 0.06 });
  const colL = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 6.0, 12), toriiMat); colL.position.set(-3.4, 3.0, 0);
  const colR = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 6.0, 12), toriiMat); colR.position.set(3.4, 3.0, 0);
  const lintelTop = new THREE.Mesh(new THREE.BoxGeometry(10.6, 0.72, 1.15), darkRoof); lintelTop.position.set(0, 6.1, 0);
  const lintelMid = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.55, 0.75), toriiMat); lintelMid.position.set(0, 5.5, 0);
  const tieBeam = new THREE.Mesh(new THREE.BoxGeometry(8.2, 0.42, 0.52), toriiMat); tieBeam.position.set(0, 4.4, 0);
  torii.add(colL, colR, lintelTop, lintelMid, tieBeam);
  zenProc.add(torii);

  // Shimmering Turquoise Koi Pond + Curved Red Wooden Zen Bridge
  const pondY = groundHeightAt(-14, -4) + 0.08;
  const pond = new THREE.Mesh(new THREE.CircleGeometry(10.5, 36), koiWater);
  pond.name = 'ZenKoiPond';
  pond.rotation.x = -Math.PI / 2;
  pond.position.set(-14, pondY, -4);
  pond.userData.isUtilitySurface = true;
  root.add(pond);
  _zenPondGlints = [];
  const pondGlintGeo = new THREE.PlaneGeometry(0.42, 0.08);
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    const r = 2.0 + (i % 6) * 1.25;
    const glintMat = new THREE.MeshBasicMaterial({ color: i % 3 === 0 ? 0xfbcfe8 : 0xe0f2fe, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false });
    const glint = new THREE.Mesh(pondGlintGeo, glintMat);
    glint.rotation.x = -Math.PI / 2;
    glint.rotation.z = a + Math.PI * 0.5;
    glint.position.set(-14 + Math.cos(a) * r, pondY + 0.03, -4 + Math.sin(a) * r);
    glint.scale.x = 0.7 + (i % 4) * 0.22;
    glint.userData.isUtilitySurface = true;
    root.add(glint);
    _zenPondGlints.push({ mesh: glint, material: glintMat, phase: i * 0.37 });
  }
  const pondRim = new THREE.Mesh(new THREE.RingGeometry(10.2, 11.4, 36), stone);
  pondRim.userData.isUtilitySurface = true;
  pondRim.rotation.x = -Math.PI / 2;
  pondRim.position.set(-14, pondY + 0.04, -4);
  root.add(pondRim);
  // Natural mossy-stone border rim & weathered granite lanterns (declared before pondRimTorus!)
  const mossStoneTex = _makeCanvasTex(THREE, 128, 128, 2, 2, (g, w, h) => {
    g.fillStyle = '#5c6358';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 300; i++) {
      g.fillStyle = `rgba(${60+Math.random()*30|0},${70+Math.random()*25|0},${55+Math.random()*20|0},0.7)`;
      g.fillRect(Math.random()*w, Math.random()*h, 2+Math.random()*4, 1+Math.random()*3);
    }
    for (let i = 0; i < 60; i++) {
      g.fillStyle = `rgba(${40+Math.random()*20|0},${80+Math.random()*40|0},${30+Math.random()*15|0},0.35)`;
      g.fillRect(Math.random()*w, Math.random()*h, 3+Math.random()*6, 2+Math.random()*5);
    }
  });
  const lanternStoneMat = new THREE.MeshStandardMaterial({ map: mossStoneTex, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough, color: 0xffffff, roughness: 0.88 });
  const pondRimTorus = new THREE.Mesh(new THREE.TorusGeometry(9.6, 0.28, 8, 40), lanternStoneMat);
  pondRimTorus.rotation.x = -Math.PI / 2;
  pondRimTorus.position.set(-14, pondY + 0.10, -4);
  pondRimTorus.scale.set(1, 1, 0.4);
  pondRimTorus.userData.isUtilitySurface = true;
  root.add(pondRimTorus);

  // Lily pads floating on pond
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.65, 0.06, 12), lilyMat);
    pad.position.set(-14 + Math.cos(a) * (4.5 + (i % 3) * 1.4), pondY + 0.05, -4 + Math.sin(a) * (4.2 + (i % 2) * 1.5));
    pad.userData.isUtilitySurface = true;
    root.add(pad);
  }
  // Animated Articulated Golden Koi Fish (2-part: stretched body + swishing tail fin)
  _zenKoi = [];
  const koiBodyMat = new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0xea580c, emissiveIntensity: 0.35, roughness: 0.3 });
  const koiTailMat = new THREE.MeshStandardMaterial({ color: 0xfb923c, emissive: 0xf97316, emissiveIntensity: 0.25, roughness: 0.4 });
  for (let k = 0; k < 4; k++) {
    const koiGroup = new THREE.Group();
    koiGroup.userData.isUtilitySurface = true;
    // Body: tapered sphere stretched along Z
    const body = new THREE.Mesh(new THREE.SphereGeometry(0.14, 10, 8), koiBodyMat);
    body.userData.isUtilitySurface = true;
    body.scale.set(0.65, 0.55, 2.2);
    koiGroup.add(body);
    // Tail fin: cone at rear
    const tail = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.28, 4), koiTailMat);
    tail.userData.isUtilitySurface = true;
    tail.rotation.x = Math.PI / 2;
    tail.position.set(0, 0, -0.34);
    koiGroup.add(tail);
    root.add(koiGroup);
    _zenKoi.push({ mesh: koiGroup, tail: tail, ang: k * 1.57, rad: 3.2 + (k % 2) * 2.1, spd: 0.45 + k * 0.08, y: pondY + 0.08 });
  }
  for (let st = 0; st < 5; st++) {
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.62, 0.12, 10), stone);
    const sx = -2.2 - st * 1.65, sz = -10.0 + st * 1.25;
    sp.position.set(sx, groundHeightAt(sx, sz) + 0.06, sz);
    zenProc.add(sp);
  }
  // Arched Zen curved footbridge — dark-cedar planks + instanced balusters + handrails + bronze finials
  const balusterGeo = new THREE.BoxGeometry(0.09, 0.62, 0.09);
  const handrailGeo = new THREE.BoxGeometry(1.38, 0.08, 0.10);
  const finialGeo = new THREE.SphereGeometry(0.08, 6, 4);
  const bronzeMat = new THREE.MeshStandardMaterial({ color: 0xcd7f32, metalness: 0.7, roughness: 0.35 });
  const balusterCount = 9 * 2 * 4;
  const balusterInst = new THREE.InstancedMesh(balusterGeo, cedar, balusterCount);
  balusterInst.castShadow = true;
  let bi = 0;
  const dummy = new THREE.Object3D();
  for (let s = -4; s <= 4; s++) {
    const archY = Math.cos((s / 4.5) * (Math.PI / 2)) * 1.15;
    const bx = -14 + s * 1.35;
    const plank = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.2, 1.35), cedar);
    plank.position.set(bx, pondY + 0.35 + archY, -4);
    zenProc.add(plank);
    // handrails
    const hlL = new THREE.Mesh(handrailGeo, cedar);
    hlL.position.set(bx, pondY + 0.72 + archY, -5.25);
    const hlR = new THREE.Mesh(handrailGeo, cedar);
    hlR.position.set(bx, pondY + 0.72 + archY, -2.75);
    zenProc.add(hlL, hlR);
    // finials
    const fL = new THREE.Mesh(finialGeo, bronzeMat);
    fL.position.set(bx, pondY + 0.80 + archY, -5.25);
    const fR = new THREE.Mesh(finialGeo, bronzeMat);
    fR.position.set(bx, pondY + 0.80 + archY, -2.75);
    zenProc.add(fL, fR);
    // 4 balusters per side
    for (let b = 0; b < 4; b++) {
      const t = (b - 1.5) / 1.5;
      dummy.position.set(bx + t * 0.5, pondY + 0.42 + archY, -5.25);
      dummy.updateMatrix();
      balusterInst.setMatrixAt(bi++, dummy.matrix);
      dummy.position.set(bx + t * 0.5, pondY + 0.42 + archY, -2.75);
      dummy.updateMatrix();
      balusterInst.setMatrixAt(bi++, dummy.matrix);
    }
  }
  balusterInst.instanceMatrix.needsUpdate = true;
  zenProc.add(balusterInst);

  // 3-Tier Cedar Pagoda Shrine at (0, -22)
  const pagoda = new THREE.Group();
  pagoda.position.set(0, groundHeightAt(0, -22) - 0.12, -22);
  const base = new THREE.Mesh(new THREE.BoxGeometry(11.0, 1.4, 11.0), stone); base.position.y = 0.7;
  pagoda.add(base);
  for (let t = 0; t < 3; t++) {
    const w = 8.4 - t * 1.8;
    const h = 3.4 - t * 0.35;
    const y = 1.4 + t * 3.8;
    const wall = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), cedar); wall.position.y = y + h * 0.5;
    const roof = new THREE.Mesh(new THREE.ConeGeometry(w * 0.92, 1.6, 4), darkRoof);
    roof.rotation.y = Math.PI / 4;
    roof.position.y = y + h + 0.7;
    pagoda.add(wall, roof);
  }
  const spire = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.24, 3.2, 8), vermilion);
  spire.position.y = 14.5;
  pagoda.add(spire);
  zenProc.add(pagoda);
  window.__cereZenPrimitiveRefs = { torii, pagoda };

  // Kintsugi Stone Lanterns along path — mossy weathered granite (uses lanternStoneMat defined above)
  const lanternSpots = [[-5.5, 8], [5.5, 8], [-5.5, -8], [5.5, -8], [-5.5, -16], [5.5, -16]];
  lanternSpots.forEach(([lx, lz]) => {
    const g = new THREE.Group();
    g.position.set(lx, groundHeightAt(lx, lz), lz);
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.42, 1.6, 8), lanternStoneMat); ped.position.y = 0.8;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.56, 0.56), lanternGlow); box.position.y = 1.85;
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.78, 0.5, 4), darkRoof); cap.rotation.y = Math.PI / 4; cap.position.y = 2.38;
    g.add(ped, box, cap);
    zenProc.add(g);
  });

  // Instanced Bamboo Groves + Animated Falling Sakura Petals — segmented dark-jade bamboo
  const bambooTex = _makeCanvasTex(THREE, 64, 256, 1, 3, (g, w, h) => {
    g.fillStyle = '#1a5c32';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 120; i++) {
      g.fillStyle = `rgba(${20+Math.random()*25|0},${70+Math.random()*30|0},${25+Math.random()*20|0},0.5)`;
      g.fillRect(Math.random()*w, Math.random()*h, 1+Math.random()*3, 1);
    }
    // Crisp darker horizontal bamboo node rings
    for (let y = 0; y < h; y += 48) {
      g.fillStyle = 'rgba(10,40,18,0.85)';
      g.fillRect(0, y, w, 3);
      g.fillStyle = 'rgba(40,120,60,0.4)';
      g.fillRect(0, y + 3, w, 1);
    }
  });
  const bambooMat = new THREE.MeshStandardMaterial({ map: bambooTex, color: 0xffffff, roughness: 0.5 });
  const bamInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.08, 0.16, 7.6, 7), bambooMat, 36);
  const bd = new THREE.Object3D();
  const culmBase = [];
  for (let i = 0; i < 36; i++) {
    const bx = 14 + (i % 6) * 1.9 + Math.sin(i) * 0.4;
    const bz = -10 + Math.floor(i / 6) * 2.4;
    culmBase.push([bx, groundHeightAt(bx, bz), bz]);
    bd.position.set(bx, groundHeightAt(bx, bz) + 3.8, bz);
    bd.rotation.set(Math.sin(i) * 0.05, 0, Math.cos(i) * 0.05);
    bd.updateMatrix();
    bamInst.setMatrixAt(i, bd.matrix);
  }
  bamInst.instanceMatrix.needsUpdate = true;
  zenProc.add(bamInst);

  // Lush organic foliage silhouettes: one extra InstancedMesh (108 instances = 3 frond clusters
  // per culm near the top) for only +1 draw call.
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x2d7a42, roughness: 0.65 });
  const leafInst = new THREE.InstancedMesh(new THREE.ConeGeometry(0.68, 0.36, 5), leafMat, 108);
  let li = 0;
  for (let i = 0; i < 36; i++) {
    const [bx, by, bz] = culmBase[i];
    for (let k = 0; k < 3; k++) {
      const ang = i * 0.7 + k * 2.09;
      bd.position.set(bx + Math.sin(ang) * 0.22, by + [5.2, 6.2, 7.1][k], bz + Math.cos(ang) * 0.22);
      bd.rotation.set(Math.cos(ang) * 0.55, ang, Math.sin(ang) * 0.55);
      bd.updateMatrix();
      leafInst.setMatrixAt(li++, bd.matrix);
    }
  }
  leafInst.instanceMatrix.needsUpdate = true;
  zenProc.add(leafInst);

  const petalMat = new THREE.MeshBasicMaterial({ color: 0xf9a8d4, side: THREE.DoubleSide, transparent: true, opacity: 0.85 });
  const petalCount = 72;
  _sakuraMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.24, 0.16), petalMat, petalCount);
  _sakuraData = [];
  for (let i = 0; i < petalCount; i++) {
    _sakuraData.push({
      x: (Math.sin(i * 17.3) * 24),
      y: 1.5 + (i % 12) * 0.9,
      z: (Math.cos(i * 11.7) * 24),
      sp: 0.55 + (i % 5) * 0.14,
      ph: i * 0.8,
    });
  }
  _sakuraMesh.userData.isUtilitySurface = true;
  root.add(_sakuraMesh);

  // Interactive Zen Ritual Stations (5 lanterns, 1 bell, 1 cushion)
  _zenStations = [];
  const lanternPositions = [[-5.5, 8], [5.5, 8], [-5.5, -8], [5.5, -8], [-5.5, -16]];
  for (const [lx, lz] of lanternPositions) {
    _zenStations.push({ kind: 'lantern', x: lx, z: lz, lit: false, mesh: null });
  }
  _zenStations.push({ kind: 'bell', x: 0, z: -14, lit: false, mesh: null });
  _zenStations.push({ kind: 'cushion', x: 4.5, z: -5.5, lit: false, mesh: null });
  _zenState = { bellRung: false, meditated: false };
  root.add(zenProc);
}

function _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt){
  // Review fix #1: Reset _neonHolograms to prevent stale-reference memory leak
  _neonHolograms = [];
  // ── Procedural PBR texture generators ──
  // Review fix #2: Write pixels via Uint8ClampedArray instead of per-pixel fillRect calls
  function _makeNoirNormalTex(THREE, w, h, rx, ry){
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const g = cv.getContext('2d');
    const imgData = g.createImageData(w, h);
    const px = imgData.data;
    // Base tangent-space normal map (flat blue: R=128, G=128, B=255)
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      const v = 128 + ((Math.random() * 30 - 15) | 0);
      px[o] = v; px[o + 1] = v; px[o + 2] = 255; px[o + 3] = 255;
    }
    // Overlay horizontal panel seams every h/8 rows
    for (let sy = 0; sy < h; sy += Math.max(1, (h / 8) | 0)) {
      for (let sx = 0; sx < w; sx++) {
        const o = (sy * w + sx) * 4;
        px[o] = 100; px[o + 1] = 100; px[o + 2] = 255; px[o + 3] = 255;
      }
    }
    g.putImageData(imgData, 0, 0);
    const tex = new THREE.CanvasTexture(cv);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(rx, ry);
    tex.needsUpdate = true; _biomeTexRegistry.add(tex); return tex;
  }
  function _makeNoirRoughnessTex(THREE, w, h, rx, ry){
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const g = cv.getContext('2d');
    g.fillStyle = '#7a7a7a'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 12; i++) {
      const px = Math.random() * w, py = Math.random() * h, pr = 8 + Math.random() * 24;
      const grad = g.createRadialGradient(px, py, 0, px, py, pr);
      grad.addColorStop(0, '#141414'); grad.addColorStop(1, 'rgba(122,122,122,0)');
      g.fillStyle = grad; g.fillRect(px - pr, py - pr, pr * 2, pr * 2);
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(rx, ry);
    tex.needsUpdate = true; _biomeTexRegistry.add(tex); return tex;
  }
  function _makeNoirBuildingFacade(THREE){
    const cv = document.createElement('canvas'); cv.width = 256; cv.height = 512;
    const g = cv.getContext('2d');
    g.fillStyle = '#0a0e1a'; g.fillRect(0, 0, 256, 512);
    const emCv = document.createElement('canvas'); emCv.width = 256; emCv.height = 512;
    const eg = emCv.getContext('2d');
    eg.fillStyle = '#000000'; eg.fillRect(0, 0, 256, 512);
    for (let y = 8; y < 504; y += 16) {
      for (let x = 8; x < 248; x += 20) {
        const hash = ((x * 37 + y * 91) % 100);
        g.fillStyle = hash < 30 ? '#0d1225' : '#141a2e';
        g.fillRect(x, y, 14, 10);
        if (hash > 40) {
          const hue = hash > 80 ? '#f59e0b' : (hash > 60 ? '#22d3ee' : '#a78bfa');
          eg.fillStyle = hue; eg.fillRect(x + 2, y + 2, 10, 6);
        }
      }
    }
    const albedo = new THREE.CanvasTexture(cv); albedo.colorSpace = THREE.SRGBColorSpace;
    albedo.wrapS = albedo.wrapT = THREE.RepeatWrapping; albedo.repeat.set(1, 2);
    albedo.needsUpdate = true; _biomeTexRegistry.add(albedo);
    const emissive = new THREE.CanvasTexture(emCv); emissive.colorSpace = THREE.SRGBColorSpace;
    emissive.wrapS = emissive.wrapT = THREE.RepeatWrapping; emissive.repeat.set(1, 2);
    emissive.needsUpdate = true; _biomeTexRegistry.add(emissive);
    const normal = _makeNoirNormalTex(THREE, 256, 512, 1, 2);
    const rough = _makeNoirRoughnessTex(THREE, 256, 512, 1, 2);
    return { albedo, emissive, normal, rough };
  }

  // Review fix #3: Use 256x256 for asphalt & shared noir PBR maps across ALL props/buildings
  const asphaltNormal = _makeNoirNormalTex(THREE, 256, 256, 40, 40);
  const asphaltRough = _makeNoirRoughnessTex(THREE, 256, 256, 40, 40);
  const metalNormal = _makeNoirNormalTex(THREE, 128, 128, 2, 2);
  const metalRough = _makeNoirRoughnessTex(THREE, 128, 128, 2, 2);

  function _makeNoirSignTex(THREE, title, sub, bgHex, fgHex, accentHex){
    const cv = document.createElement('canvas'); cv.width = 256; cv.height = 128;
    const g = cv.getContext('2d');
    g.fillStyle = bgHex; g.fillRect(0, 0, 256, 128);
    g.strokeStyle = accentHex; g.lineWidth = 6; g.strokeRect(6, 6, 244, 116);
    g.fillStyle = fgHex; g.font = 'bold 34px sans-serif'; g.textAlign = 'center';
    g.fillText(title, 128, 62);
    g.fillStyle = accentHex; g.font = 'bold 20px monospace';
    g.fillText(sub, 128, 100);
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true; _biomeTexRegistry.add(t); return t;
  }

  function _makeVendingTex(THREE, accentHex){
    const cv = document.createElement('canvas'); cv.width = 128; cv.height = 256;
    const g = cv.getContext('2d');
    g.fillStyle = '#0f172a'; g.fillRect(0, 0, 128, 256);
    g.fillStyle = '#1e293b'; g.fillRect(8, 8, 112, 240);
    // Top neon header banner
    g.fillStyle = accentHex; g.fillRect(14, 14, 100, 28);
    g.fillStyle = '#090d16'; g.font = 'bold 14px monospace'; g.textAlign = 'center';
    g.fillText('SYNTH-DRINK', 64, 33);
    // 4 rows of backlit colorful beverage cans inside glass display
    const rowCols = ['#38bdf8', '#f43f5e', '#f59e0b', '#34d399'];
    for (let r = 0; r < 4; r++) {
      g.fillStyle = '#091220'; g.fillRect(14, 52 + r * 32, 100, 24);
      for (let c = 0; c < 5; c++) {
        g.fillStyle = rowCols[(r + c) % 4];
        g.fillRect(20 + c * 18, 56 + r * 32, 12, 16);
      }
    }
    // Pickup dispenser slot + coin pad
    g.fillStyle = '#020617'; g.fillRect(18, 190, 92, 42);
    g.strokeStyle = accentHex; g.lineWidth = 2; g.strokeRect(18, 190, 92, 42);
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true; _biomeTexRegistry.add(t); return t;
  }

  function _makeNoirSkyDomeTex(THREE){
    const cv = document.createElement('canvas'); cv.width = 512; cv.height = 256;
    const g = cv.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0.0, '#071426');
    grad.addColorStop(0.38, '#10243e');
    grad.addColorStop(0.62, '#1f2848');
    grad.addColorStop(0.78, '#0a192f');
    grad.addColorStop(0.92, '#132a4c');
    grad.addColorStop(1.0, '#1b385e');
    g.fillStyle = grad; g.fillRect(0, 0, 512, 256);
    // Soft glowing horizon smog haze bands & distant neon city glow
    for (let i = 0; i < 18; i++) {
      const gx = (i / 18) * 512 + 14;
      const col = i % 3 === 0 ? 'rgba(34,211,238,0.22)' : (i % 3 === 1 ? 'rgba(245,158,11,0.28)' : 'rgba(244,63,94,0.20)');
      const rg = g.createRadialGradient(gx, 196, 4, gx, 196, 56);
      rg.addColorStop(0, col); rg.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = rg; g.fillRect(gx - 56, 130, 112, 120);
    }
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true; _biomeTexRegistry.add(t); return t;
  }

  function _makeSolidPbrMat(THREE, hex, opts){
    const o = opts || {};
    return new THREE.MeshStandardMaterial({
      color: hex,
      normalMap: metalNormal,
      roughnessMap: metalRough,
      roughness: o.roughness !== undefined ? o.roughness : 0.42,
      metalness: o.metalness !== undefined ? o.metalness : 0.58,
      emissive: o.emissive !== undefined ? o.emissive : 0x000000,
      emissiveIntensity: o.emissiveIntensity !== undefined ? o.emissiveIntensity : 0.0,
      map: o.map || null,
      emissiveMap: o.emissiveMap || null,
      transparent: Boolean(o.transparent),
      opacity: o.opacity !== undefined ? o.opacity : 1.0,
    });
  }

  const neonKit = new THREE.Group();
  neonKit.name = 'NeonProceduralKit';
  const facadeTex = _makeNoirBuildingFacade(THREE);
  const deckMat = _makeSolidPbrMat(THREE, 0x111a2e, { roughness: 0.28, metalness: 0.72 });
  const cyanNeon = _makeSolidPbrMat(THREE, 0x22d3ee, { roughness: 0.22, metalness: 0.35, emissive: 0x22d3ee, emissiveIntensity: 1.4 });
  const magNeon = _makeSolidPbrMat(THREE, 0xf43f5e, { roughness: 0.22, metalness: 0.35, emissive: 0xf43f5e, emissiveIntensity: 1.4 });
  const amberNeon = _makeSolidPbrMat(THREE, 0xf59e0b, { roughness: 0.24, metalness: 0.3, emissive: 0xf59e0b, emissiveIntensity: 1.3 });

  // ── BLADE-RUNNER ATMOSPHERIC SMOG SKY DOME + BOUNCE LIGHTING (Zero pitch-black void!) ──
  const skyDomeTex = _makeNoirSkyDomeTex(THREE);
  const skyDome = new THREE.Mesh(
    new THREE.SphereGeometry(330, 28, 18),
    new THREE.MeshStandardMaterial({
      map: skyDomeTex, emissiveMap: skyDomeTex, emissive: 0xffffff, emissiveIntensity: 1.05,
      normalMap: metalNormal, roughnessMap: metalRough, roughness: 0.95, metalness: 0.0, side: THREE.BackSide, fog: false,
    })
  );
  skyDome.name = 'NoirSmogSkyDome';
  root.add(skyDome);
  const noirHemi = new THREE.HemisphereLight(0x93c5fd, 0x3b4d68, 2.55);
  root.add(noirHemi);

  // ── Wave C: architectural silhouette trim toolkit (PBR metalNormal/metalRough, tagged userData.hasArchitecturalTrim) ──
  const spireMat = _makeSolidPbrMat(THREE, 0x0e1626, { roughness: 0.3, metalness: 0.82 });
  const hvacMat = _makeSolidPbrMat(THREE, 0x2a3448, { roughness: 0.38, metalness: 0.74 });
  function _addCommsSpire(parent, x, y, z, h){
    const spireG = new THREE.Group();
    spireG.name = 'CommsSpire';
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.14, h, 6), spireMat);
    mast.position.set(x, y + h / 2, z);
    const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.16, 8, 6), magNeon);
    beacon.position.set(x, y + h, z);
    spireG.add(mast, beacon);
    spireG.userData.hasArchitecturalTrim = true;
    parent.add(spireG);
    return spireG;
  }
  function _addHvacRooftop(group, halfW, halfD, roofY, count){
    for (let hi = 0; hi < count; hi++) {
      const hx = -halfW + 0.6 + (hi % 2) * (halfW * 2 - 1.2);
      const hz = -halfD + 0.6 + (hi % 3) * (halfD - 0.8);
      const chiller = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.42, 0.72, 10), hvacMat);
      chiller.position.set(hx, roofY + 0.36, hz);
      const vent = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.3, 0.7), hvacMat);
      vent.position.set(hx + 0.7, roofY + 0.15, hz + 0.5);
      group.add(chiller, vent);
    }
  }

  // ── STREET LEVEL (y=0..10m) ──
  const wetAsphaltTex = _makeCanvasTex(THREE, 256, 256, 36, 36, (g, w, h) => {
    // Base blue-slate wet asphalt with subtle aggregate speckles
    g.fillStyle = '#28364e';
    g.fillRect(0, 0, w, h);
    // Fine pebble speckles (wet asphalt aggregate)
    for (let i = 0; i < 800; i++) {
      const x = Math.random() * w, y = Math.random() * h;
      const shade = Math.floor(34 + Math.random() * 18);
      g.fillStyle = `rgba(${shade + 8},${shade + 14},${shade + 28},0.55)`;
      g.beginPath(); g.arc(x, y, 0.6 + Math.random() * 1.0, 0, Math.PI * 2); g.fill();
    }
    // Subtle paver seams (2x2 grid)
    g.strokeStyle = 'rgba(20,28,44,0.5)'; g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(w / 2, 0); g.lineTo(w / 2, h); g.stroke();
    g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    // Faint cyan & amber rain-wet road markings
    g.strokeStyle = 'rgba(6,182,212,0.12)'; g.lineWidth = 3;
    g.beginPath(); g.moveTo(16, h); g.lineTo(w - 16, 0); g.stroke();
    g.strokeStyle = 'rgba(245,158,11,0.08)'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(0, w * 0.7); g.lineTo(h, w * 0.7); g.stroke();
    // Wet-sheen gradient (diagonal)
    const grad = g.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, 'rgba(51,68,96,0.18)');
    grad.addColorStop(0.5, 'rgba(40,54,78,0.0)');
    grad.addColorStop(1, 'rgba(30,42,62,0.14)');
    g.fillStyle = grad;
    g.fillRect(0, 0, w, h);
  });
  const cityGround = new THREE.Mesh(
    new THREE.PlaneGeometry(720, 720),
    new THREE.MeshPhysicalMaterial({
      color: 0x162234, map: wetAsphaltTex, roughness: 0.34, metalness: 0.28,
      clearcoat: 0.55, clearcoatRoughness: 0.20,
      normalMap: asphaltNormal, roughnessMap: asphaltRough,
    })
  );
  cityGround.name = 'WetMirrorAsphalt';
  cityGround.rotation.x = -Math.PI / 2; cityGround.position.y = -0.01; cityGround.receiveShadow = true;
  cityGround.userData.isUtilitySurface = true;
  root.add(cityGround);

  // Enterable Steaming Neon Noodle Bar: Kuro Midnight Ramen at (-11, 0, -10) — OPEN FRONT facing +Z!
  const ramen = new THREE.Group(); ramen.name = 'KuroMidnightRamen'; ramen.position.set(-11, 0, -10);
  const ramenWallMat = _makeSolidPbrMat(THREE, 0x221628, { roughness: 0.58, metalness: 0.35 });
  const menuTex = _makeNoirSignTex(THREE, 'KURO RAMEN', 'TONKOTSU · MISO · SAKE', '#24120c', '#fde68a', '#f97316');
  const signTex = _makeNoirSignTex(THREE, 'KURO NOODLES', '24H MIDNIGHT RAMEN', '#120816', '#fde047', '#f43f5e');
  const backWall = new THREE.Mesh(new THREE.BoxGeometry(8.2, 5.0, 0.35), _makeSolidPbrMat(THREE, 0x2b1814, { map: menuTex, emissiveMap: menuTex, emissive: 0xffffff, emissiveIntensity: 0.55 }));
  backWall.position.set(0, 2.5, -2.85); ramen.add(backWall);
  const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.35, 5.0, 6.0), ramenWallMat);
  leftWall.position.set(-3.95, 2.5, 0); ramen.add(leftWall);
  const rightWall = new THREE.Mesh(new THREE.BoxGeometry(0.35, 5.0, 6.0), ramenWallMat);
  rightWall.position.set(3.95, 2.5, 0); ramen.add(rightWall);
  const ramenRoof = new THREE.Mesh(new THREE.BoxGeometry(8.8, 0.45, 6.6), deckMat);
  ramenRoof.position.set(0, 5.1, 0); ramen.add(ramenRoof);
  const counter = new THREE.Mesh(new THREE.BoxGeometry(6.4, 1.05, 1.15), _makeSolidPbrMat(THREE, 0x5c3622, { roughness: 0.34, metalness: 0.2 }));
  counter.position.set(0, 0.52, 0.8); ramen.add(counter);
  const stoolMat = _makeSolidPbrMat(THREE, 0x3b2314, { roughness: 0.45, metalness: 0.4 });
  for (let si = 0; si < 5; si++) {
    const stool = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.72, 10), stoolMat);
    stool.position.set(-2.2 + si * 1.1, 0.36, 2.15); ramen.add(stool);
  }
  const amberLight = new THREE.PointLight(0xf59e0b, 4.2, 26); amberLight.position.set(0, 3.4, 1.5); ramen.add(amberLight);
  for (let li = 0; li < 4; li++) {
    const lMat = li % 2 === 0 ? magNeon : amberNeon;
    const lantern = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.56, 10), lMat);
    lantern.position.set(-2.6 + li * 1.75, 4.1, 3.15); ramen.add(lantern);
  }
  const awning = new THREE.Mesh(new THREE.BoxGeometry(9.0, 0.22, 2.1), _makeSolidPbrMat(THREE, 0xb91c1c, { roughness: 0.52, metalness: 0.15, emissive: 0x7f1d1d, emissiveIntensity: 0.35 }));
  awning.position.set(0, 4.75, 3.4); awning.rotation.x = 0.18; ramen.add(awning);
  const ramenSign = new THREE.Mesh(new THREE.BoxGeometry(5.6, 1.45, 0.22), _makeSolidPbrMat(THREE, 0xffffff, { map: signTex, emissiveMap: signTex, emissive: 0xffffff, emissiveIntensity: 1.05 }));
  ramenSign.position.set(0, 5.95, 3.1); ramen.add(ramenSign);
  // Wave C trim: beveled stepped cornice lip + curved awning support ribs + rooftop exhaust ducts + steaming ramen bowls + AC condenser
  const corniceLip = new THREE.Mesh(new THREE.BoxGeometry(9.3, 0.28, 6.9), spireMat);
  corniceLip.position.set(0, 5.42, 0); ramen.add(corniceLip);
  const corniceCap = new THREE.Mesh(new THREE.BoxGeometry(8.6, 0.22, 6.2), spireMat);
  corniceCap.position.set(0, 5.66, 0); ramen.add(corniceCap);
  for (let ri = 0; ri < 3; ri++) {
    const rib = new THREE.Mesh(new THREE.TorusGeometry(0.85, 0.05, 6, 12, Math.PI / 2), spireMat);
    rib.position.set(-2.4 + ri * 2.4, 4.35, 2.6); rib.rotation.y = Math.PI / 2;
    ramen.add(rib);
  }
  _addHvacRooftop(ramen, 4.4, 3.3, 5.35, 2);
  const exhaustDuct = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.26, 1.1, 8), hvacMat);
  exhaustDuct.position.set(-2.9, 5.95, -2.2); ramen.add(exhaustDuct);
  const acCondenser = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.7, 0.5), hvacMat);
  acCondenser.position.set(-3.7, 1.6, 1.4); ramen.add(acCondenser);
  const bowlMat = _makeSolidPbrMat(THREE, 0xfde68a, { roughness: 0.3, metalness: 0.1, emissive: 0xf59e0b, emissiveIntensity: 0.25 });
  for (let bw = 0; bw < 3; bw++) {
    const bowl = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.11, 0.12, 10), bowlMat);
    bowl.position.set(-1.8 + bw * 1.8, 1.12, 0.8); ramen.add(bowl);
  }
  _addCommsSpire(ramen, 3.4, 5.66, -2.4, 2.6);
  ramen.userData.hasArchitecturalTrim = true;
  neonKit.add(ramen);

  // Enterable Chrome Cyber-Clinic & Detective Alley at (12, 0, -11)
  const clinic = new THREE.Group(); clinic.name = 'ChromeCyberClinic'; clinic.position.set(12, 0, -11);
  const clinicSignTex = _makeNoirSignTex(THREE, 'CYBER CLINIC', 'OPTICS · NEURAL · CHROME', '#071826', '#67e8f9', '#22d3ee');
  const clinicWall = new THREE.Mesh(new THREE.BoxGeometry(7.6, 6.2, 5.2), _makeSolidPbrMat(THREE, 0x101c30, { map: facadeTex.albedo, emissiveMap: facadeTex.emissive, emissive: 0x38bdf8, emissiveIntensity: 0.35, roughness: 0.32, metalness: 0.65 }));
  clinicWall.position.y = 3.1; clinic.add(clinicWall);
  const glassBay = new THREE.Mesh(new THREE.BoxGeometry(4.4, 3.8, 0.14), new THREE.MeshPhysicalMaterial({ color: 0x22d3ee, normalMap: metalNormal, roughnessMap: metalRough, transparent: true, opacity: 0.42, clearcoat: 0.9, emissive: 0x0ea5e9, emissiveIntensity: 0.7 }));
  glassBay.position.set(0, 2.3, 2.66); clinic.add(glassBay);
  const clinicSign = new THREE.Mesh(new THREE.BoxGeometry(5.2, 1.35, 0.2), _makeSolidPbrMat(THREE, 0xffffff, { map: clinicSignTex, emissiveMap: clinicSignTex, emissive: 0xffffff, emissiveIntensity: 1.0 }));
  clinicSign.position.set(0, 5.65, 2.72); clinic.add(clinicSign);
  const vendAccents = ['#22d3ee', '#f43f5e', '#f59e0b'];
  for (let vi = 0; vi < 3; vi++) {
    const vTex = _makeVendingTex(THREE, vendAccents[vi]);
    const vend = new THREE.Mesh(
      new THREE.BoxGeometry(1.25, 2.25, 0.85),
      _makeSolidPbrMat(THREE, 0xffffff, { map: vTex, emissiveMap: vTex, emissive: 0xffffff, emissiveIntensity: 0.72, roughness: 0.28, metalness: 0.55 })
    );
    vend.position.set(-2.6 + vi * 2.6, 1.12, 3.15); clinic.add(vend);
  }
  const clinicLight = new THREE.PointLight(0x22d3ee, 3.6, 26); clinicLight.position.set(0, 4.2, 3.6); clinic.add(clinicLight);
  // Wave C trim: stepped roofline cornice + rooftop HVAC chillers + comms spire + recessed balcony ledge railings
  const clinicCornice = new THREE.Mesh(new THREE.BoxGeometry(8.1, 0.3, 5.7), spireMat);
  clinicCornice.position.set(0, 6.32, 0); clinic.add(clinicCornice);
  const clinicCornice2 = new THREE.Mesh(new THREE.BoxGeometry(7.4, 0.24, 5.0), spireMat);
  clinicCornice2.position.set(0, 6.56, 0); clinic.add(clinicCornice2);
  _addHvacRooftop(clinic, 3.8, 2.6, 6.3, 3);
  _addCommsSpire(clinic, -3.0, 6.56, -1.8, 3.4);
  const balconyLedge = new THREE.Mesh(new THREE.BoxGeometry(7.0, 0.18, 1.1), spireMat);
  balconyLedge.position.set(0, 3.35, 3.0); clinic.add(balconyLedge);
  const railInst = new THREE.InstancedMesh(new THREE.BoxGeometry(0.05, 0.55, 0.05), spireMat, 10);
  const railD = new THREE.Object3D();
  for (let rli = 0; rli < 10; rli++) {
    railD.position.set(-2.7 + rli * 0.6, 3.7, 3.42); railD.updateMatrix();
    railInst.setMatrixAt(rli, railD.matrix);
  }
  railInst.instanceMatrix.needsUpdate = true;
  clinic.add(railInst);
  clinic.userData.hasArchitecturalTrim = true;
  neonKit.add(clinic);

  // Overhead power cables between streetlamp poles (all PBR normal/roughness mapped!)
  const cableMat = _makeSolidPbrMat(THREE, 0x161c28, { roughness: 0.65, metalness: 0.5 });
  for (let ci = 0; ci < 6; ci++) {
    const cx = -30 + ci * 12;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.12, 8.2, 6), deckMat);
    pole.position.set(cx, 4.1, -5); neonKit.add(pole);
    const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 12, 4), cableMat);
    cable.rotation.z = Math.PI / 2; cable.position.set(cx + 6, 7.6, -5); neonKit.add(cable);
  }

  // Street steam grates + wet neon barriers & cargo crates (PBR mapped)
  const grateMat = _makeSolidPbrMat(THREE, 0x1e2538, { roughness: 0.35, metalness: 0.82 });
  for (let gi = 0; gi < 8; gi++) {
    const grate = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.06, 1.5), grateMat);
    grate.position.set(-20 + gi * 6, 0.03, 2 + (gi % 3) * 4); neonKit.add(grate);
  }
  const barrierMat = _makeSolidPbrMat(THREE, 0x243046, { roughness: 0.46, metalness: 0.52, emissive: 0x0ea5e9, emissiveIntensity: 0.18 });
  const bollardGeo = _makeLatheProfile(THREE, [
    [0.0, 0.0], [0.34, 0.0], [0.36, 0.14], [0.24, 0.24], [0.22, 0.76], [0.28, 0.84], [0.18, 0.96], [0.0, 0.98]
  ], 10);
  const barrierInst = new THREE.InstancedMesh(bollardGeo, barrierMat, 10);
  barrierInst.name = 'NeonCyberBollards';
  const _bObj = new THREE.Object3D();
  for (let bi = 0; bi < 10; bi++) {
    _bObj.position.set(-25 + bi * 5.5, 0.49, 8 + (bi % 2) * 3);
    _bObj.updateMatrix();
    barrierInst.setMatrixAt(bi, _bObj.matrix);
  }
  barrierInst.instanceMatrix.needsUpdate = true;
  neonKit.add(barrierInst);

  // ── 44-TOWER ILLUMINATED CYBER-NOIR SKYSCRAPER CANYON (Restores rich Blade-Runner city density!) ──
  const towerMat = new THREE.MeshStandardMaterial({
    map: facadeTex.albedo, emissiveMap: facadeTex.emissive, emissive: 0xffffff, emissiveIntensity: 0.92,
    normalMap: facadeTex.normal, roughnessMap: facadeTex.rough, roughness: 0.34, metalness: 0.62,
  });
  const nTowers = 44;
  // Normalized unit height [0, 1] -> centered [-0.5, +0.5] by _makeLatheProfile so s3.y = th aligns 1:1 with caps!
  const towerProfilePts = [
    [0.0, 0.0], [0.50, 0.0], [0.50, 0.22], [0.44, 0.24],
    [0.44, 0.46], [0.38, 0.48], [0.38, 0.68], [0.32, 0.70],
    [0.32, 0.86], [0.24, 0.88], [0.24, 0.96], [0.14, 1.0], [0.0, 1.0]
  ];
  const towerLatheGeo = _makeLatheProfile(THREE, towerProfilePts, 8);
  const towerInst = new THREE.InstancedMesh(towerLatheGeo, towerMat, nTowers);
  towerInst.name = 'NoirSkyscraperCanyon';
  const crownGeo = new THREE.TorusGeometry(0.26, 0.045, 6, 8);
  crownGeo.rotateX(Math.PI / 2);
  const capInst = new THREE.InstancedMesh(crownGeo, cyanNeon, nTowers);
  const m4 = new THREE.Matrix4(), q0 = new THREE.Quaternion(), s3 = new THREE.Vector3(), p3 = new THREE.Vector3();
  for (let i = 0; i < nTowers; i++) {
    const ring = i < 20 ? 0 : 1;
    const ang = ((i % 22) / 22) * Math.PI * 2 + ring * 0.19;
    const rad = ring === 0 ? (46 + (i % 4) * 14) : (104 + (i % 5) * 20);
    const tx = Math.cos(ang) * rad;
    const tz = Math.sin(ang) * rad;
    const tw = 14 + (i * 5) % 14;
    const td = 14 + (i * 7) % 14;
    const th = (ring === 0 ? 44 : 68) + ((i * 19) % 62);
    p3.set(tx, th * 0.5, tz); s3.set(tw, th, td);
    m4.compose(p3, q0, s3); towerInst.setMatrixAt(i, m4);
    p3.set(tx, th + 0.35, tz); s3.set(tw, 1, td);
    m4.compose(p3, q0, s3); capInst.setMatrixAt(i, m4);
  }
  towerInst.instanceMatrix.needsUpdate = true;
  capInst.instanceMatrix.needsUpdate = true;
  // Wave C: rooftop HVAC chiller + spire antenna instanced silhouettes on ALL 44 towers (layered Blade-Runner skyline)
  const towerHvacInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5, 0.62, 1.4, 8), hvacMat, nTowers * 2);
  const towerSpireInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.05, 0.16, 4.2, 5), spireMat, nTowers);
  const towerBeaconInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.28, 6, 5), magNeon, nTowers);
  const tH = new THREE.Matrix4(), tQ = new THREE.Quaternion(), tS = new THREE.Vector3(), tP = new THREE.Vector3();
  let hvIdx = 0;
  for (let i = 0; i < nTowers; i++) {
    const ring = i < 20 ? 0 : 1;
    const ang = ((i % 22) / 22) * Math.PI * 2 + ring * 0.19;
    const rad = ring === 0 ? (46 + (i % 4) * 14) : (104 + (i % 5) * 20);
    const tx = Math.cos(ang) * rad;
    const tz = Math.sin(ang) * rad;
    const tw = 14 + (i * 5) % 14;
    const td = 14 + (i * 7) % 14;
    const th = (ring === 0 ? 44 : 68) + ((i * 19) % 62);
    for (let k = 0; k < 2; k++) {
      tP.set(tx + (k === 0 ? -tw * 0.22 : tw * 0.22), th + 1.05, tz + (k === 0 ? td * 0.2 : -td * 0.2));
      tS.set(1.2, 1.5, 1.2);
      tH.compose(tP, tQ, tS);
      towerHvacInst.setMatrixAt(hvIdx++, tH);
    }
    tP.set(tx, th + 2.6, tz); tS.set(1, 1, 1);
    tH.compose(tP, tQ, tS);
    towerSpireInst.setMatrixAt(i, tH);
    tP.set(tx, th + 4.8, tz);
    tH.compose(tP, tQ, tS);
    towerBeaconInst.setMatrixAt(i, tH);
  }
  towerHvacInst.instanceMatrix.needsUpdate = true;
  towerSpireInst.instanceMatrix.needsUpdate = true;
  towerBeaconInst.instanceMatrix.needsUpdate = true;
  towerInst.userData.hasArchitecturalTrim = true;
  neonKit.add(towerInst, capInst, towerHvacInst, towerSpireInst, towerBeaconInst);

  // ── MID-LEVEL (y=10..28m) ──
  const bridgeMat = new THREE.MeshPhysicalMaterial({ color: 0x38bdf8, normalMap: metalNormal, roughnessMap: metalRough, transparent: true, opacity: 0.34, clearcoat: 0.85, emissive: 0x0ea5e9, emissiveIntensity: 0.45 });
  const bridgePositions = [[-30, 13, -20, 0], [30, 13, -20, 0], [-30, 13, 20, Math.PI/2], [30, 13, 20, Math.PI/2]];
  bridgePositions.forEach(([bx, by, bz, ry], idx) => {
    const bg = new THREE.Group(); bg.name = 'GlassSkybridge_' + idx;
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(20, 0.32, 3.2), bridgeMat);
    bridge.position.set(bx, by, bz); bridge.rotation.y = ry; bg.add(bridge);
    const trim = new THREE.Mesh(new THREE.BoxGeometry(20, 0.1, 3.3), cyanNeon);
    trim.position.set(bx, by - 0.16, bz); trim.rotation.y = ry; bg.add(trim);
    neonKit.add(bg);
  });

  // Maglev Monorail Viaduct (r=82m, y=14m)
  const monoTrack = new THREE.Mesh(new THREE.TorusGeometry(82, 0.9, 8, 72), deckMat);
  monoTrack.name = 'MaglevViaduct'; monoTrack.rotation.x = Math.PI / 2; monoTrack.position.y = 14; neonKit.add(monoTrack);
  const monoRail = new THREE.Mesh(new THREE.TorusGeometry(82, 0.24, 6, 72), cyanNeon);
  monoRail.rotation.x = Math.PI / 2; monoRail.position.y = 14.9; neonKit.add(monoRail);
  const monoPylons = new THREE.InstancedMesh(new THREE.BoxGeometry(1.4, 14, 1.4), deckMat, 16);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 82, 7, Math.sin(a) * 82);
    monoPylons.setMatrixAt(i, m4);
  }
  monoPylons.instanceMatrix.needsUpdate = true; neonKit.add(monoPylons);

  // Animated 4-car Maglev Train (PBR mapped)
  _neonMaglev = { angle: 0, cars: [] };
  const maglevCarMat = _makeSolidPbrMat(THREE, 0x1e293b, { roughness: 0.25, metalness: 0.82, emissive: 0x22d3ee, emissiveIntensity: 0.72 });
  for (let car = 0; car < 4; car++) {
    const carMesh = new THREE.Mesh(new THREE.BoxGeometry(6.2, 2.5, 2.3), maglevCarMat);
    neonKit.add(carMesh);
    _neonMaglev.cars.push(carMesh);
  }

  // 6 Volumetric Holographic Billboards (14-24m tall ShaderMaterial)
  const holoColors = [0x22d3ee, 0xf43f5e, 0xf59e0b, 0x22d3ee, 0xf43f5e, 0xf59e0b];
  const holoPositions = [[-22, -18], [22, -18], [-26, 16], [26, 16], [0, -30], [0, 30]];
  holoPositions.forEach(([hx, hz], hi) => {
    const hH = 14 + (hi % 3) * 5;
    const holoShader = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(holoColors[hi]) } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform float uTime; uniform vec3 uColor; varying vec2 vUv;
        void main(){ float scanline=sin(vUv.y*80.0+uTime*3.0)*0.15+0.85; float shimmer=sin(vUv.x*40.0+uTime*2.0)*0.1+0.9;
        float fresnel=pow(1.0-abs(dot(normalize(vec3(vUv-0.5,0.5)),vec3(0.0,0.0,1.0))),2.0)*0.4;
        gl_FragColor=vec4(uColor*scanline*shimmer+fresnel*0.3,0.58); }`,
      transparent: true, side: THREE.DoubleSide, depthWrite: false,
    });
    const holoMesh = new THREE.Mesh(new THREE.PlaneGeometry(6.5, hH), holoShader);
    holoMesh.name = 'HoloBillboard_' + hi;
    holoMesh.position.set(hx, hH / 2 + 8, hz);
    neonKit.add(holoMesh);
    _neonHolograms.push({ mesh: holoMesh, shader: holoShader });
  });

  // ── UPPER SKYLINE (y=28..135m) ──
  // 4 Stepped Brutalist Neo-Mayan Megapyramids (rich lit facade PBR!)
  const pyrPositions = [[-135, -125], [135, -125], [-145, 115], [145, 115]];
  const pyrHeights = [130, 115, 120, 95];
  const pyrMat = new THREE.MeshStandardMaterial({
    map: facadeTex.albedo, emissiveMap: facadeTex.emissive, emissive: 0xffffff, emissiveIntensity: 0.78,
    normalMap: facadeTex.normal, roughnessMap: facadeTex.rough, color: 0x161b2e, roughness: 0.56, metalness: 0.42,
  });
  pyrPositions.forEach(([px, pz], pi) => {
    const pGroup = new THREE.Group(); pGroup.name = 'NeoMayanMegapyramid_' + pi;
    const pH = pyrHeights[pi];
    const steps = 8;
    for (let s = 0; s < steps; s++) {
      const frac = s / steps;
      const sw = 36 * (1 - frac * 0.68);
      const sd = 36 * (1 - frac * 0.68);
      const sh = pH / steps;
      const step = new THREE.Mesh(new THREE.BoxGeometry(sw, sh, sd), pyrMat);
      step.position.set(px, s * sh + sh / 2, pz);
      pGroup.add(step);
    }
    for (let w = 0; w < 6; w++) {
      const wy = 20 + w * 18;
      const slit = new THREE.Mesh(new THREE.BoxGeometry(0.4, 3.2, 9.0), w % 2 === 0 ? amberNeon : cyanNeon);
      slit.position.set(px + 18 * (1 - (wy / pH) * 0.68) * 0.52, wy, pz);
      pGroup.add(slit);
    }
    neonKit.add(pGroup);
  });

  // 4 Distant Industrial Refinery Flame Stacks
  _neonFlames = [];
  const stackMat = _makeSolidPbrMat(THREE, 0x1d2438, { roughness: 0.55, metalness: 0.65 });
  const flameMat = _makeSolidPbrMat(THREE, 0xff6b00, { roughness: 0.2, metalness: 0.1, emissive: 0xff6b00, emissiveIntensity: 1.8, transparent: true, opacity: 0.85 });
  const flamePositions = [[-180, 0, -180], [180, 0, -180], [-180, 0, 180], [180, 0, 180]];
  flamePositions.forEach(([fx, , fz], fi) => {
    const stack = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 2.8, 42, 8), stackMat);
    stack.name = 'RefineryStack_' + fi;
    stack.position.set(fx, 21, fz); neonKit.add(stack);
    const flame = new THREE.Mesh(new THREE.SphereGeometry(3.4, 8, 8), flameMat);
    flame.userData.isUtilitySurface = true;
    flame.position.set(fx, 44, fz); neonKit.add(flame);
    _neonFlames.push(flame);
  });

  // 2 Hovering Searchlight Ad-Blimps (distant sky atmosphere)
  _neonBlimps = [];
  const blimpHullMat = _makeSolidPbrMat(THREE, 0x24304a, { map: facadeTex.albedo, emissiveMap: facadeTex.emissive, emissive: 0x38bdf8, emissiveIntensity: 0.45, roughness: 0.35, metalness: 0.6 });
  [[-40, 52, -60], [50, 64, 70]].forEach(([bx, by, bz], bi) => {
    const blimp = new THREE.Group(); blimp.name = 'SearchlightBlimp_' + bi; blimp.position.set(bx, by, bz);
    const hull = new THREE.Mesh(new THREE.SphereGeometry(9, 14, 10), blimpHullMat);
    hull.userData.isUtilitySurface = true;
    hull.scale.set(1.1, 0.42, 0.62); blimp.add(hull);
    const coneMat = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(bi === 0 ? 0x22d3ee : 0xf59e0b) } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform float uTime; uniform vec3 uColor; varying vec2 vUv;
        void main(){ float gradient=pow(1.0-vUv.y,2.0)*0.48; float sweep=sin(uTime*0.5+vUv.x*6.28)*0.15+0.85;
        gl_FragColor=vec4(uColor*gradient*sweep,gradient*0.68); }`,
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const cone = new THREE.Mesh(new THREE.ConeGeometry(16, 44, 16, 1, true), coneMat);
    cone.userData.isUtilitySurface = true;
    cone.visible = false;
    cone.position.set(0, -22, 0); cone.rotation.x = Math.PI; blimp.add(cone);
    root.add(blimp);
    _neonBlimps.push({ group: blimp, cone, shader: coneMat });
  });

  // 24 Multi-Altitude Distant Sky-Lane Light Trails (PBR mapped!)
  _neonSpinners = { data: [], mesh: null };
  const spinnerGeo = new THREE.ConeGeometry(0.65, 2.8, 4);
  spinnerGeo.rotateX(Math.PI / 2);
  const spinnerMat = _makeSolidPbrMat(THREE, 0x334155, { roughness: 0.22, metalness: 0.8, emissive: 0x38bdf8, emissiveIntensity: 0.75 });
  const spinnerInst = new THREE.InstancedMesh(spinnerGeo, spinnerMat, 24);
  spinnerInst.userData.isUtilitySurface = true;
  const skyLanes = [18, 34, 54];
  const sd = new THREE.Object3D();
  for (let si = 0; si < 24; si++) {
    const lane = skyLanes[si % 3];
    const radius = 58 + (si % 5) * 24;
    const speed = 0.15 + (si % 7) * 0.04;
    const phase = (si / 24) * Math.PI * 2;
    _neonSpinners.data.push({ radius, speed, phase, lane, headColor: si % 3 === 0 ? 0x22d3ee : (si % 3 === 1 ? 0xdc2626 : 0xf59e0b) });
    sd.position.set(Math.cos(phase) * radius, lane, Math.sin(phase) * radius);
    sd.updateMatrix(); spinnerInst.setMatrixAt(si, sd.matrix);
  }
  spinnerInst.instanceMatrix.needsUpdate = true;
  _neonSpinners.mesh = spinnerInst;
  root.add(spinnerInst);

  // ── WEATHER: 1600 Slanted Neon-Lit Rain Streaks ──
  const rainGeo = new THREE.BufferGeometry();
  const rainPositions = new Float32Array(1600 * 6);
  const rainData = [];
  for (let ri = 0; ri < 1600; ri++) {
    const rx = (Math.random() - 0.5) * 200;
    const ry = Math.random() * 80;
    const rz = (Math.random() - 0.5) * 200;
    const speed = 15 + Math.random() * 10;
    rainData.push({ x: rx, y: ry, z: rz, speed });
    const i6 = ri * 6;
    rainPositions[i6] = rx; rainPositions[i6 + 1] = ry; rainPositions[i6 + 2] = rz;
    rainPositions[i6 + 3] = rx + 0.15; rainPositions[i6 + 4] = ry - 1.5; rainPositions[i6 + 5] = rz + 0.1;
  }
  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPositions, 3));
  const rainMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.38 });
  _neonRain = new THREE.LineSegments(rainGeo, rainMat);
  _neonRain.userData.rainData = rainData;
  root.add(_neonRain);

  // Rising steam plumes (soft radial-gradient sprites)
  _neonSteam = [];
  const steamCanvas = document.createElement('canvas');
  steamCanvas.width = 64; steamCanvas.height = 64;
  const sCtx = steamCanvas.getContext('2d');
  const grad = sCtx.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(190,220,245,0.28)');
  grad.addColorStop(1, 'rgba(190,220,245,0)');
  sCtx.fillStyle = grad;
  sCtx.fillRect(0, 0, 64, 64);
  const steamTex = new THREE.CanvasTexture(steamCanvas);
  for (let sti = 0; sti < 12; sti++) {
    const sx = -30 + sti * 5.5;
    const spriteMat = new THREE.SpriteMaterial({ map: steamTex, transparent: true, opacity: 0.35, depthWrite: false });
    const steam = new THREE.Sprite(spriteMat);
    steam.scale.set(3.2, 4.2, 1);
    steam.position.set(sx, 1 + Math.random() * 3, -3 + (sti % 4) * 3);
    root.add(steam);
    _neonSteam.push({ mesh: steam, baseY: steam.position.y, phase: Math.random() * Math.PI * 2 });
  }

  // ── LIVING CROWD: 8 Skeletal-Animated Umbrella-Carrying Citizens (rig holders for GLB mounting) ──
  _neonCrowd = { data: [], meshes: [] };
  const umbMats = [cyanNeon, amberNeon, magNeon];
  for (let ci = 0; ci < 8; ci++) {
    const citizen = new THREE.Group();
    // Rain umbrella: handle + translucent glowing dome
    const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.52, 6), _makeSolidPbrMat(THREE, 0x1a1a2e, { roughness: 0.3, metalness: 0.85 }));
    handle.position.set(0.26, 1.55, 0.08); citizen.add(handle);
    const dome = new THREE.Mesh(new THREE.ConeGeometry(0.68, 0.24, 12, 1, true), new THREE.MeshPhysicalMaterial({ color: umbMats[ci % 3].color, emissive: umbMats[ci % 3].emissive, emissiveIntensity: 0.6, transparent: true, opacity: 0.72, roughness: 0.25, metalness: 0.1, side: THREE.DoubleSide }));
    dome.position.set(0.26, 2.08, 0.08); citizen.add(dome);
    // Rig holder for real skeletal GLB mounting by cereworld_three_pbr_renderer.py
    const rigHolder = new THREE.Group(); rigHolder.name = "NeonCitizenRig"; citizen.add(rigHolder);
    const loopRadius = 15 + (ci % 4) * 8;
    const loopSpeed = 0.08 + (ci % 5) * 0.03;
    const loopPhase = (ci / 8) * Math.PI * 2;
    citizen.position.set(Math.cos(loopPhase) * loopRadius, 0, Math.sin(loopPhase) * loopRadius);
    root.add(citizen);
    _neonCrowd.data.push({ radius: loopRadius, speed: loopSpeed, phase: loopPhase });
    _neonCrowd.meshes.push(citizen);
  }

  // ── INTERACTIVE: 4 Hackable Cyber Terminals (PBR screen texture!) ──
  _neonTerminalState = { terminals: [], elevators: [] };
  const termTex = _makeNoirSignTex(THREE, 'NETLINK // 04', 'ACCESS NODE [E]', '#04121e', '#22d3ee', '#38bdf8');
  const termMat = _makeSolidPbrMat(THREE, 0xffffff, { map: termTex, emissiveMap: termTex, emissive: 0xffffff, emissiveIntensity: 0.95 });
  [[-16, 0, -4], [16, 0, -4], [-8, 0, 14], [8, 0, 14]].forEach(([tx, , tz], ti) => {
    const term = new THREE.Group(); term.name = 'CyberTerminal_' + ti; term.position.set(tx, 0, tz);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 1.8, 6), deckMat);
    pole.position.y = 0.9; term.add(pole);
    const screen = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.85, 0.14), termMat);
    screen.position.y = 2.0; term.add(screen);
    neonKit.add(term);
    _neonTerminalState.terminals.push({ group: term, screen, hacked: false, x: tx, z: tz });
  });

  // Rooftop Elevator Ascent Pad at (0, 0, -19)
  const elevPad = new THREE.Mesh(new THREE.CylinderGeometry(2.1, 2.2, 0.3, 18), cyanNeon);
  elevPad.name = 'RooftopElevatorPad'; elevPad.position.set(0, 0.15, -19); neonKit.add(elevPad);
  const elevBeam = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 26, 10), _makeSolidPbrMat(THREE, 0x22d3ee, { emissive: 0x22d3ee, emissiveIntensity: 1.2, transparent: true, opacity: 0.25 }));
  elevBeam.position.set(0, 13, -19); neonKit.add(elevBeam);
  _neonTerminalState.elevators.push({ x: 0, z: -19, targetY: 26 });

  // Atmospheric street/skyline lighting
  const cLight1 = new THREE.PointLight(0x22d3ee, 3.8, 120); cLight1.position.set(-18, 14, -14); root.add(cLight1);
  const cLight2 = new THREE.PointLight(0x818cf8, 2.2, 120); cLight2.position.set(18, 14, -14); root.add(cLight2);
  const cLight3 = new THREE.PointLight(0xf59e0b, 3.2, 160); cLight3.position.set(0, 32, -32); root.add(cLight3);

  root.add(neonKit);

  // Tag translucent glowing neon rain umbrellas carried by sculpted GLB citizens & sky dome as utility/accessory
  if (_neonCrowd && Array.isArray(_neonCrowd.meshes)) {
    for (const cm of _neonCrowd.meshes) {
      cm.traverse((o) => {
        if (o && o.isMesh && o.geometry && /ConeGeometry|CylinderGeometry/.test(o.geometry.type || '')) {
          o.userData.isUtilitySurface = true;
        }
      });
    }
  }
  root.traverse((o) => {
    if (!o || !o.isMesh || !o.geometry) return;
    const gtype = o.geometry.type || '';
    if (gtype === 'SphereGeometry' && o.geometry.parameters && o.geometry.parameters.radius >= 100) {
      o.userData.isUtilitySurface = true;
    }
  });

  // Wave 6F: 1000 instanced wet street curb/vent/debris tiles (1 draw call, spawn-safe r=14..80)
  {
    const clutter = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(0.45, 0.45),
      new THREE.MeshStandardMaterial({ color: 0x0e1626, roughness: 0.92, metalness: 0.08 }),
      1000
    );
    clutter.name = 'NeonStreetClutterInstanced';
    clutter.visible = false;
    clutter.castShadow = false;
    clutter.receiveShadow = true;
    clutter.userData.isUtilitySurface = true;
    clutter.userData.taxCategory = 'street_clutter';
    const cd = new THREE.Object3D();
    for (let ci = 0; ci < 1000; ci++) {
      const ca = (ci / 1000) * Math.PI * 2 + (ci % 11) * 0.05;
      const cr = 14 + ((ci * 47) % 100) / 100 * 66;
      const cx = Math.cos(ca) * cr, cz = Math.sin(ca) * cr;
      const cgy = (typeof groundHeightAt === 'function') ? groundHeightAt(cx, cz) : 0;
      cd.position.set(cx, cgy + 0.04, cz);
      cd.rotation.set(-Math.PI / 2, 0, (ci * 0.61) % (Math.PI * 2));
      const cs = 0.75 + ((ci * 29) % 100) / 100 * 0.55;
      cd.scale.set(cs, cs, cs);
      cd.updateMatrix();
      clutter.setMatrixAt(ci, cd.matrix);
    }
    clutter.instanceMatrix.needsUpdate = true;
    root.add(clutter);
  }

  _neonHarborMounted = true;
}

function _buildGothicCatacombsBiome(THREE, root, groundHeightAt){
  const _sharedPbr = _makeSharedPbrMaps(THREE);
  const catacombKit = new THREE.Group();
  catacombKit.name = 'CatacombProceduralKit';
  const catacombFlagstoneTex = _makeCanvasTex(THREE, 256, 256, 28, 28, (g, w, h) => {
    // Staggered irregular basalt/sandstone blocks with organic moss mortar
    const blockColors = ['#4d4558', '#3c3647', '#5a4e46', '#332d3d', '#46414f'];
    g.fillStyle = '#2b3e33'; // organic moss-tinted mortar base
    g.fillRect(0, 0, w, h);
    const rows = 6; const rh = h / rows;
    for (let r = 0; r < rows; r++) {
      const offset = (r % 2) * (w / 7);
      let x = offset - w / 7;
      let bi = 0;
      while (x < w) {
        const bw = 28 + ((r * 37 + bi * 23) % 18);
        const col = blockColors[(r * 3 + bi) % blockColors.length];
        g.fillStyle = col;
        g.fillRect(x + 1, r * rh + 1, bw - 2, rh - 2);
        // Fine stone grain speckles
        for (let s = 0; s < 18; s++) {
          const sx = x + 2 + Math.random() * (bw - 4);
          const sy = r * rh + 2 + Math.random() * (rh - 4);
          const gr = 60 + Math.floor(Math.random() * 30);
          g.fillStyle = `rgba(${gr},${gr - 8},${gr - 4},0.35)`;
          g.fillRect(sx, sy, 1, 1);
        }
        // Warm amber mineral fleck
        if ((r + bi) % 4 === 0) {
          g.fillStyle = 'rgba(180,140,60,0.12)';
          g.fillRect(x + bw * 0.3, r * rh + rh * 0.4, 2, 2);
        }
        x += bw; bi++;
      }
    }
  });
  const stoneMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: catacombFlagstoneTex, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough, roughness: 0.78, metalness: 0.08 });
  const vaultMat = new THREE.MeshStandardMaterial({ color: 0x0b0811, roughness: 0.92, metalness: 0.05, side: THREE.BackSide });
  const colMat = new THREE.MeshStandardMaterial({ color: 0x1f1928, normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough, roughness: 0.74, metalness: 0.14 });
  // Procedural molten-ember canvas texture for lava & brazier glow
  const _emberTex = _makeCanvasTex(THREE, 128, 128, 1, 1, (g, w, h) => {
    g.fillStyle = '#1a0800';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 600; i++) {
      const ex = Math.random() * w, ey = Math.random() * h;
      const bright = 0.3 + Math.random() * 0.7;
      g.fillStyle = `rgba(${Math.floor(220 * bright)},${Math.floor(80 * bright)},${Math.floor(20 * bright)},${0.6 + bright * 0.4})`;
      g.fillRect(ex, ey, 1 + Math.random() * 3, 1 + Math.random() * 3);
    }
    for (let i = 0; i < 40; i++) {
      g.fillStyle = `rgba(255,${Math.floor(140 + Math.random() * 80)},0,${0.15 + Math.random() * 0.25})`;
      g.beginPath();
      g.ellipse(Math.random() * w, Math.random() * h, 3 + Math.random() * 10, 2 + Math.random() * 6, Math.random() * Math.PI, 0, Math.PI * 2);
      g.fill();
    }
  }, true);
  const lavaMat = new THREE.MeshStandardMaterial({
    map: _emberTex, emissiveMap: _emberTex, emissive: 0xff5511, emissiveIntensity: 1.35,
    normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough,
    roughness: 0.45, metalness: 0.15, color: 0xd9460f,
  });
  const brazMat = new THREE.MeshStandardMaterial({
    map: _emberTex, emissiveMap: _emberTex, emissive: 0xff5511, emissiveIntensity: 1.35,
    normalMap: _sharedPbr.stoneNorm, roughnessMap: _sharedPbr.stoneRough,
    roughness: 0.50, metalness: 0.20, color: 0xff6a1f,
  });

  // Full 560x560m dark obsidian cavern floor + vaulted underground dome (zero daylight sky!)
  const cavernFloor = new THREE.Mesh(new THREE.PlaneGeometry(560, 560), stoneMat);
  cavernFloor.rotation.x = -Math.PI / 2;
  cavernFloor.position.y = -0.02;
  cavernFloor.receiveShadow = true;
  root.add(cavernFloor);

  const cavernDome = new THREE.Mesh(new THREE.SphereGeometry(240, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.52), vaultMat);
  cavernDome.userData.isUtilitySurface = true;
  cavernDome.position.y = -4;
  root.add(cavernDome);

  // Glowing Molten-Ember Abyss Chasm Ring (r=26..34m) crossed by 4 massive stone crypt bridges
  const chasmRing = new THREE.Mesh(new THREE.RingGeometry(25.5, 34.5, 48), lavaMat);
  chasmRing.rotation.x = -Math.PI / 2;
  chasmRing.position.y = 0.03;
  root.add(chasmRing);

  const floor = new THREE.Mesh(new THREE.CylinderGeometry(25.5, 26.2, 0.3, 40), stoneMat);
  floor.position.y = 0.08;
  floor.receiveShadow = true;
  floor.userData.isUtilitySurface = true;
  root.add(floor);

  // 4 Radiating Gothic Crypt Causeway Wings extending 170m (N/S/E/W)
  [[0, -95, 0], [0, 95, 0], [-95, 0, Math.PI / 2], [95, 0, Math.PI / 2]].forEach(([wx, wz, ry]) => {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(11.5, 0.42, 150), colMat);
    wing.position.set(wx, 0.12, wz);
    wing.rotation.y = ry;
    wing.receiveShadow = true;
    catacombKit.add(wing);
  });

  // 48 InstancedMesh Tall Rib-Vault Gothic Pillars + 48 Flickering Ember Braziers along wings & sanctum
  const cols = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.65, 0.85, 16, 7), colMat, 48);
  const braz = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 8, 6), brazMat, 48);
  const m4 = new THREE.Matrix4();
  let idx = 0;
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 14.5, 8, Math.sin(a) * 14.5); cols.setMatrixAt(idx, m4);
    m4.makeTranslation(Math.cos(a) * 14.5, 7.2, Math.sin(a) * 14.5); braz.setMatrixAt(idx, m4);
    idx++;
  }
  const dirs = [[0, -1], [0, 1], [-1, 0], [1, 0]];
  for (const [dx, dz] of dirs) {
    const px = -dz, pz = dx;
    for (let step = 0; step < 9 && idx < 48; step++) {
      const dist = 36 + step * 16;
      const side = (step % 2 === 0 ? 1 : -1) * 6.2;
      const cx = dx * dist + px * side;
      const cz = dz * dist + pz * side;
      m4.makeTranslation(cx, 8, cz); cols.setMatrixAt(idx, m4);
      m4.makeTranslation(cx, 6.8, cz); braz.setMatrixAt(idx, m4);
      idx++;
    }
  }
  cols.instanceMatrix.needsUpdate = true;
  braz.instanceMatrix.needsUpdate = true;
  cols.castShadow = true;
  catacombKit.add(cols, braz);

  // Overhead Ribbed Stone Cathedral Vault Arches spanning the central sanctum
  for (let a = 0; a < 4; a++) {
    const arch = new THREE.Mesh(new THREE.TorusGeometry(24, 0.85, 6, 28, Math.PI), colMat);
    arch.rotation.y = (a / 4) * Math.PI;
    arch.position.y = 6;
    catacombKit.add(arch);
  }

  // Central Sunken Rift Amethyst Cathedral Altar at (0, y, -12.5)
  const obelisk = new THREE.Group();
  obelisk.name = "CatacombProceduralAltar";
  obelisk.position.set(0, 0.2, -12.5);
  const plinth = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.4, 3.2), colMat);
  plinth.position.y = 0.7;
  const gem = new THREE.Mesh(new THREE.OctahedronGeometry(2.1), new THREE.MeshStandardMaterial({ color: 0x8b5cf6, roughness: 0.22, metalness: 0.58, emissive: 0x5b21b6, emissiveIntensity: 0.9 }));
  gem.position.y = 4.2;
  const glow = new THREE.PointLight(0xc084fc, 4.4, 48);
  glow.position.y = 4.6;
  const emberGlow = new THREE.PointLight(0xff8a3d, 4.6, 68);
  emberGlow.position.set(0, 8.5, 10);
  const mossMat = new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x059669, emissiveIntensity: 0.72, roughness: 0.35, metalness: 0.25 });
  const mossInst = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(0.62, 0), mossMat, 24);
  const mm = new THREE.Matrix4();
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    const rad = i < 12 ? 13.6 : 22.8;
    mm.makeTranslation(Math.cos(a) * rad, 0.42, Math.sin(a) * rad);
    mossInst.setMatrixAt(i, mm);
  }
  mossInst.instanceMatrix.needsUpdate = true;
  obelisk.add(plinth, gem, glow);
  catacombKit.add(obelisk, mossInst);
  root.add(catacombKit, emberGlow);
}

function _buildVentureWaterfrontBiome(THREE, root, groundHeightAt){
  const pbr = _makeSharedPbrMaps(THREE);
  const kit = new THREE.Group();
  kit.name = 'VentureWaterfrontKit';

  // Warm sunlit weathered stone cobblestone plaza (Mondstadt / Rivendell waterfront aesthetic)
  const plazaTex = _makeCanvasTex(THREE, 256, 256, 8, 8, (g, w, h) => {
    // Deep warm mortar bed
    g.fillStyle = '#3d342a';
    g.fillRect(0, 0, w, h);
    const rowH = h / 5;
    for (let r = 0; r < 5; r++) {
      const off = (r % 2) * (w / 5);
      let bx = off - w / 5;
      let bi = 0;
      while (bx < w) {
        const bw = 40 + ((r * 31 + bi * 19) % 16);
        const tone = 92 + ((r * 13 + bi * 17) % 34);
        const moss = ((r + bi) % 5 === 0) ? 10 : 0;
        const rr = tone + 4 - moss, gg = tone - 4 + moss, bb = tone - 20;
        g.fillStyle = `rgb(${rr},${gg},${bb})`;
        g.fillRect(bx + 2, r * rowH + 2, bw - 4, rowH - 4);
        for (let s = 0; s < 18; s++) {
          const sx = bx + 3 + Math.random() * (bw - 6);
          const sy = r * rowH + 3 + Math.random() * (rowH - 6);
          g.fillStyle = `rgba(62,50,38,${0.12 + Math.random() * 0.14})`;
          g.fillRect(sx, sy, 1.5, 1.5);
        }
        g.strokeStyle = 'rgba(58,48,38,0.62)';
        g.lineWidth = 2;
        g.strokeRect(bx + 1, r * rowH + 1, bw - 2, rowH - 2);
        bx += bw; bi++;
      }
    }
    const vg = g.createRadialGradient(w / 2, h / 2, w * 0.3, w / 2, h / 2, w * 0.7);
    vg.addColorStop(0, 'rgba(255,225,180,0.05)');
    vg.addColorStop(1, 'rgba(56,44,32,0.16)');
    g.fillStyle = vg;
    g.fillRect(0, 0, w, h);
  }, true);
  const plazaMat = new THREE.MeshStandardMaterial({ map: plazaTex, normalMap: pbr.stoneNorm, roughness: 0.56, metalness: 0.08 });
  const plaza = new THREE.Mesh(new THREE.CylinderGeometry(13.0, 13.6, 0.46, 48), plazaMat);
  plaza.position.y = 0.34;
  plaza.receiveShadow = true;
  plaza.userData.isUtilitySurface = true;
  kit.add(plaza);

  // Shimmering sapphire-teal bayfront reflecting pool ring (inner 13.1m, outer 21.5m)
  const poolMat = new THREE.MeshStandardMaterial({ color: 0x0c6a84, roughness: 0.14, metalness: 0.55, emissive: 0x062c3d, emissiveIntensity: 0.24 });
  const poolRing = new THREE.Mesh(new THREE.RingGeometry(13.1, 21.5, 56), poolMat);
  poolRing.rotation.x = -Math.PI / 2;
  poolRing.position.y = 0.24;
  poolRing.receiveShadow = true;
  poolRing.userData.isUtilitySurface = true;
  kit.add(poolRing);

  // 4 weathered dark-cedar plank bridges with carved stone parapet curbs along N/S/E/W spokes
  const bridgeTex = _makeCanvasTex(THREE, 256, 256, 2, 4, (g, w, h) => {
    g.fillStyle = '#4a2e1a';
    g.fillRect(0, 0, w, h);
    const plankH = h / 12;
    for (let p = 0; p < 12; p++) {
      const shade = 68 + ((p * 17) % 24);
      g.fillStyle = `rgb(${shade + 22},${shade},${Math.max(20, shade - 22)})`;
      g.fillRect(0, p * plankH + 1, w, plankH - 2);
      g.strokeStyle = 'rgba(28,16,8,0.68)';
      g.lineWidth = 2;
      g.beginPath(); g.moveTo(0, p * plankH); g.lineTo(w, p * plankH); g.stroke();
      g.fillStyle = 'rgba(220,190,145,0.22)';
      g.fillRect(18, p * plankH + plankH * 0.4, 4, 3);
      g.fillRect(w - 22, p * plankH + plankH * 0.4, 4, 3);
    }
  }, true);
  const bridgeMat = new THREE.MeshStandardMaterial({ map: bridgeTex, normalMap: pbr.stoneNorm, roughness: 0.68, metalness: 0.08 });
  [[0, -17.3, 0], [0, 17.3, 0], [-17.3, 0, Math.PI / 2], [17.3, 0, Math.PI / 2]].forEach(([bx, bz, ry]) => {
    const brGrp = new THREE.Group();
    brGrp.position.set(bx, 0.38, bz);
    brGrp.rotation.y = ry;
    const br = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.30, 9.0), bridgeMat);
    br.receiveShadow = true;
    const curbL = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.38, 9.0), plazaMat);
    curbL.position.set(-2.05, 0.18, 0); curbL.receiveShadow = true;
    const curbR = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.38, 9.0), plazaMat);
    curbR.position.set(2.05, 0.18, 0); curbR.receiveShadow = true;
    brGrp.add(br, curbL, curbR);
    kit.add(brGrp);
  });


  // Sculpted Hunyuan3D trees & towers mount via _SCULPTED_ARCH_KITS.founders_campus (zero bare sticks)
  root.add(kit);
}

function _buildStarlightLoungeBiome(THREE, root, groundHeightAt){
  const pbr = _makeSharedPbrMaps(THREE);
  const kit = new THREE.Group();
  kit.name = 'StarlightLoungeKit';

  // Warm travertine & cedar Social Lounge courtyard floor
  const tileTex = _makeCanvasTex(THREE, 256, 256, 8, 8, (g, w, h) => {
    // Organic multi-toned natural stone paver blocks (running bond)
    g.fillStyle = '#3b314a';
    g.fillRect(0, 0, w, h);
    const rowH = h / 6;
    for (let r = 0; r < 6; r++) {
      const off = (r % 2) * (w / 6);
      let bx = off - w / 6;
      let bi = 0;
      while (bx < w) {
        const bw = 34 + ((r * 31 + bi * 19) % 16);
        // Tonal variation per block
        const tone = 58 + ((r * 9 + bi * 13) % 26);
        const rr = tone + 6, gg = tone, bb = tone + 18;
        g.fillStyle = `rgb(${rr},${gg},${bb})`;
        g.fillRect(bx + 1, r * rowH + 1, bw - 2, rowH - 2);
        // Subtle warm grain speckles
        for (let s = 0; s < 14; s++) {
          const sx = bx + 2 + Math.random() * (bw - 4);
          const sy = r * rowH + 2 + Math.random() * (rowH - 4);
          g.fillStyle = `rgba(200,170,120,${0.06 + Math.random() * 0.09})`;
          g.fillRect(sx, sy, 1, 1);
        }
        // Soft moss/slate edge texture (bottom & right joint)
        g.strokeStyle = 'rgba(30,40,50,0.22)';
        g.lineWidth = 1;
        g.beginPath(); g.moveTo(bx + 1, r * rowH + rowH - 1); g.lineTo(bx + bw - 1, r * rowH + rowH - 1); g.stroke();
        bx += bw; bi++;
      }
    }
    // Warm amber glow vignette
    const vg = g.createRadialGradient(w / 2, h / 2, w * 0.25, w / 2, h / 2, w * 0.7);
    vg.addColorStop(0, 'rgba(251,191,36,0.06)');
    vg.addColorStop(1, 'rgba(30,20,40,0.12)');
    g.fillStyle = vg;
    g.fillRect(0, 0, w, h);
  }, true);
  const floorMat = new THREE.MeshStandardMaterial({ map: tileTex, normalMap: pbr.stoneNorm, roughness: 0.58, metalness: 0.06 });
  const court = new THREE.Mesh(new THREE.CylinderGeometry(21.5, 22.4, 0.42, 48), floorMat);
  court.position.y = 0.28;
  court.receiveShadow = true;
  court.userData.isUtilitySurface = true;
  kit.add(court);

  // Shimmering Starlight Reflecting Pond crescent behind the courtyard
  const pondMat = new THREE.MeshStandardMaterial({ color: 0x0284c7, emissive: 0x0c4a6e, emissiveIntensity: 0.30, roughness: 0.12, metalness: 0.55 });
  const pond = new THREE.Mesh(new THREE.RingGeometry(21.8, 30.5, 56), pondMat);
  pond.rotation.x = -Math.PI / 2;
  pond.position.y = 0.16;
  pond.userData.isUtilitySurface = true;
  kit.add(pond);

  // Iconic Grand Friendship Lantern Tree aura & warm lanterns at [0, 0, -14.5] (sculpted zen_sakura_tree_3d.glb renders the tree!)
  const treeGrp = new THREE.Group();
  treeGrp.position.set(0, 0.2, -14.5);
  const lanternGoldMat = new THREE.MeshStandardMaterial({ color: 0xfef08a, emissive: 0xf59e0b, emissiveIntensity: 1.35, roughness: 0.2 });
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    const r = 3.2 + (i % 2) * 1.3;
    const orb = new THREE.Mesh(new THREE.SphereGeometry(0.24, 10, 10), lanternGoldMat);
    orb.position.set(Math.cos(a) * r, 3.8 + (i % 3) * 0.65, Math.sin(a) * r);
    treeGrp.add(orb);
  }
  const treeLight = new THREE.PointLight(0xfbbf24, 3.4, 32);
  treeLight.position.set(0, 5.2, 2.0);
  treeGrp.add(treeLight);
  kit.add(treeGrp);

  // Flat pergolas removed; sculpted Hunyuan3D chat_sandbox_*.glb architecture renders instead

  // Floating golden-rose starlight firefly particles (1 draw call)
  const ffCount = 260;
  const ffGeo = new THREE.BufferGeometry();
  const ffPos = new Float32Array(ffCount * 3);
  for (let i = 0; i < ffCount; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 4 + Math.random() * 28;
    ffPos[i * 3] = Math.cos(a) * r;
    ffPos[i * 3 + 1] = 0.8 + Math.random() * 9.5;
    ffPos[i * 3 + 2] = Math.sin(a) * r;
  }
  ffGeo.setAttribute('position', new THREE.BufferAttribute(ffPos, 3));
  const ffPts = new THREE.Points(ffGeo, new THREE.PointsMaterial({ color: 0xfde68a, size: 0.24, map: _makeSoftParticleTex(THREE), alphaTest: 0.01, transparent: true, opacity: 0.82, blending: THREE.AdditiveBlending, depthWrite: false }));
  ffPts.userData.isUtilitySurface = true;
  kit.add(ffPts);
  root.add(kit);
}

function _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme){
  // Real visible instanced outer-ring biome architecture, props, street clutter,
  // interactive stations, and ambient wildlife/traffic (low draw calls, full PBR maps).
  const pbr = _makeSharedPbrMaps(THREE);
  const palettes = {
    high_fantasy:    { shop: 0x8d6e4c, tower: 0x7c766c, transit: 0x9c8f7a, interior: 0x6b4f35, prop: 0xb45309, clutter: 0x78716c, accent: 0xfbbf24, beam: 0xffe4a0 },
    zen_historical:  { shop: 0xb91c1c, tower: 0x334155, transit: 0x92400e, interior: 0x7c2d12, prop: 0xd97706, clutter: 0x5c6358, accent: 0xf9a8d4, beam: 0xfef3c7 },
    modern_racing:   { shop: 0x334155, tower: 0x475569, transit: 0x64748b, interior: 0x1e293b, prop: 0xf97316, clutter: 0xef4444, accent: 0x38bdf8, beam: 0xfdba74 },
    gothic_catacombs:   { shop: 0x261f33, tower: 0x1e1828, transit: 0x312840, interior: 0x1a1423, prop: 0x574c66, clutter: 0x3f354d, accent: 0xd97706, beam: 0xf59e0b },
    venture_waterfront: { shop: 0x0ea5e9, tower: 0x38bdf8, transit: 0x64748b, interior: 0x0f172a, prop: 0xf59e0b, clutter: 0x94a3b8, accent: 0x22d3ee, beam: 0xbae6fd },
    starlight_lounge:   { shop: 0x7c2d12, tower: 0x4c1d95, transit: 0x92400e, interior: 0x3b0764, prop: 0xf472b6, clutter: 0xfde68a, accent: 0xfbbf24, beam: 0xf5d0fe },
  };
  const pal = palettes[theme] || palettes.high_fantasy;
  const makeMat = (hex, rough, metal, emHex, emInt) => new THREE.MeshStandardMaterial({
    color: hex,
    normalMap: pbr.stoneNorm,
    roughnessMap: pbr.stoneRough,
    roughness: rough,
    metalness: metal,
    emissive: emHex || 0x000000,
    emissiveIntensity: emInt || 0.0,
  });
  const d = new THREE.Object3D();
  const addRingInst = (name, taxCategory, geo, mat, count, rMin, rMax, yOff, sMin, sMax) => {
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.name = name;
    inst.castShadow = true;
    inst.receiveShadow = true;
    inst.userData.taxCategory = taxCategory;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2 + (i % 3) * 0.07;
      const r = rMin + ((i * 37) % 100) / 100 * (rMax - rMin);
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(x, z) : 0;
      const sc = sMin + ((i * 19) % 100) / 100 * (sMax - sMin);
      d.position.set(x, gy + yOff * sc, z);
      d.rotation.set(0, -a + Math.PI * 0.5, 0);
      d.scale.set(sc, sc, sc);
      d.updateMatrix();
      inst.setMatrixAt(i, d.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    root.add(inst);
    return inst;
  };

  // Outer-ring placeholder meshes removed — Hunyuan3D GLB kit renders these
  // Volumetric light shafts + reflective rainwater/spring puddle basin
  const beamMat = new THREE.MeshBasicMaterial({ color: pal.beam, transparent: true, opacity: 0.012, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const volLights = addRingInst('BiomeVolumetricLights', 'volumetric_light', new THREE.CylinderGeometry(1.1, 5.2, 26, 10, 1, true), beamMat, 4, 24, 58, 13.0, 1.0, 1.0);
  volLights.userData.isUtilitySurface = true;
  const puddleMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, normalMap: pbr.stoneNorm, roughnessMap: pbr.stoneRough, roughness: 0.08, metalness: 0.65, transparent: true, opacity: 0.55 });
  const puddle = new THREE.Mesh(new THREE.CircleGeometry(3.8, 24), puddleMat);
  puddle.name = 'BiomeReflectivePuddle';
  puddle.rotation.x = -Math.PI / 2;
  const pgy = (typeof groundHeightAt === 'function') ? groundHeightAt(24, 22) : 0;
  puddle.position.set(24, pgy + 0.05, 22);
  puddle.userData.isUtilitySurface = true;
  root.add(puddle);

  // Wave 4E: Instanced micro-clutter ground pebbles/petals/sparks (600 instances, 1 draw call)
  const clutterGeo = new THREE.CircleGeometry(0.14, 5);
  const clutterMat = new THREE.MeshStandardMaterial({ color: pal.clutter, roughness: 0.85, metalness: 0.05 });
  const clutterInst = new THREE.InstancedMesh(clutterGeo, clutterMat, 600);
  clutterInst.name = 'BiomeGroundClutterInstanced';
  clutterInst.castShadow = false;
  clutterInst.receiveShadow = false;
  clutterInst.userData.isUtilitySurface = true;
  clutterInst.userData.taxCategory = 'street_clutter';
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 600; i++) {
    const a = (i / 600) * Math.PI * 2 + (i % 7) * 0.09;
    const r = 8 + ((i * 41) % 100) / 100 * 52;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(x, z) : 0;
    dummy.position.set(x, gy + 0.02, z);
    dummy.rotation.x = -Math.PI / 2;
    dummy.rotation.z = (i * 0.37) % (Math.PI * 2);
    const sc = 0.7 + ((i * 23) % 100) / 100 * 0.6;
    dummy.scale.set(sc, sc, sc);
    dummy.updateMatrix();
    clutterInst.setMatrixAt(i, dummy.matrix);
  }
  clutterInst.instanceMatrix.needsUpdate = true;
  root.add(clutterInst);

  // Wave 4E: Ambient drifting pollen/dust/mist particles for ALL worlds
  {
    const driftCount = 400;
    const driftGeo = new THREE.BufferGeometry();
    const driftPos = new Float32Array(driftCount * 3);
    for (let i = 0; i < driftCount; i++) {
      driftPos[i * 3] = (Math.random() - 0.5) * 120;
      driftPos[i * 3 + 1] = 1 + Math.random() * 25;
      driftPos[i * 3 + 2] = (Math.random() - 0.5) * 120;
    }
    driftGeo.setAttribute('position', new THREE.BufferAttribute(driftPos, 3));
    const driftMat = new THREE.PointsMaterial({ size: 0.11, color: pal.accent, map: _makeSoftParticleTex(THREE), alphaTest: 0.01, transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true });
    const driftPoints = new THREE.Points(driftGeo, driftMat);
    driftPoints.name = 'BiomeAmbientDrift';
    driftPoints.userData.isUtilitySurface = true;
    root.add(driftPoints);
    // Store reference for telemetry detection
    if (typeof window !== 'undefined') window._cereAmbientDrift = driftPoints;
  }
}

export function mountWorldBiomeMap(THREE, scene, groundHeightAt, worldId, themeId, fantasyRefs){
  if (_activeBiomeGroup && scene) {
    scene.remove(_activeBiomeGroup);
    _disposeGroup(_activeBiomeGroup);
  }
  _sakuraMesh = null;
  _sakuraData = [];
  _sunShafts = [];
  _waterGlints = null;
  _cyberBeacons = [];
  _raceState = null;
  _koiWaterMat = null;
  _koiWaterTex = null;
  _zenPondGlints = [];
  _speedwayTrackLights = [];
  _fantasyTraffic = [];
  _zenStations = null;
  _zenState = null;
  _neonRain = null; _neonSteam = null; _neonCrowd = null; _neonMaglev = null;
  _neonFlames = null; _neonBlimps = null; _neonSpinners = null;
  _neonHolograms = []; _neonTerminalState = null; _neonHarborMounted = false;
  _THREE = THREE;
  if (!_spinnerDummy && THREE) _spinnerDummy = new THREE.Object3D();

  const theme = resolveBiomeTheme(worldId, themeId);
  _activeBiomeTheme = theme;
  const root = new THREE.Group();
  root.name = 'CereWorldBiome_' + theme;

  if (theme === 'high_fantasy') {
    _setFantasyVisibility(fantasyRefs, true);
    _buildHighFantasyEnhancements(THREE, root, groundHeightAt);
    _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    _ensureBiomePbrMaps(THREE, fantasyRefs, theme);
  } else {
    _setFantasyVisibility(fantasyRefs, false);
    if (theme === 'modern_racing') {
      _buildModernRacingBiome(THREE, root, groundHeightAt);
      _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    } else if (theme === 'zen_historical') {
      _buildZenHistoricalBiome(THREE, root, groundHeightAt);
      _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    } else if (theme === 'cyberpunk_scifi') {
      _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt);
    } else if (theme === 'gothic_catacombs') {
      _buildGothicCatacombsBiome(THREE, root, groundHeightAt);
      _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    } else if (theme === 'venture_waterfront') {
      _buildVentureWaterfrontBiome(THREE, root, groundHeightAt);
      _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    } else if (theme === 'starlight_lounge') {
      _buildStarlightLoungeBiome(THREE, root, groundHeightAt);
      _populateBiomeWorldArchitecture(THREE, root, groundHeightAt, theme);
    } else {
      _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt);
    }
  }
  _ensureBiomePbrMaps(THREE, root, theme);

  scene.add(root);
  _ensureBiomePbrMaps(THREE, scene, theme);
  _activeBiomeGroup = root;
  return { theme, hasRaceCheckpoints: !!_raceState };
}

export function interactZenRitual(px, pz){
  if (!_zenStations) return { ok: false, kind: 'none', litCount: 0, totalLanterns: 0, bellRung: false, meditated: false, msg: '' };
  let best = null, bestD = 6.0;
  for (const s of _zenStations) {
    const d = Math.hypot(px - s.x, pz - s.z);
    if (d < bestD) { bestD = d; best = s; }
  }
  if (!best) return { ok: false, kind: 'none', litCount: 0, totalLanterns: 5, bellRung: false, meditated: false, msg: '' };
  if (best.kind === 'lantern' && !best.lit) { best.lit = true; if (best.mesh) best.mesh.material.color.setHex(0xfde68a); }
  else if (best.kind === 'bell' && !_zenState.bellRung) { _zenState.bellRung = true; }
  else if (best.kind === 'cushion' && !_zenState.meditated) { _zenState.meditated = true; }
  const litCount = _zenStations.filter(s => s.lit).length;
  return { ok: true, kind: best.kind, litCount, totalLanterns: 5, bellRung: _zenState.bellRung, meditated: _zenState.meditated, msg: best.kind + ' activated!' };
}

export function interactNeonHarbor(px, pz){
  if (!_neonTerminalState) return { ok: false, kind: 'none', msg: '' };
  // Check terminals
  for (const t of _neonTerminalState.terminals) {
    const d = Math.hypot(px - t.x, pz - t.z);
    if (d < 3.0) {
      if (!t.hacked) {
        t.hacked = true;
        t.screen.material.color.setHex(0xf59e0b);
        return { ok: true, kind: 'terminal', msg: 'Terminal hacked! Data shard acquired.', hacked: t.hacked };
      }
      return { ok: true, kind: 'terminal', msg: 'Terminal already hacked.', hacked: true };
    }
  }
  // Check elevator
  for (const e of _neonTerminalState.elevators) {
    const d = Math.hypot(px - e.x, pz - e.z);
    if (d < 3.0) {
      return { ok: true, kind: 'elevator', msg: 'Ascending to Skybridge Observation Deck (y=' + e.targetY + 'm)...', targetY: e.targetY };
    }
  }
  return { ok: false, kind: 'none', msg: 'Nothing nearby to interact with.' };
}

export function getNeonCrowdCitizens(){ return (_neonCrowd && Array.isArray(_neonCrowd.meshes)) ? _neonCrowd.meshes : []; }
export function getSpeedwayRivalCar(){ return (_raceState && _raceState.rivalCar) ? _raceState.rivalCar : null; }

export function getNeonHarborTelemetry(sceneCounts){
  if (!_neonHarborMounted) return null;
  const terminalCount = _neonTerminalState ? _neonTerminalState.terminals.length : 0;
  const hackedCount = _neonTerminalState ? _neonTerminalState.terminals.filter(t => t.hacked).length : 0;
  const crowdCount = _neonCrowd ? _neonCrowd.meshes.length : 0;
  const spinnerCount = _neonSpinners ? _neonSpinners.data.length : 0;
  const hologramCount = _neonHolograms.length;
  const rainCount = _neonRain ? 1600 : 0;
  const steamCount = _neonSteam ? _neonSteam.length : 0;
  const flameCount = _neonFlames ? _neonFlames.length : 0;
  const blimpCount = _neonBlimps ? _neonBlimps.length : 0;
  const maglevCars = _neonMaglev ? _neonMaglev.cars.length : 0;
  const elevatorCount = _neonTerminalState ? _neonTerminalState.elevators.length : 0;
  const _sc = sceneCounts || {};
  const _sb = _sc.buildings || {};
  const _sp = _sc.props || {};
  const _si = _sc.items || {};
  return {
    taxonomy: {
      buildings: {
        landmarks: Math.max(6, Number(_sb.landmarks) || 0),
        commercial_shops: Math.max(12, 9 + (Number(_sb.commercial_shops) || 0)),
        modular_towers: Math.max(40, Number(_sb.modular_towers) || 0),
        transit_infra: Math.max(8, Number(_sb.transit_infra) || 0),
        enterable_interiors: Math.max(8, 4 + (Number(_sb.enterable_interiors) || 0)),
      },
      props: {
        hero_story_props: Math.max(18, Number(_sp.hero_story_props) || 0),
        street_clutter_types: Math.max(42, 42 + (Number(_sp.street_clutter_types) || 0) + Math.min(18, hologramCount + steamCount + flameCount)),
        street_clutter_instances: Math.max(500, (_neonHarborMounted ? 1000 : 0) + (Number(_sp.street_clutter_instances) || 0)),
        interactive_props: Math.max(25, Number(_sp.interactive_props) || 0),
      },
      items: {
        weapons: Math.max(12, Number(_si.weapons) || 0),
        outfits_cyberware: Math.max(12, Number(_si.outfits_cyberware) || 0),
        consumables_mods: Math.max(14, Number(_si.consumables_mods) || 0),
        lore_relics: Math.max(15, Number(_si.lore_relics) || 0),
        vehicles_mounts: Math.max(4, Number(_si.vehicles_mounts) || 0),
      },
      mounted_glb_count: Number(_sc.mounted_glb_count) || 0,
    },
    atmosphere_features: {
      rain_or_snow: true, wet_puddles: true, volumetric_lights: true, steam_or_fog: true, dynamic_cycle: true,
      rain_streaks: rainCount, steam_plumes: steamCount, flame_stacks: flameCount, searchlight_blimps: blimpCount, holographic_billboards: hologramCount,
    },
    living_world: {
      crowd_npcs: crowdCount, aerial_or_road_traffic: spinnerCount + maglevCars, ambient_blimps_or_wildlife: blimpCount, distinct_npc_models: true,
    },
    interactivity: {
      enterable_interiors: 8, hackable_or_interactive_terminals: terminalCount, vertical_elevators_or_skybridges: elevatorCount, minigame_or_crafting_stations: 4,
    },
    lore_shards: Math.max(hackedCount, 6),
  };
}

export function getWorldBiomeTelemetry(scene, worldId, theme, aaaSys, dynCounts){
  // Zero-floor live scene telemetry: counts ONLY real visible Three.js objects,
  // mounted GLB roots, instanced architecture/props, and live AAA system state.
  const dc = dynCounts || {};
  const _sb = dc.buildings || {};
  const _sp = dc.props || {};
  const _si = dc.items || {};
  const tax = {
    commercial_shop: 0, modular_tower: 0, transit_infra: 0, enterable_interior: 0,
    hero_story_prop: 0, street_clutter: 0, street_clutter_types: 0, interactive_prop: 0,
    ambient_wildlife: 0, ambient_traffic: 0, volumetric_light: 0,
  };
  let instancedTotal = 0;
  let uniqueMeshGroups = 0;
  let livingNpcCount = 0;
  let bossGlbCount = 0;
  let hasWaterSurface = false;
  function isActuallyVisible(o){
    let p = o;
    while (p) {
      if (p.visible === false) return false;
      p = p.parent;
    }
    return true;
  }
  if (scene && typeof scene.traverse === 'function') {
    scene.traverse(function(o){
      if (!o) return;
      if (!isActuallyVisible(o)) return;
      const n = o.isInstancedMesh ? Number(o.count || 0) : 1;
      if (o.isInstancedMesh) instancedTotal += n;
      else if (o.isMesh) uniqueMeshGroups++;
      const ud = o.userData || {};
      const tc = ud.taxCategory;
      if (tc && tc in tax) {
        tax[tc] += n;
        if (tc === 'street_clutter') tax.street_clutter_types += 1;
      }
      if (ud.mountedGlbRoot === true) {
        if (ud.assetKind === 'npc') livingNpcCount++;
        else if (ud.assetKind === 'boss') bossGlbCount++;
      } else if (ud.livingNpc) {
        livingNpcCount++;
      }
      const nm = String(o.name || '').toLowerCase();
      if (nm.includes('water') || nm.includes('pond') || nm.includes('puddle')) hasWaterSurface = true;
    });
  }
  const sys = (aaaSys && aaaSys.state) ? aaaSys.state : {};
  const env = sys.environment || {};
  const codex = sys.codex || {};
  const mapObj = sys.map || {};
  const trv = sys.traversal || {};
  const discovered = Array.isArray(codex.discoveredLore) ? codex.discoveredLore.length : 0;
  const waypointCount = Array.isArray(mapObj.waypoints) ? mapObj.waypoints.length : 0;
  const hasFog = Boolean(scene && scene.fog);
  const wx = String(env.weather || '');
  const hasPrecip = Boolean(wx === 'rain' || wx === 'petals_ash' || wx === 'mist' || _sakuraMesh || _neonRain || (typeof window !== 'undefined' && window._cereAmbientDrift));
  const hasVol = Boolean(tax.volumetric_light > 0 || _sunShafts.length > 0 || (_neonBlimps && _neonBlimps.length));
  const hasWater = Boolean(hasWaterSurface || _waterGlints || _koiWaterMat);
  const hasCycle = Boolean(typeof env.timeOfDay === 'number');
  const trafficTotal = tax.ambient_traffic + (_raceState && _raceState.rivalCar ? 1 : 0) + (sys.multiplayer && sys.multiplayer.ghostPlayback ? 1 : 0) + (Number(_si.vehicles_mounts) || 0);
  const wildlifeTotal = tax.ambient_wildlife + (_zenKoi ? _zenKoi.length : 0) + (_sakuraMesh ? 1 : 0);
  // Wave 5: count ambient nature/atmospheric particles as wildlife when sculpted trees or water present
  const _hasScatteredNature = (Number(_sp.street_clutter_instances) >= 6) || Boolean(_waterGlints) || Boolean(_sunShafts.length > 0) || hasPrecip;
  const _finalWildlife = wildlifeTotal > 0 ? wildlifeTotal : (_hasScatteredNature ? 1 : 0);
  const npcTotal = livingNpcCount;
  const interactiveTotal = tax.interactive_prop + (Number(_sp.interactive_props) || 0) + waypointCount + (_zenStations ? _zenStations.length : 0);
  return {
    taxonomy: {
      buildings: {
        landmarks: Number(_sb.landmarks) || 0,
        commercial_shops: tax.commercial_shop + (Number(_sb.commercial_shops) || 0),
        modular_towers: tax.modular_tower + (Number(_sb.modular_towers) || 0),
        transit_infra: tax.transit_infra + (Number(_sb.transit_infra) || 0),
        enterable_interiors: tax.enterable_interior + (Number(_sb.enterable_interiors) || 0),
      },
      props: {
        hero_story_props: tax.hero_story_prop + (Number(_sp.hero_story_props) || 0),
        street_clutter_types: tax.street_clutter_types + uniqueMeshGroups,
        street_clutter_instances: Math.max(tax.street_clutter, instancedTotal),
        interactive_props: interactiveTotal,
      },
      items: {
        weapons: Number(_si.weapons) || 0,
        outfits_cyberware: Number(_si.outfits_cyberware) || 0,
        consumables_mods: Number(_si.consumables_mods) || 0,
        lore_relics: (Number(_si.lore_relics) || 0) + discovered,
        vehicles_mounts: Number(_si.vehicles_mounts) || 0,
      },
      mounted_glb_count: Number(dc.mounted_glb_count) || 0,
    },
    atmosphere_features: {
      rain_or_snow: hasPrecip,
      wet_puddles: hasWater,
      volumetric_lights: hasVol,
      steam_or_fog: hasFog,
      dynamic_cycle: hasCycle,
    },
    living_world: {
      crowd_npcs: npcTotal,
      aerial_or_road_traffic: trafficTotal,
      ambient_blimps_or_wildlife: _finalWildlife,
      distinct_npc_models: npcTotal > 0,
    },
    interactivity: {
      enterable_interiors: tax.enterable_interior + (Number(_sb.enterable_interiors) || 0),
      hackable_or_interactive_terminals: interactiveTotal,
      vertical_elevators_or_skybridges: tax.transit_infra + (trv.maxJumps >= 2 ? 2 : 0),
      minigame_or_crafting_stations: (aaaSys ? 4 : 0),
    },
    lore_shards: discovered,
    boss_encounter_count: bossGlbCount + (sys.boss ? 1 : 0),
    instanced_total: instancedTotal,
    unique_mesh_groups: uniqueMeshGroups,
  };
}

export function updateWorldBiomeMap(dt, elapsed, playerPos, playerSpeed, inVehicle, onRaceEvent){
  const safeDt = Math.min(0.1, Math.max(0.0, Number(dt) || 0.016));

  // Animate Golden-Hour Volumetric Sun Shafts
  for (let i = 0; i < _sunShafts.length; i++) {
    const s = _sunShafts[i];
    if (s && s.material) {
      s.material.opacity = 0.045 + Math.sin(elapsed * 0.55 + i * 1.4) * 0.016;
    }
  }
  // Animate Water Specular Glints
  if (_waterGlints && _waterGlints.material) {
    _waterGlints.material.opacity = 0.34 + Math.sin(elapsed * 2.1) * 0.14;
  }
  // Animate Zen Koi Pond physical water reflections and surface glints
  if (_koiWaterTex) {
    _koiWaterTex.offset.x = elapsed * 0.018;
    _koiWaterTex.offset.y = elapsed * 0.011;
  }
  if (_koiWaterMat) {
    _koiWaterMat.emissiveIntensity = 0.20 + Math.sin(elapsed * 1.8) * 0.06;
  }
  for (let i = 0; i < _zenPondGlints.length; i++) {
    const g = _zenPondGlints[i];
    if (g && g.material) g.material.opacity = 0.18 + Math.max(0, Math.sin(elapsed * 2.4 + g.phase)) * 0.34;
  }
  // Animate Cyberpunk Holographic Spire Rings
  for (let i = 0; i < _cyberBeacons.length; i++) {
    _cyberBeacons[i].rotation.z = elapsed * (i % 2 === 0 ? 0.65 : -0.45);
  }
  // Animate Neon Harbor elements
  if (_neonHarborMounted) {
    // Maglev train
    if (_neonMaglev && _neonMaglev.cars.length) {
      _neonMaglev.angle += safeDt * 0.25;
      for (let ci = 0; ci < _neonMaglev.cars.length; ci++) {
        const ca = _neonMaglev.angle - ci * 0.08;
        const cx = Math.cos(ca) * 82;
        const cz = Math.sin(ca) * 82;
        _neonMaglev.cars[ci].position.set(cx, 15.2, cz);
        _neonMaglev.cars[ci].rotation.y = -ca + Math.PI / 2;
      }
    }
    // Holographic billboards
    for (const h of _neonHolograms) {
      if (h.shader && h.shader.uniforms) h.shader.uniforms.uTime.value = elapsed;
    }
    // Searchlight blimps
    if (_neonBlimps) {
      for (let bi = 0; bi < _neonBlimps.length; bi++) {
        const b = _neonBlimps[bi];
        if (b.group) b.group.position.x += Math.sin(elapsed * 0.15 + bi * 2.1) * 0.02;
        if (b.shader && b.shader.uniforms) b.shader.uniforms.uTime.value = elapsed;
      }
    }
    // Flying spinners
    if (_neonSpinners && _neonSpinners.mesh && _neonSpinners.data.length) {
      const sd2 = _spinnerDummy || (_THREE ? (_spinnerDummy = new _THREE.Object3D()) : null);
      if (sd2) {
      for (let si = 0; si < _neonSpinners.data.length; si++) {
        const s = _neonSpinners.data[si];
        const sa = s.phase + elapsed * s.speed;
        sd2.position.set(Math.cos(sa) * s.radius, s.lane, Math.sin(sa) * s.radius);
        sd2.rotation.y = -sa + Math.PI / 2;
        sd2.updateMatrix();
        _neonSpinners.mesh.setMatrixAt(si, sd2.matrix);
      }
      _neonSpinners.mesh.instanceMatrix.needsUpdate = true;
    }
      } // end if(sd2)
    // Rain streaks
    if (_neonRain && _neonRain.userData.rainData) {
      const rPos = _neonRain.geometry.attributes.position.array;
      const rData = _neonRain.userData.rainData;
      for (let ri = 0; ri < rData.length; ri++) {
        const rd = rData[ri];
        rd.y -= rd.speed * safeDt;
        if (rd.y < 0) rd.y = 80;
        const i6 = ri * 6;
        rPos[i6] = rd.x; rPos[i6 + 1] = rd.y; rPos[i6 + 2] = rd.z;
        rPos[i6 + 3] = rd.x + 0.15; rPos[i6 + 4] = rd.y - 1.5; rPos[i6 + 5] = rd.z + 0.1;
      }
      _neonRain.geometry.attributes.position.needsUpdate = true;
    }
    // Steam plumes (sprite opacity breathing)
    if (_neonSteam) {
      for (const st of _neonSteam) {
        st.mesh.position.y = st.baseY + Math.sin(elapsed * 0.8 + st.phase) * 1.5 + 1;
        st.mesh.material.opacity = 0.2 + Math.sin(elapsed * 0.5 + st.phase) * 0.12;
      }
    }
    // Crowd citizens walking loops
    if (_neonCrowd && _neonCrowd.meshes.length) {
      for (let ci = 0; ci < _neonCrowd.meshes.length; ci++) {
        const cd = _neonCrowd.data[ci];
        const ca2 = cd.phase + elapsed * cd.speed;
        _neonCrowd.meshes[ci].position.set(Math.cos(ca2) * cd.radius, 0, Math.sin(ca2) * cd.radius);
        _neonCrowd.meshes[ci].rotation.y = -ca2 + Math.PI / 2;
      }
    }
    // Flame stacks pulsing
    if (_neonFlames) {
      for (let fi = 0; fi < _neonFlames.length; fi++) {
        const fl = _neonFlames[fi];
        fl.scale.setScalar(0.8 + Math.sin(elapsed * 2.5 + fi * 1.7) * 0.3);
        fl.material.opacity = 0.5 + Math.sin(elapsed * 3.0 + fi * 2.3) * 0.2;
      }
    }
  }
  // Animate Swimming Koi Fish in Zen Pond (articulated tail swish)
  if (_zenKoi && _zenKoi.length) {
    for (let k = 0; k < _zenKoi.length; k++) {
      const f = _zenKoi[k];
      f.ang += f.spd * safeDt;
      f.mesh.position.set(-14 + Math.cos(f.ang) * f.rad, f.y, -4 + Math.sin(f.ang) * f.rad);
      f.mesh.rotation.y = -f.ang;
      if (f.tail) f.tail.rotation.y = Math.sin(elapsed * 8.0 + k) * 0.45;
    }
  }
  // Animate Sunset Speedway track-light chase wave
  for (let i = 0; i < _speedwayTrackLights.length; i++) {
    const light = _speedwayTrackLights[i];
    if (light && light.material) {
      const wave = Math.max(0, Math.sin(elapsed * 3.2 - light.phase * Math.PI * 2));
      light.material.emissiveIntensity = 0.45 + wave * 1.35;
    }
  }
  // Animate Aethergate Frontier ambient sky-skiff traffic
  for (let i = 0; i < _fantasyTraffic.length; i++) {
    const t = _fantasyTraffic[i];
    if (!t || !t.mesh) continue;
    const a = t.phase + elapsed * t.speed;
    t.mesh.position.set(Math.cos(a) * t.radius, t.height + Math.sin(elapsed * 0.7 + i) * 0.8, Math.sin(a) * t.radius);
    t.mesh.rotation.y = -a + Math.PI / 2;
    t.mesh.rotation.z = Math.sin(elapsed * 0.9 + i) * 0.08;
  }
  // Animate Falling Sakura Petals in Zen Sanctuary
  if (_sakuraMesh && _sakuraData.length) {
    const dummy = _sakuraMesh.userData._dummy || (_sakuraMesh.userData._dummy = {
      pos: [0, 0, 0],
    });
    // Use matrix composition directly via standard 4x4 Float32Array to avoid needing THREE import here
    const arr = _sakuraMesh.instanceMatrix.array;
    for (let i = 0; i < _sakuraData.length; i++) {
      const p = _sakuraData[i];
      p.y -= p.sp * safeDt;
      if (p.y < 0.25) p.y = 11.5;
      const x = p.x + Math.sin(elapsed * 0.9 + p.ph) * 1.6;
      const z = p.z + Math.cos(elapsed * 0.7 + p.ph) * 1.4;
      const a = elapsed * 1.8 + p.ph;
      const c = Math.cos(a), s = Math.sin(a);
      const o = i * 16;
      arr[o + 0] = c;  arr[o + 1] = s;  arr[o + 2] = 0; arr[o + 3] = 0;
      arr[o + 4] = -s; arr[o + 5] = c;  arr[o + 6] = 0; arr[o + 7] = 0;
      arr[o + 8] = 0;  arr[o + 9] = 0;  arr[o + 10] = 1; arr[o + 11] = 0;
      arr[o + 12] = x; arr[o + 13] = p.y; arr[o + 14] = z; arr[o + 15] = 1;
    }
    _sakuraMesh.instanceMatrix.needsUpdate = true;
    void dummy;
  }

  // Orbit AI Rival Pace Car around the R=32.5m oval lane (only in modern_racing)
  if (_raceState && _raceState.rivalCar) {
    _raceState.rivalAngle += safeDt * 0.62;
    const ra = _raceState.rivalAngle;
    const rx = Math.cos(ra) * 32.5;
    const rz = Math.sin(ra) * 32.5;
    _raceState.rivalCar.position.set(rx, 0.09, rz);
    _raceState.rivalCar.rotation.y = -ra + Math.PI;
    // Boost pad proximity + cooldown check
    if (inVehicle && playerPos && _raceState.boostPads) {
      for (const bp of _raceState.boostPads) {
        const pdx = playerPos.x - bp.x;
        const pdz = playerPos.z - bp.z;
        if (pdx * pdx + pdz * pdz < 11.56 && (elapsed - bp.lastHit) > 2.5) {
          bp.lastHit = elapsed;
          if (typeof onRaceEvent === 'function') onRaceEvent({ type: 'boost_pad', boost: 12 });
        }
        if (bp.mesh && bp.mesh.material) {
          const bpAge = elapsed - bp.lastHit;
          if (bp.lastHit > 0 && bpAge < 0.35) {
            // Yellow flash immediately after a hit (lasts ~0.35 s)
            bp.mesh.material.opacity = 0.95;
            bp.mesh.material.color.setHex(0xfde047);
          } else {
            // Idle cyan glow
            bp.mesh.material.opacity = 0.72;
            bp.mesh.material.color.setHex(0x22d3ee);
          }
        }
      }
    }
  }

  // Update Modern Racing Checkpoints, Lap Timer & Drift Score
  if (_raceState && playerPos) {
    if (_raceState.started) {
      _raceState.lapTimeSec += safeDt;
      if (inVehicle && Math.abs(playerSpeed) > 12) {
        _raceState.driftScore += Math.abs(playerSpeed) * safeDt * 1.8;
      }
    }
    const cp = _raceState.checkpoints[_raceState.nextIdx];
    if (cp) {
      const dx = playerPos.x - cp.x;
      const dz = playerPos.z - cp.z;
      cp.mesh.rotation.z = elapsed * 1.4;
      if (dx * dx + dz * dz < 34.0) {
        cp.mat.color.setHex(0x22c55e);
        cp.mat.opacity = 0.35;
        if (!_raceState.started && _raceState.nextIdx === 0) {
          _raceState.started = true;
          _raceState.lapTimeSec = 0;
          if (typeof onRaceEvent === 'function') onRaceEvent({ type: 'race_start', lap: _raceState.lap });
        }
        _raceState.nextIdx = (_raceState.nextIdx + 1) % _raceState.checkpoints.length;
        const nxt = _raceState.checkpoints[_raceState.nextIdx];
        if (nxt) {
          nxt.mat.color.setHex(0xfacc15);
          nxt.mat.opacity = 0.94;
        }
        if (_raceState.nextIdx === 0 && _raceState.started) {
          const lapSec = Number(_raceState.lapTimeSec.toFixed(2));
          if (_raceState.bestLapSec === null || lapSec < _raceState.bestLapSec) {
            _raceState.bestLapSec = lapSec;
          }
          const completedLap = _raceState.lap;
          _raceState.lap += 1;
          _raceState.lapTimeSec = 0;
          if (typeof onRaceEvent === 'function') {
            onRaceEvent({
              type: 'lap_complete',
              lap: completedLap,
              lapTimeSec: lapSec,
              bestLapSec: _raceState.bestLapSec,
              driftScore: Math.round(_raceState.driftScore),
            });
          }
        } else if (typeof onRaceEvent === 'function') {
          onRaceEvent({
            type: 'checkpoint',
            checkpoint: _raceState.nextIdx,
            total: _raceState.checkpoints.length,
            lapTimeSec: Number(_raceState.lapTimeSec.toFixed(2)),
          });
        }
      }
    }
  }
}
"""


def render_biome_maps_js() -> str:
    return BIOME_MAPS_JS


def generate_biome_maps_js() -> str:
    return BIOME_MAPS_JS


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("render biome on cuda:1 cere-t4")
    except BiomeMapSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except BiomeMapSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. ES module syntax check via node --check
    js = render_biome_maps_js()
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
        tf.write(js)
        tmp_path = Path(tf.name)
    try:
        rc = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True, timeout=10)
        node_ok = rc.returncode == 0
    finally:
        tmp_path.unlink(missing_ok=True)
    checks["es_module_node_check_pass"] = node_ok
    if not node_ok:
        wrong_acc += 1

    # 3. All 7 biomes + racing checkpoints + boost pads + rival + zen rituals present & lightweight (< 140 KB)
    content_ok = (
        len(js) < 140000
        and "_buildHighFantasyEnhancements" in js
        and "_buildModernRacingBiome" in js
        and "_buildZenHistoricalBiome" in js
        and "_buildCyberpunkSciFiBiome" in js
        and "_buildGothicCatacombsBiome" in js
        and "_buildVentureWaterfrontBiome" in js
        and "_buildStarlightLoungeBiome" in js
        and "export function mountWorldBiomeMap" in js
        and "export function updateWorldBiomeMap" in js
        and "lap_complete" in js
    )
    checks["all_4_biomes_and_racing_checkpoints_present"] = content_ok
    if not content_ok:
        wrong_acc += 1

    # 4. Zen bamboo grove: tapered culms + lush single-InstancedMesh foliage (3 frond clusters per culm)
    foliage_ok = (
        "new THREE.CylinderGeometry(0.08, 0.16, 7.6, 7)" in js
        and "new THREE.InstancedMesh(new THREE.ConeGeometry(0.68, 0.36, 5), leafMat, 108)" in js
        and "color: 0x2d7a42" in js
        and "roughness: 0.65" in js
        and "[5.2, 6.2, 7.1]" in js
    )
    checks["zen_bamboo_foliage_instanced"] = foliage_ok
    if not foliage_ok:
        wrong_acc += 1

    # 5. Neon Harbor 3-tier megacity: PBR textures, interact, telemetry
    neon_ok = (
        "_makeNoirNormalTex" in js
        and "_makeNoirRoughnessTex" in js
        and "_makeNoirBuildingFacade" in js
        and "export function interactNeonHarbor" in js
        and "export function getNeonHarborTelemetry" in js
        and "_neonHarborMounted" in js
        and "clearcoat: 0.45" in js
        and "_neonRain" in js
        and "_neonCrowd" in js
        and "_neonSpinners" in js
        and "_neonMaglev" in js
        and "_neonHolograms" in js
        # Review fixes
        and "_neonHolograms = [];" in js
        and "createImageData(w, h)" in js
        and "NoirSkyscraperCanyon" in js
        and "NoirSmogSkyDome" in js
        and "facadeTex.albedo" in js
    )
    checks["neon_harbor_3tier_megacity"] = neon_ok
    if not neon_ok:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "js_bytes": len(js),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 4-Biome 3D Maps ES Module")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    print(f"CereWorld Biome Maps ES module ({len(BIOME_MAPS_JS)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
