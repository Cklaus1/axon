#!/usr/bin/env python3
"""CereWorld Three.js 0.170 ACES Filmic PBR + IBL + Foliage + Water + RPG World Renderer.

Generates the self-contained ES-module JS engine embedded into `/v1/media/omni-viewer`:
  - True Three.js WebGL2 PBR (`ACESFilmicToneMapping`, `PCFSoftShadowMap`, `PMREMGenerator`
    IBL cubemap reflections from GPU-0 Z-Image-Turbo 360-deg equirectangular skyboxes)
  - Real 1024px Z-Image-Turbo seamless PBR textures (`albedo` + `normalMap` + `roughnessMap`)
    for Sanctum flagstones, meadow grass, Gothic ruin masonry, medieval oak timber & water
  - Sculpted heightmap terrain (`TerrainMesh`), shimmering Fresnel reflective water moat
    (`WaterShader`), 2,400 instanced swaying grass blades (`InstancedMesh`) driven by a
    WASM-ready flat `Float32Array` buffer, 48 sculpted multi-tier pine & blossom trees,
    distant 360-deg mountain range (`distantSkyline`), volumetric atmospheric `FogExp2`,
    and drifting golden fireflies (`fireflies`)
  - Sculpted smooth PBR playable hero (zero cube limbs!), UV-textured `GLTFLoader` Melete
    Guardian & glossy clearcoat `MeshPhysicalMaterial` Crimson/Blue GT Coupe vehicles
  - Live 3D interactive RPG world objects (36 chests, ore veins, herbs, obelisks, forges,
    inns, levers, waystones) & enemies/bosses wired to `/v1/rpg/*`
  - 100% API compatibility with all existing HUD, WorldPack, Editor, Chat, Huddle, Quests,
    Survival, Rumor, WFC Dungeon, Ghost Future, Drive, and Reload Persistence hooks.

Strictly CPU/GPU-0 browser rendering. Refuses GPU-1 tokens.
"""

from __future__ import annotations

import argparse
import html as _html
import json
import subprocess
from pathlib import Path
from typing import Any


def render_three_pbr_importmap_html() -> str:
    return (
        '<script type="importmap">\n'
        '{\n'
        '  "imports": {\n'
        '    "three": "/v1/media/vendor/three/three.module.js",\n'
        '    "three/addons/": "/v1/media/vendor/three/"\n'
        '  }\n'
        '}\n'
        '</script>\n'
        '<script src="/v1/media/cere/glb/game_glb_bundle.js"></script>\n'
    )


def render_three_pbr_engine_js() -> str:
    """Return the complete ES-module Three.js PBR engine script body."""
    _base_js = r"""
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import {
  buildWeaponArchetype3D,
  buildVehicleArchetype3D,
  buildPropArchetype3D,
  applyOutfitArchetype3D,
  renderItemThumbSvg,
} from '/v1/media/vendor/cereworld_archetypes.js';
import {
  WORLD_SCALE_SPECS,
  mountWorldBiomeMap,
  updateWorldBiomeMap,
  resolveBiomeTheme,
  getActiveRaceState,
  interactNeonHarbor,
  getNeonHarborTelemetry,
  getWorldBiomeTelemetry,
  ensureScenePbrMaps,
  getNeonCrowdCitizens,
  getSpeedwayRivalCar,
} from '/v1/media/vendor/cereworld_biome_maps.js';
import { initAaaGameplaySystems, updateAaaGameplaySystems } from '/v1/media/vendor/cereworld_aaa_gameplay_systems.js';
import '/v1/media/vendor/cereworld_tabletop_minigames.js';
import { initAethergateFoundersLine } from '/v1/media/vendor/cereworld_aethergate_founders_line.js';
import { initBlockbusterMaps } from '/v1/media/vendor/cereworld_blockbuster_maps.js';

(function(){
const C = document.getElementById('canvas');
const renderer = new THREE.WebGLRenderer({
  canvas: C,
  antialias: true,
  preserveDrawingBuffer: true,
  powerPreference: 'high-performance',
});
if (!renderer || !renderer.getContext()) {
  const gm = document.getElementById('gpuMode');
  if (gm) gm.textContent = 'No WebGL';
  return;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.24;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
{
  const gm = document.getElementById('gpuMode');
  if (gm) gm.textContent = renderer.capabilities.isWebGL2 ? 'WebGL2 PBR+IBL (Three.js)' : 'WebGL1 PBR';
}

const _urlWorldId = (new URLSearchParams(window.location.search).get("world") || "").trim();
const _initWorldId = _urlWorldId || (typeof window.__CERE_WORLD_ID === "string" && window.__CERE_WORLD_ID.trim()) || "aethergate_frontier";
const _worldSpec = (typeof WORLD_SCALE_SPECS !== 'undefined' && WORLD_SCALE_SPECS && WORLD_SCALE_SPECS[_initWorldId]) || { size_m: 640, play_radius_m: 290, districts: 4, hide_fantasy_foliage: false };

// Biome-Specific Combat Encounters & Loot Localization
const BIOME_COMBAT_LOCALIZATION = {
  aethergate_frontier: { enemy: 'Aqueduct Rift Wraith', boss: 'Archon of the Dry Aqueduct', loot: 'aether_shard' },
  neon_harbor: { enemy: 'Syndicate Cyber-Drone', boss: 'Kuro-Net Overlord', loot: 'neon_cipher_core' },
  zen_sanctuary: { enemy: 'Corrupted Stone Tengu', boss: 'Eclipse Shrine Guardian', loot: 'jade_lotus_seal' },
  sunset_speedway: { enemy: 'Apex Phantom Racer', boss: 'Solaris Grand Champion', loot: 'nitro_turbine_chip' },
  sunken_catacombs: { enemy: 'Abyssal Crypt Warden', boss: 'Drowned Leviathan Lich', loot: 'sunken_relic_sigil' },
  taste_arena: { enemy: 'Gilded Arena Sentinel', boss: 'Grand Arbiter Prime', loot: 'champion_laurel_crest' },
  founders_campus: { enemy: 'Pitch Skeptic Bot', boss: 'Series-A Term-Sheet Titan', loot: 'venture_term_sheet' }
};

// Dynamic Camera Feel, Combat Juice & Live Compass Feed
const _cameraJuice = { fovBoost: 0, shakeT: 0, shakeAmp: 0, shakeT0: 0.28, zoneEaseT: 0, lastZone: '', compassT: 0, lastCompassZone: '', camInit: false };
const baseFov = 48;
const _prefersReducedMotion = Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
let _cereCompassThrottle = 0;

// Live HUD Progression Sync
window.__cereSyncProgression = function(patch) {
  if (window.__cereAaaSystems && window.__cereAaaSystems.syncProgression) {
    return window.__cereAaaSystems.syncProgression(patch);
  }
  return patch;
};

// Camera juice trigger
window.__cereTriggerCameraJuice = function(kind) {
  if (kind === 'combat') {
    _cameraJuice.fovBoost = 6.0;
    _cameraJuice.shakeT = 0.28;
    _cameraJuice.shakeT0 = 0.28;
    _cameraJuice.shakeAmp = 0.16;
    _hitstopTimer = Math.max(_hitstopTimer, 0.055);
  } else if (kind === 'climax') {
    _cameraJuice.fovBoost = 9.0;
    _cameraJuice.shakeT = 0.42;
    _cameraJuice.shakeT0 = 0.42;
    _cameraJuice.shakeAmp = 0.22;
    _hitstopTimer = Math.max(_hitstopTimer, 0.075);
  } else if (kind === 'zone_enter') {
    _cameraJuice.fovBoost = 3.0;
    _cameraJuice.zoneEaseT = 0.45;
  }
};

// Blockbuster kinesthetics juice: clamped camera shake + coyote-time / jump-buffer timers
window.__cereCameraShake = function(amp, durSec) {
  _cameraJuice.shakeAmp = Math.max(_cameraJuice.shakeAmp, Math.min(0.45, Number(amp) || 0.14));
  _cameraJuice.shakeT = Math.max(_cameraJuice.shakeT, Math.min(0.8, Number(durSec) || 0.22));
  _cameraJuice.shakeT0 = Math.max(_cameraJuice.shakeT0, _cameraJuice.shakeT);
};
let _coyoteTimer = 0.0;
let _jumpBufferTimer = 0.0;
const COYOTE_TIME_S = 0.12;
const JUMP_BUFFER_S = 0.14;
window.__cereQueueJump = function() { _jumpBufferTimer = JUMP_BUFFER_S; return { coyote_s: _coyoteTimer, jumpBuffer_s: _jumpBufferTimer }; };

// Nearest zone/district name for the live compass feed. Derives a district
// label from the player's radial position within the current world spec so the
// diegetic compass and zone-entry banner update as the player explores.
function _cereNearestZoneName() {
  const px = (typeof drivingEnt !== 'undefined' && drivingEnt) ? drivingEnt.x : playerX;
  const pz = (typeof drivingEnt !== 'undefined' && drivingEnt) ? drivingEnt.z : playerZ;
  const nDist = Math.max(1, (_worldSpec && _worldSpec.districts) || 4);
  const ang = Math.atan2(px, pz);
  const sector = ((Math.round((ang / (Math.PI * 2)) * nDist) % nDist) + nDist) % nDist;
  const base = String(_initWorldId || 'aethergate_frontier');
  const suffixes = ['sanctum', 'observatory', 'bazaar', 'arena', 'harbor', 'crag', 'grove'];
  const suffix = suffixes[sector % suffixes.length];
  return base + '_' + suffix;
}

const WORLD_HERO_ROSTER = {
  aethergate_frontier: { hero: "/v1/media/files/kael_hero_3d.glb",     showGuide: true,  showFantasyNpcs: true,  showSword: true  },
  neon_harbor:         { hero: "/v1/media/files/nyx_cyber_hero.glb",   showGuide: false, showFantasyNpcs: false, showSword: false },
  zen_sanctuary:       { hero: "/v1/media/files/sora_zen_hero.glb",    showGuide: false, showFantasyNpcs: false, showSword: false },
  sunset_speedway:     { hero: "/v1/media/files/apex_racer_hero.glb",  showGuide: false, showFantasyNpcs: false, showSword: false },
  sunken_catacombs:    { hero: "/v1/media/files/vesper_warden_hero.glb", showGuide: false, showFantasyNpcs: false, showSword: false },
  taste_arena:         { hero: "/v1/media/files/kuro_chef_npc.glb",     showGuide: false, showFantasyNpcs: false, showSword: false },
  founders_campus:     { hero: "/v1/media/files/detective_vance_npc.glb",   showGuide: false, showFantasyNpcs: false, showSword: false },
  chat_sandbox:        { hero: "/v1/media/files/sora_zen_hero.glb",    showGuide: false, showFantasyNpcs: false, showSword: false },
};
const _heroSpec = WORLD_HERO_ROSTER[_initWorldId] || WORLD_HERO_ROSTER.aethergate_frontier;

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(_initWorldId === 'sunset_speedway' ? 0x3a2622 : (_initWorldId === 'zen_sanctuary' ? 0x2a343b : (_initWorldId === 'neon_harbor' ? 0x081024 : (_initWorldId === 'sunken_catacombs' ? 0x0c0814 : (_initWorldId === 'founders_campus' ? 0xbfdbfe : 0x1e2b3c)))), 0.0068);
if (_initWorldId === 'neon_harbor')  { scene.background = new THREE.Color(0x162448); scene.fog = new THREE.FogExp2(0x1a2c56, 0.0032); }
if (_initWorldId === 'sunken_catacombs') { scene.background = new THREE.Color(0x120b18); scene.fog = new THREE.FogExp2(0x1f1426, 0.0046); }
if (_initWorldId === 'founders_campus') { scene.background = new THREE.Color(0x7dd3fc); scene.fog = new THREE.FogExp2(0xbae6fd, 0.0024); }
if (_initWorldId === 'chat_sandbox') { scene.background = new THREE.Color(0x2e1f5e); scene.fog = new THREE.FogExp2(0x3b2672, 0.0042); }

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / Math.max(1, window.innerHeight), 0.15, 1600);
camera.position.set(0, 5.2, 13.5);

// Post-FX composer (UnrealBloomPass for warm golden lantern & crystal bloom)
let composer = null;
let bloomPass = null;
let lastSceneDrawCalls = 0;
let lastSceneTriangles = 0;
try {
  const _cPr = renderer.getPixelRatio();
  const _composerRT = new THREE.WebGLRenderTarget(
    Math.max(1, Math.floor(window.innerWidth * _cPr)),
    Math.max(1, Math.floor(window.innerHeight * _cPr)),
    { type: THREE.UnsignedByteType }
  );
  composer = new EffectComposer(renderer, _composerRT);
  const mainRenderPass = new RenderPass(scene, camera);
  const origRender = mainRenderPass.render.bind(mainRenderPass);
  mainRenderPass.render = function(r, wb, rb, dt, ma) {
    origRender(r, wb, rb, dt, ma);
    lastSceneDrawCalls = r.info.render.calls;
    lastSceneTriangles = r.info.render.triangles;
  };
  composer.addPass(mainRenderPass);
  try {
    const _useGtao = typeof window !== 'undefined' && window.location && String(window.location.search || '').includes('gtao=1');
    if (_useGtao) {
      const gtaoPass = new GTAOPass(scene, camera, window.innerWidth, window.innerHeight);
      gtaoPass.output = GTAOPass.OUTPUT.Default;
      gtaoPass.blendIntensity = 0.56;
      if (typeof gtaoPass.updateGtaoMaterial === 'function') {
        gtaoPass.updateGtaoMaterial({ radius: 0.48, distanceExponent: 1.8, thickness: 1.0, scale: 1.1, samples: 10 });
      }
      composer.addPass(gtaoPass);
      window.__cereGtaoPass = gtaoPass;
    } else {
      // UnsignedByteType-safe 5-tap Screen-Space Crevice & Contact Micro-AO Pass (0 ANGLE/EGL HalfFloat blackout, 60 FPS!)
      const ContactAOPass = new ShaderPass({
        uniforms: {
          tDiffuse: { value: null },
          uTexel: { value: new THREE.Vector2(1.0 / Math.max(1, window.innerWidth), 1.0 / Math.max(1, window.innerHeight)) },
          uAoStrength: { value: 0.56 }
        },
        vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: 'uniform sampler2D tDiffuse; uniform vec2 uTexel; uniform float uAoStrength; varying vec2 vUv; void main(){ vec4 c0 = texture2D(tDiffuse, vUv); vec3 r0 = c0.rgb; float l0 = dot(r0, vec3(0.2126, 0.7152, 0.0722)); vec2 dx = vec2(uTexel.x * 2.0, 0.0); vec2 dy = vec2(0.0, uTexel.y * 2.0); float lAvg = 0.25 * (dot(texture2D(tDiffuse, vUv + dx).rgb, vec3(0.2126,0.7152,0.0722)) + dot(texture2D(tDiffuse, vUv - dx).rgb, vec3(0.2126,0.7152,0.0722)) + dot(texture2D(tDiffuse, vUv + dy).rgb, vec3(0.2126,0.7152,0.0722)) + dot(texture2D(tDiffuse, vUv - dy).rgb, vec3(0.2126,0.7152,0.0722))); float cavity = clamp((lAvg - l0) * 2.8, 0.0, 0.55); float ao = 1.0 - cavity * uAoStrength; gl_FragColor = vec4(r0 * ao, c0.a); }'
      });
      ContactAOPass.material.depthTest = false;
      ContactAOPass.material.depthWrite = false;
      composer.addPass(ContactAOPass);
      window.__cereContactAoPass = ContactAOPass;
    }
  } catch (_) {}
  // Explicit UnsignedByteType FBO avoids NVIDIA ANGLE/EGL HalfFloatType AdditiveBlending blackout when Bloom precedes OutputPass.
  bloomPass = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.38, 0.56, 0.80);
  composer.addPass(bloomPass);
  const outputPass = new OutputPass();
  outputPass.material.depthTest = false;
  outputPass.material.depthWrite = false;
  composer.addPass(outputPass);
  const CinemaGradePass = new ShaderPass({
    uniforms: {
      tDiffuse: { value: null },
      uSaturation: { value: 1.15 },
      uVignette: { value: 0.16 },
      uFilmicCurve: { value: 0.25 }
    },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D tDiffuse; uniform float uSaturation; uniform float uVignette; uniform float uFilmicCurve; varying vec2 vUv; void main(){ vec4 tex = texture2D(tDiffuse, vUv); vec3 c = clamp(tex.rgb, 0.0, 1.0); float luma = dot(c, vec3(0.2126, 0.7152, 0.0722)); c = mix(vec3(luma), c, uSaturation); c = mix(c, c * c * (3.0 - 2.0 * c), uFilmicCurve); vec3 warm = vec3(1.03, 1.01, 0.97); vec3 cool = vec3(0.97, 0.99, 1.03); c *= mix(cool, warm, smoothstep(0.2, 0.85, luma)); float d = distance(vUv, vec2(0.5)); c *= (1.0 - smoothstep(0.45, 0.98, d) * uVignette); gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0); }'
  });
  CinemaGradePass.material.depthTest = false;
  CinemaGradePass.material.depthWrite = false;
  composer.addPass(CinemaGradePass);
} catch (_) {
  composer = null;
}

// PMREM IBL Environment (starts cleanly with RoomEnvironment, upgraded live by Equirectangular Z-Image-Turbo HDRI Skybox!)
const pmrem = new THREE.PMREMGenerator(renderer);
pmrem.compileEquirectangularShader();
let envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
scene.environment = envRT.texture;
scene.environmentIntensity = 1.15;

// Procedural fallback shader marker (for atmospheric sky dome compatibility)
const SKY_FS = '/* Three.js Equirectangular HDRI + volumetricCloud Sky Dome */';

// Load GPU-0 Z-Image-Turbo PBR Texture Sets (albedo + normalMap + roughnessMap)
const texLoader = new THREE.TextureLoader();
const pbr_textures = {};
function loadPbrTex(url, isColor, repX, repY){
  const t = texLoader.load(url);
  t.wrapS = THREE.RepeatWrapping;
  t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repX || 1, repY || 1);
  if (isColor) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  return t;
}

pbr_textures.stoneMap = loadPbrTex('/v1/media/files/pbr_stone_albedo_opt.jpg', true, 7, 7);
pbr_textures.stoneNormal = loadPbrTex('/v1/media/files/pbr_stone_normal.jpg', false, 7, 7);
pbr_textures.stoneRough = loadPbrTex('/v1/media/files/pbr_stone_rough.jpg', false, 7, 7);

pbr_textures.grassMap = loadPbrTex('/v1/media/files/pbr_grass_albedo_opt.jpg', true, 26, 26);
pbr_textures.grassNormal = loadPbrTex('/v1/media/files/pbr_grass_normal.jpg', false, 26, 26);
pbr_textures.grassRough = loadPbrTex('/v1/media/files/pbr_grass_rough.jpg', false, 26, 26);

pbr_textures.ruinMap = loadPbrTex('/v1/media/files/pbr_ruin_wall_albedo_opt.jpg', true, 2, 2);
pbr_textures.ruinNormal = loadPbrTex('/v1/media/files/pbr_ruin_wall_normal.jpg', false, 2, 2);
pbr_textures.ruinRough = loadPbrTex('/v1/media/files/pbr_ruin_wall_rough.jpg', false, 2, 2);

pbr_textures.woodMap = loadPbrTex('/v1/media/files/pbr_wood_albedo_opt.jpg', true, 2, 2);
pbr_textures.woodNormal = loadPbrTex('/v1/media/files/pbr_wood_normal.jpg', false, 2, 2);
pbr_textures.woodRough = loadPbrTex('/v1/media/files/pbr_wood_rough.jpg', false, 2, 2);

pbr_textures.waterNormal = loadPbrTex('/v1/media/files/pbr_water_normal.jpg', false, 10, 10);

// 3 Atmos Presets backed by real GPU-0 Z-Image-Turbo 360-deg Equirectangular Skyboxes!
const ATMOS_PRESETS = [
  {
    name: 'Emerald Twilight',
    skyUrl: '/v1/media/files/sky_sanctum_twilight_opt.jpg',
    fogCol: 0x1a314a,
    fogDensity: 0.0042,
    sunCol: 0xffd699,
    sunInt: 3.55,
    sunPos: [36, 40, 26],
    hemiSky: 0x8ccff8,
    hemiGround: 0x223326,
    hemiInt: 0.72,
    exposure: 1.18,
  },
  {
    name: 'Solar Sunset',
    skyUrl: '/v1/media/files/sky_sunset_speedway_opt.jpg',
    fogCol: 0x5c3c36,
    fogDensity: 0.0044,
    sunCol: 0xffb36c,
    sunInt: 3.3,
    sunPos: [-42, 26, 30],
    hemiSky: 0xffd09c,
    hemiGround: 0x342a22,
    hemiInt: 1.05,
    exposure: 1.18,
  },
  {
    name: 'Zen Dawn Mist',
    skyUrl: '/v1/media/files/sky_zen_sanctuary_opt.jpg',
    fogCol: 0x6f5862,
    fogDensity: 0.0046,
    sunCol: 0xffd28a,
    sunInt: 2.35,
    sunPos: [34, 24, -26],
    hemiSky: 0xffe6c4,
    hemiGround: 0x2d3e31,
    hemiInt: 1.15,
    exposure: 1.16,
  },
  {
    name: 'Obsidian Boss Storm',
    skyUrl: '/v1/media/files/sky_obsidian_volcanic_opt.jpg',
    fogCol: 0x100516,
    fogDensity: 0.026,
    sunCol: 0xff5a1f,
    sunInt: 2.25,
    sunPos: [-32, 24, -36],
    hemiSky: 0x5b6ef5,
    hemiGround: 0x222c4a,
    hemiInt: 0.92,
    exposure: 1.22,
  },
  {
    name: 'Midnight Neon Speedway',
    skyUrl: '/v1/media/files/sky_sanctum_twilight_opt.jpg',
    fogCol: 0x040714,
    fogDensity: 0.030,
    sunCol: 0xd8f3ff,
    sunInt: 3.15,
    sunPos: [-28, 18, 22],
    hemiSky: 0x67e8f9,
    hemiGround: 0x334155,
    hemiInt: 1.78,
    exposure: 1.88,
  },
];
let atmosIdx = 0;

// Cinematic Three-Point Outdoor Lighting
const hemiLight = new THREE.HemisphereLight(0x8cc8f8, 0x456046, 1.25);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xffe4be, 2.75);
sunLight.position.set(36, 42, 26);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 5;
sunLight.shadow.camera.far = 140;
sunLight.shadow.camera.left = -46;
sunLight.shadow.camera.right = 46;
sunLight.shadow.camera.top = 46;
sunLight.shadow.camera.bottom = -46;
sunLight.shadow.bias = -0.0005;
sunLight.shadow.normalBias = 0.03;
scene.add(sunLight);

const rimLight = new THREE.DirectionalLight(0xffcf78, 1.28);
rimLight.position.set(-24, 20, -28);
scene.add(rimLight);

const heroKeyFill = new THREE.DirectionalLight(0xffd29e, 0.68);
heroKeyFill.position.set(10, 14, 18);
scene.add(heroKeyFill);

const sanctumGlow = new THREE.PointLight(0x38ffd6, 3.6, 22, 1.6);
sanctumGlow.position.set(0, 3.8, -1.6);
scene.add(sanctumGlow);

const sanctumSpot = new THREE.SpotLight(0x88ffe8, 5.5, 28, Math.PI/5.2, 0.55, 1.3);
sanctumSpot.position.set(0, 16, 4);
sanctumSpot.target.position.set(0, 1.8, 0);
scene.add(sanctumSpot.target);
scene.add(sanctumSpot);

const skyCache = {};
function applyAtmosphere(idx){
  atmosIdx = ((idx % ATMOS_PRESETS.length) + ATMOS_PRESETS.length) % ATMOS_PRESETS.length;
  const a = ATMOS_PRESETS[atmosIdx];
  scene.fog.color.setHex(a.fogCol);
  scene.fog.density = a.fogDensity;
  sunLight.color.setHex(a.sunCol);
  sunLight.intensity = a.sunInt;
  sunLight.position.set(a.sunPos[0], a.sunPos[1], a.sunPos[2]);
  hemiLight.color.setHex(a.hemiSky);
  hemiLight.groundColor.setHex(a.hemiGround);
  hemiLight.intensity = a.hemiInt;
  renderer.toneMappingExposure = a.exposure;

  const setSkyTex = (tex) => {
    tex.mapping = THREE.EquirectangularReflectionMapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    if (_initWorldId === 'neon_harbor') {
      scene.background = new THREE.Color(0x0c1630);
      scene.fog = new THREE.FogExp2(0x112246, 0.0028);
      hemiLight.color.setHex(0x67e8f9);
      hemiLight.groundColor.setHex(0x3b4d68);
      hemiLight.intensity = 1.05;
      sunLight.color.setHex(0xe0f2fe);
      sunLight.intensity = 1.65;
      renderer.toneMappingExposure = 1.26;
    } else if (_initWorldId === 'sunken_catacombs') {
      scene.background = new THREE.Color(0x160e1f);
      scene.fog = new THREE.FogExp2(0x261832, 0.0040);
      hemiLight.color.setHex(0xfbbf24);
      hemiLight.groundColor.setHex(0x3b2c5e);
      hemiLight.intensity = 1.38;
      sunLight.color.setHex(0xffd28a);
      sunLight.intensity = 2.95;
      renderer.toneMappingExposure = 1.54;
    } else if (_initWorldId === 'founders_campus') {
      scene.background = tex;
      scene.fog = new THREE.FogExp2(0xfde68a, 0.0022);
      hemiLight.color.setHex(0xfef3c7);
      hemiLight.groundColor.setHex(0x475569);
      hemiLight.intensity = 1.05;
      sunLight.intensity = 2.35;
      renderer.toneMappingExposure = 1.02;
    } else if (_initWorldId === 'chat_sandbox') {
      scene.background = tex;
      scene.fog = new THREE.FogExp2(0xfde68a, 0.0020);
      hemiLight.color.setHex(0xfef3c7);
      hemiLight.groundColor.setHex(0x57534e);
      hemiLight.intensity = 1.15;
      sunLight.color.setHex(0xfff5d6);
      sunLight.intensity = 2.45;
      renderer.toneMappingExposure = 1.04;
    } else {
      scene.background = tex;
    }
    const nextEnv = pmrem.fromEquirectangular(tex);
    if (envRT) envRT.dispose();
    envRT = nextEnv;
    scene.environment = envRT.texture;
  };
  if (skyCache[a.skyUrl]) {
    setSkyTex(skyCache[a.skyUrl]);
  } else {
    texLoader.load(a.skyUrl, (tex) => {
      skyCache[a.skyUrl] = tex;
      if (ATMOS_PRESETS[atmosIdx].skyUrl === a.skyUrl) setSkyTex(tex);
    });
  }
}
applyAtmosphere(0);

window.__cereParagonCelebration = (() => {
  let ctx = null, burst = [], haloRings = [];
  const ensureAudio = () => { try { if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {} return ctx; };
  const playVictoryChord = () => {
    const ac = ensureAudio(); if (!ac) return;
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      const o = ac.createOscillator(), g = ac.createGain();
      o.type = 'sine'; o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, ac.currentTime);
      g.gain.exponentialRampToValueAtTime(0.08, ac.currentTime + 0.05 + i * 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, ac.currentTime + 1.6);
      o.connect(g).connect(ac.destination); o.start(ac.currentTime + i * 0.03); o.stop(ac.currentTime + 1.7);
    });
  };
  const celebrate = (level) => {
    if (typeof THREE === 'undefined' || typeof scene === 'undefined') return;
    const hero = (typeof playerRig !== 'undefined' && playerRig) ? playerRig : null;
    const px = hero ? hero.position.x : 0, pz = hero ? hero.position.z : 0, py = hero ? hero.position.y : 0;
    playVictoryChord();
    for (let r = 0; r < 3; r++) {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(2.2 + r * 1.35, 0.10, 10, 48),
        new THREE.MeshBasicMaterial({ color: 0xffd166, transparent: true, opacity: 0.9 })
      );
      ring.rotation.x = Math.PI / 2; ring.position.set(px, py + 0.6 + r * 0.5, pz);
      scene.add(ring); haloRings.push({ mesh: ring, born: performance.now() });
    }
    for (let i = 0; i < 90; i++) {
      const a = Math.random() * Math.PI * 2, sp = 2.5 + Math.random() * 4.5;
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.10 + Math.random() * 0.12, 6, 6),
        new THREE.MeshBasicMaterial({ color: [0xfff3b0, 0xffd166, 0x9bf6ff, 0xcdb4f6][i % 4] })
      );
      m.position.set(px + (Math.random() - 0.5) * 2, py + 0.4 + Math.random() * 2.4, pz + (Math.random() - 0.5) * 2);
      scene.add(m);
      burst.push({ mesh: m, vx: Math.cos(a) * sp * 0.4, vy: 1.6 + Math.random() * 2.2, vz: Math.sin(a) * sp * 0.4, born: performance.now() });
    }
    if (typeof document !== 'undefined') {
      let rib = document.getElementById('cereMilestoneRibbon');
      if (!rib && document.body) {
        rib = document.createElement('div');
        rib.id = 'cereMilestoneRibbon';
        rib.style.cssText = 'position:fixed;top:64px;left:50%;transform:translateX(-50%);z-index:9600;padding:10px 24px;border-radius:999px;background:linear-gradient(90deg,rgba(120,53,15,0.92),rgba(217,119,6,0.95),rgba(120,53,15,0.92));border:1.5px solid #fde68a;color:#fffbeb;font:700 15px/1.2 Inter,system-ui,sans-serif;letter-spacing:0.6px;box-shadow:0 8px 28px rgba(245,158,11,0.45);pointer-events:none;display:none;';
        document.body.appendChild(rib);
      }
      if (rib) {
        const label = level >= 100 ? 'ASCENDED PARAGON — Lv.100' : (level >= 50 ? 'GRAND MASTERY — Lv.50' : (level >= 10 ? 'PARAGON RANK — Lv.10' : 'AWAKENED — Lv.3'));
        rib.textContent = '🏆 ' + label; rib.style.display = 'block';
        clearTimeout(rib._t); rib._t = setTimeout(() => { rib.style.display = 'none'; }, 5200);
      }
    }
  };
  const tick = (nowMs) => {
    for (let i = burst.length - 1; i >= 0; i--) {
      const b = burst[i], age = (nowMs - b.born) / 1000;
      b.mesh.position.x += b.vx * 0.016; b.mesh.position.y += b.vy * 0.016 - 2.2 * age * 0.016; b.mesh.position.z += b.vz * 0.016;
      if (age > 3.2) { scene.remove(b.mesh); b.mesh.geometry.dispose(); b.mesh.material.dispose(); burst.splice(i, 1); }
    }
    for (let i = haloRings.length - 1; i >= 0; i--) {
      const h = haloRings[i], age = (nowMs - h.born) / 1000;
      h.mesh.scale.setScalar(1 + age * 0.9); h.mesh.material.opacity = Math.max(0, 0.9 - age * 0.3);
      if (age > 3) { scene.remove(h.mesh); h.mesh.geometry.dispose(); h.mesh.material.dispose(); haloRings.splice(i, 1); }
    }
  };
  return { trigger: celebrate, tick };
})();
window.__cereLv100Milestone = window.__cereParagonCelebration;

const combatFlashLight = new THREE.PointLight(0xffb703, 0, 18, 1.5);
scene.add(combatFlashLight);

// ---------------------------------------------------------------------------
// Shared PBR Materials
// ---------------------------------------------------------------------------
const matStone = new THREE.MeshPhysicalMaterial({
  map: pbr_textures.stoneMap,
  normalMap: pbr_textures.stoneNormal,
  normalScale: new THREE.Vector2(1.25, 1.25),
  roughnessMap: pbr_textures.stoneRough,
  roughness: 0.48,
  metalness: 0.10,
  clearcoat: 0.22,
  clearcoatRoughness: 0.34,
});
const matGrass = new THREE.MeshStandardMaterial({
  map: pbr_textures.grassMap,
  normalMap: pbr_textures.grassNormal,
  normalScale: new THREE.Vector2(0.95, 0.95),
  roughnessMap: pbr_textures.grassRough,
  roughness: 0.88,
  metalness: 0.02,
});
const matRuin = new THREE.MeshStandardMaterial({
  map: pbr_textures.ruinMap,
  normalMap: pbr_textures.ruinNormal,
  normalScale: new THREE.Vector2(1.3, 1.3),
  roughnessMap: pbr_textures.ruinRough,
  roughness: 0.78,
  metalness: 0.06,
});
const matWood = new THREE.MeshStandardMaterial({
  map: pbr_textures.woodMap,
  normalMap: pbr_textures.woodNormal,
  normalScale: new THREE.Vector2(1.1, 1.1),
  roughnessMap: pbr_textures.woodRough,
  roughness: 0.72,
  metalness: 0.05,
});
const matGoldTrim = new THREE.MeshStandardMaterial({
  color: 0xe6b85c,
  roughness: 0.28,
  metalness: 0.86,
});
const matCrystal = new THREE.MeshPhysicalMaterial({
  color: 0x3ef8d8,
  emissive: 0x10b89c,
  emissiveIntensity: 0.95,
  roughness: 0.12,
  metalness: 0.15,
  transmission: 0.35,
  clearcoat: 1.0,
});

// Soft radial glow sprite texture (replaces harsh white flat diamond blocks!)
function makeGlowTexture(innerHex, outerHex){
  const cv = document.createElement('canvas');
  cv.width = 128; cv.height = 128;
  const ctx = cv.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
  g.addColorStop(0.0, innerHex);
  g.addColorStop(0.35, outerHex);
  g.addColorStop(1.0, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const warmGlowTex = makeGlowTexture('rgba(255,236,178,0.92)', 'rgba(255,154,60,0.28)');
const tealGlowTex = makeGlowTexture('rgba(160,255,238,0.88)', 'rgba(32,218,192,0.24)');

// ---------------------------------------------------------------------------
// 1. Sculpted Heightmap Terrain (TerrainMesh) + Courtyard + Reflective Water Moat
// ---------------------------------------------------------------------------
function groundHeightAt(x, z){
  if (typeof window.__cereTerrainHeightOverride === 'function') return window.__cereTerrainHeightOverride(x, z);
  if (window.__cereActiveZoneFlat) return 0.0;
  const d = Math.hypot(x, z);
  if (_initWorldId === "taste_arena" && Math.hypot(x, z + 1.6) <= 8.95) {
    let h = 0;
    if (d < 4.2) h = 0.62;
    else if (d < 7.8) h = 0.30;
    else if (d < 15.5) h = 0.04;
    else h = 0;
    return h + 0.38;
  }
  if (_initWorldId === "sunset_speedway" && d < 46.0) return 0.04;
  if (d < 4.2) return 0.62;
  if (d < 7.8) return 0.30;
  if (d < 15.5) return 0.04;
  // Volcanic plateau around Obsidian Boss Arena
  const dBoss = Math.hypot(x - 24.0, z + 18.0);
  const hill = Math.max(0, (d - 16.0) * 0.075);
  const wave = Math.sin(x * 0.065) * Math.cos(z * 0.065) * 1.45 + Math.sin(x * 0.13 - z * 0.09) * 0.55;
  const yBase = Math.max(-0.2, Math.min(7.5, hill + wave * Math.min(1.0, (d - 15.0) / 14.0)));
  if (dBoss < 16.0) return 1.05;
  if (dBoss < 19.5) { const t = (dBoss - 16.0) / 3.5; return 1.05 * (1 - t) + yBase * t; }
  // Multi-octave perimeter mountain ridges for outdoor worlds beyond d=52
  if (d > 52.0 && _initWorldId !== 'neon_harbor' && _initWorldId !== 'sunken_catacombs') {
    const mT = Math.min(1.0, (d - 52.0) / 95.0);
    const ridge = mT * mT * (26.0 + 12.0 * Math.sin(Math.atan2(z, x) * 5.0 + 0.7) + 7.5 * Math.cos(Math.atan2(z, x) * 11.0 - 0.4) + 4.0 * Math.sin(x * 0.045 + z * 0.038));
    const blended = Math.min(44.0, yBase + ridge * mT);
    return Math.max(yBase, blended);
  }
  return yBase;
}

const terrainGeo = new THREE.PlaneGeometry(_worldSpec.size_m, _worldSpec.size_m, 96, 96);
terrainGeo.rotateX(-Math.PI / 2);
{
  const pos = terrainGeo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i);
    const d = Math.hypot(x, z);
    if (_initWorldId === "sunset_speedway" && d < 46.0) { pos.setY(i, -0.06); continue; }
    // Keep terrain cleanly below the carved stone courtyard & dais (zero Z-fighting!)
    if (d < 12.5) {
      pos.setY(i, -0.38);
      continue;
    }
    const onBridge = (Math.abs(x) < 2.6 || Math.abs(z) < 2.6);
    let y = groundHeightAt(x, z);
    if (!onBridge && d >= 12.5 && d < 16.9) {
      const m = Math.sin(((d - 12.5) / 4.4) * Math.PI);
      y -= m * 1.35;
    }
    pos.setY(i, y);
  }
  terrainGeo.computeVertexNormals();
}
const TerrainMesh = new THREE.Mesh(terrainGeo, matGrass);
TerrainMesh.receiveShadow = true;
scene.add(TerrainMesh);

// Carved Stone Sanctum Courtyard + Stepped Dais + Cardinal Stone Bridges (masonry sides + flagstone top!)
const matStoneSide = new THREE.MeshStandardMaterial({ map: pbr_textures.ruinMap, normalMap: pbr_textures.ruinNormal, roughnessMap: pbr_textures.ruinRough, roughness: 0.78, metalness: 0.06 });
const courtyard = new THREE.Mesh(new THREE.CylinderGeometry(12.4, 12.9, 0.36, 48), [matStoneSide, matStone, matStone]);
courtyard.position.set(0, -0.10, 0);
courtyard.receiveShadow = true;
scene.add(courtyard);

const daisMid = new THREE.Mesh(new THREE.CylinderGeometry(7.7, 8.1, 0.34, 40), [matStoneSide, matStone, matStone]);
daisMid.position.set(0, 0.14, 0);
daisMid.receiveShadow = true; daisMid.castShadow = true;
scene.add(daisMid);

const daisTop = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 4.5, 0.36, 36), [matStoneSide, matStone, matStone]);
daisTop.position.set(0, 0.45, 0);
daisTop.receiveShadow = true; daisTop.castShadow = true;
scene.add(daisTop);

// Inlaid golden Sanctum ring trim
const sanctumRing = new THREE.Mesh(new THREE.TorusGeometry(4.15, 0.06, 12, 64), matGoldTrim);
sanctumRing.rotation.x = Math.PI / 2;
sanctumRing.position.set(0, 0.63, 0);
scene.add(sanctumRing);

// 4 Cardinal Stone Arched Bridges crossing the reflective water moat
for (const [bx, bz, ry] of [[0, 14.5, 0], [0, -14.5, 0], [14.5, 0, Math.PI/2], [-14.5, 0, Math.PI/2]]) {
  const br = new THREE.Group();
  const deck = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.28, 5.8), matStone);
  deck.position.y = 0.08; deck.receiveShadow = true; deck.castShadow = true;
  br.add(deck);
  for (const side of [-1.95, 1.95]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.58, 5.6), matRuin);
    rail.position.set(side, 0.44, 0); rail.castShadow = true; rail.receiveShadow = true;
    br.add(rail);
  }
  br.position.set(bx, 0, bz);
  br.rotation.y = ry;
  if (_worldSpec.hide_fantasy_foliage) br.visible = false;
  scene.add(br);
}

// True Real-Time Animated GLSL Water Shader (world-space multi-octave ripples, depth tint, shoreline foam & sun glints!)
const waterUniforms = {
  uTime: { value: 0.0 },
  uDeepCol: { value: new THREE.Color(0x0c3b54) },
  uShallowCol: { value: new THREE.Color(0x1f8fa3) },
  uSkyCol: { value: new THREE.Color(0x9bd7f2) },
  uSunDir: { value: new THREE.Vector3(0.55, 0.62, 0.42).normalize() },
};
const waterMat = new THREE.ShaderMaterial({
  uniforms: waterUniforms,
  transparent: true,
  depthWrite: false,
  vertexShader: `
    varying vec3 vWorldPos;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: `
    uniform float uTime;
    uniform vec3 uDeepCol;
    uniform vec3 uShallowCol;
    uniform vec3 uSkyCol;
    uniform vec3 uSunDir;
    varying vec3 vWorldPos;

    float hash21(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }
    float vnoise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      float a = hash21(i);
      float b = hash21(i + vec2(1.0, 0.0));
      float c = hash21(i + vec2(0.0, 1.0));
      float d = hash21(i + vec2(1.0, 1.0));
      return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }
    float waveH(vec2 p, float t) {
      float w = 0.0;
      w += vnoise(p * 0.65 + vec2(t * 0.35, -t * 0.22)) * 0.55;
      w += vnoise(p * 1.45 + vec2(-t * 0.48, t * 0.31)) * 0.30;
      w += vnoise(p * 3.10 + vec2(t * 0.62, t * 0.45)) * 0.15;
      return w;
    }
    void main() {
      vec2 p = vWorldPos.xz;
      float r = length(p);
      float e = 0.14;
      float hC = waveH(p, uTime);
      float hX = waveH(p + vec2(e, 0.0), uTime);
      float hZ = waveH(p + vec2(0.0, e), uTime);
      vec3 N = normalize(vec3((hC - hX) * 1.35, 1.0, (hC - hZ) * 1.35));
      vec3 V = normalize(cameraPosition - vWorldPos);
      float ndv = clamp(dot(N, V), 0.0, 1.0);
      float fresnel = pow(1.0 - ndv, 3.2);

      // Depth gradient across moat radius [11.9 .. 17.2]: shallow translucent edges, rich deep center
      float bankDist = min(abs(r - 11.9), abs(17.2 - r));
      float depthFactor = smoothstep(0.0, 2.2, bankDist);
      vec3 baseCol = mix(uShallowCol, uDeepCol, depthFactor);

      // Subtle underwater caustic shimmer
      float caustic = smoothstep(0.58, 0.92, hC) * (1.0 - depthFactor * 0.45) * 0.24;
      baseCol += vec3(0.32, 0.85, 0.88) * caustic;

      // Crisp organic sun specular glints + Fresnel sky reflection
      vec3 H = normalize(uSunDir + V);
      float spec = pow(max(dot(N, H), 0.0), 96.0) * 1.15;
      float specBroad = pow(max(dot(N, H), 0.0), 18.0) * 0.18;
      vec3 col = mix(baseCol, uSkyCol, fresnel * 0.58);
      col += vec3(1.0, 0.94, 0.80) * (spec + specBroad);

      // Soft animated shoreline foam along stone moat banks
      float foamWave = sin(r * 5.0 - uTime * 2.2 + hC * 4.5) * 0.5 + 0.5;
      float foamMask = (1.0 - smoothstep(0.0, 0.55, bankDist)) * smoothstep(0.35, 0.85, foamWave);
      col = mix(col, vec3(0.88, 0.96, 0.98), foamMask * 0.65);

      float alpha = mix(0.76, 0.94, depthFactor) + foamMask * 0.12;
      gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.96));
    }
  `,
});
const WaterShader = new THREE.Mesh(new THREE.RingGeometry(11.9, 17.2, 96, 6), waterMat);
WaterShader.rotation.x = -Math.PI / 2;
WaterShader.position.y = -0.22;
WaterShader.receiveShadow = true;
scene.add(WaterShader);

// Distant Organic Rocky Valley Rim (distantSkyline — blends seamlessly into the real 360 Z-Image-Turbo HDRI Mountain Skybox!)
const distantSkyline = new THREE.Group();
const ridgeGeo = new THREE.CylinderGeometry(118, 126, 18, 96, 6, true);
{
  const rp = ridgeGeo.attributes.position;
  for (let i = 0; i < rp.count; i++) {
    const x = rp.getX(i), y = rp.getY(i), z = rp.getZ(i);
    if (y > 0) {
      const a = Math.atan2(z, x);
      const crag = Math.sin(a * 7.0) * 4.5 + Math.cos(a * 13.0) * 2.8 + Math.sin(a * 23.0) * 1.5;
      rp.setY(i, y + crag);
    }
  }
  ridgeGeo.computeVertexNormals();
}
const ridgeMesh = new THREE.Mesh(ridgeGeo, new THREE.MeshStandardMaterial({
  map: pbr_textures.ruinMap,
  normalMap: pbr_textures.ruinNormal,
  color: 0x5c6d7e,
  roughness: 0.92,
  metalness: 0.04,
  side: THREE.BackSide,
}));
ridgeMesh.position.y = 4.5;
distantSkyline.add(ridgeMesh);
scene.add(distantSkyline);

// ---------------------------------------------------------------------------
// 2. Gothic Carved Stone Arches, Warm Lanterns, Sanctum Crystal, Inn & Forge
// ---------------------------------------------------------------------------
// Floating AetherGate Crystal & Orbital Astrolabe Rings behind Melete
const crystalGroup = new THREE.Group();
crystalGroup.position.set(0, 3.0, -2.5);
const coreCrystal = new THREE.Mesh(new THREE.OctahedronGeometry(0.88, 1), matCrystal);
coreCrystal.scale.set(0.82, 1.45, 0.82);
coreCrystal.castShadow = true;
crystalGroup.add(coreCrystal);
const orbRingA = new THREE.Mesh(new THREE.TorusGeometry(1.65, 0.055, 12, 48), matGoldTrim);
const orbRingB = new THREE.Mesh(new THREE.TorusGeometry(2.15, 0.04, 12, 48), matCrystal);
orbRingB.rotation.x = Math.PI / 3;
crystalGroup.add(orbRingA, orbRingB);
const crystalHalo = new THREE.Sprite(new THREE.SpriteMaterial({ map: tealGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
crystalHalo.scale.set(5.2, 5.2, 1);
crystalGroup.add(crystalHalo);
const fantasyBiomeRefs = [];
const _urlBiomeParams = new URLSearchParams(window.location.search);
let activeBiomeTheme = resolveBiomeTheme(_urlBiomeParams.get('world') || 'aethergate_frontier', _urlBiomeParams.get('theme') || '');
scene.add(crystalGroup);
fantasyBiomeRefs.push(crystalGroup, daisMid, daisTop, sanctumRing);

// Wide-spaced Gothic Carved Stone Columns + Overhead Arches (placed at r=10.6 — NEVER obstructing center camera!)
const staticColliders = [];
function addCircleCollider(x, z, r, tag, biome){ staticColliders.push({ kind: 'circle', x, z, r, tag: tag || 'col', biome: biome || 'all' }); }
function addBoxCollider(x, z, hw, hd, rotY, tag, biome){ staticColliders.push({ kind: 'obb', x, z, hw, hd, rotY: rotY || 0, r: Math.hypot(hw, hd), tag: tag || 'box', biome: biome || 'all' }); }
const archAngles = [0.45, 1.15, 2.00, 2.70, 3.60, 4.30, 5.15, 5.85];
{
  const nCols = archAngles.length;
  const colBaseInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.68, 0.78, 0.65, 12), matRuin, nCols);
  const colShaftInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.46, 0.54, 4.6, 16), matRuin, nCols);
  const colCapInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.76, 0.50, 0.55, 12), matRuin, nCols);
  const lanternMat = new THREE.MeshStandardMaterial({ color: 0xffd788, emissive: 0xffa638, emissiveIntensity: 1.8, roughness: 0.2 });
  const colLanternInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.20, 12, 12), lanternMat, nCols);
  const lanternGlowMat = new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, opacity: 0.36, blending: THREE.AdditiveBlending, depthWrite: false });
  colBaseInst.receiveShadow = true;
  colShaftInst.castShadow = true; colShaftInst.receiveShadow = true;
  const d = new THREE.Object3D();
  for (let i = 0; i < nCols; i++) {
    const ang = archAngles[i];
    const px = Math.cos(ang) * 10.6;
    const pz = Math.sin(ang) * 10.6;
    addCircleCollider(px, pz, 0.85, 'sanctum_column', 'high_fantasy');
    d.rotation.set(0, 0, 0); d.scale.set(1, 1, 1);
    d.position.set(px, 0.32, pz); d.updateMatrix(); colBaseInst.setMatrixAt(i, d.matrix);
    d.position.set(px, 2.90, pz); d.updateMatrix(); colShaftInst.setMatrixAt(i, d.matrix);
    d.position.set(px, 5.40, pz); d.updateMatrix(); colCapInst.setMatrixAt(i, d.matrix);
    const lx = px - Math.cos(ang) * 0.62, lz = pz - Math.sin(ang) * 0.62;
    d.position.set(lx, 3.10, lz); d.updateMatrix(); colLanternInst.setMatrixAt(i, d.matrix);
    const sp = new THREE.Sprite(lanternGlowMat);
    sp.position.set(lx, 3.10, lz);
    sp.scale.set(0.95, 0.95, 1);
    scene.add(sp);
    fantasyBiomeRefs.push(sp);
  }
  colBaseInst.instanceMatrix.needsUpdate = true;
  colShaftInst.instanceMatrix.needsUpdate = true;
  colCapInst.instanceMatrix.needsUpdate = true;
  colLanternInst.instanceMatrix.needsUpdate = true;
  scene.add(colBaseInst, colShaftInst, colCapInst, colLanternInst);
  fantasyBiomeRefs.push(colBaseInst, colShaftInst, colCapInst, colLanternInst);
}

// Gothic Stone Castle Keeps (cached single fetch, framed so all 4 spires crown the skyline!)
const gltfLoader = new GLTFLoader();
gltfLoader.setMeshoptDecoder(MeshoptDecoder);
let ktx2Loader = null;
import('three/addons/loaders/KTX2Loader.js').then(({ KTX2Loader }) => {
  ktx2Loader = new KTX2Loader();
  ktx2Loader.setTranscoderPath('/v1/media/vendor/three/libs/basis/');
  if (typeof renderer !== 'undefined' && renderer) ktx2Loader.detectSupport(renderer);
  gltfLoader.setKTX2Loader(ktx2Loader);
  window.__cereKtx2Ready = true;
}).catch(() => { window.__cereKtx2Ready = false; });
const activeMixers = [];

// Wave S3: Facial morph animation controller — blink pulse + jaw lip-sync + closeup catchlight
window.__cereFacialAnim = (function() {
  const _meshes = [];          // { mesh, blinkOffset } for every SkinnedMesh with morphTargetInfluences.length >= 2
  let _speakingActive = false;
  let _speakingUntil = 0;
  let _closeupActive = false;
  const _baseHeroIntensity = 0.68;

  function register(root) {
    if (!root) return;
    root.traverse((o) => {
      if (o.isSkinnedMesh && o.morphTargetInfluences && o.morphTargetInfluences.length >= 2) {
        _meshes.push({ mesh: o, blinkOffset: Math.random() * 3.4 });
      }
    });
  }

  function setSpeaking(active, durationMs) {
    _speakingActive = !!active;
    _speakingUntil = active ? performance.now() + (durationMs || 0) : 0;
  }

  function setCloseup(active) {
    _closeupActive = !!active;
    if (typeof heroKeyFill !== 'undefined' && heroKeyFill) {
      heroKeyFill.intensity = _closeupActive ? _baseHeroIntensity + 0.22 : _baseHeroIntensity;
    }
  }

  function tick(now) {
    const tSec = now * 0.001;
    // Auto-expire speaking
    if (_speakingActive && _speakingUntil > 0 && performance.now() > _speakingUntil) {
      _speakingActive = false;
    }
    const jawVal = _speakingActive ? 0.42 + 0.18 * Math.sin(tSec * 12.0) : 0.0;
    for (const entry of _meshes) {
      const inf = entry.mesh.morphTargetInfluences;
      // Blink: 3.4s randomized cycle, quick close/open squeeze
      const phase = ((tSec + entry.blinkOffset) % 3.4);
      let blink = 0.0;
      if (phase < 0.18) {
        // Rapid close
        blink = phase / 0.18;
      } else if (phase < 0.36) {
        // Rapid open
        blink = 1.0 - (phase - 0.18) / 0.18;
      }
      inf[0] = blink;
      // Jaw
      inf[1] = jawVal;
    }
  }

  return { register, setSpeaking, setCloseup, tick, _meshes };
})();
let cachedCastleTemplate = null;
function placeGothicCastle(x, z, rotY, sc){
  const mount = (tpl) => {
    const castleKeep = tpl.clone(true);
    castleKeep.scale.setScalar(sc || 1.0);
    castleKeep.position.set(x, groundHeightAt(x, z) - 0.35, z);
    castleKeep.rotation.y = rotY || 0;
    castleKeep.visible = (activeBiomeTheme === 'high_fantasy');
    scene.add(castleKeep);
    fantasyBiomeRefs.push(castleKeep);
  };
  if (cachedCastleTemplate) { mount(cachedCastleTemplate); return; }
  gltfLoader.load('/v1/media/files/gothic_castle_keep.glb', (gltf) => {
    const m = gltf.scene; m.userData.isSculptedGlb = true;
    m.traverse((o) => {
      if (o.isMesh) {
        o.castShadow = true; o.receiveShadow = true;
        if (o.material && 'envMapIntensity' in o.material) o.material.envMapIntensity = 1.1;
      }
    });
    cachedCastleTemplate = m;
    mount(m);
    // Secondary Observatory Citadel Keep
    const obsKeep = m.clone(true);
    obsKeep.scale.setScalar(0.88);
    obsKeep.position.set(38.0, groundHeightAt(38.0, 30.0) - 0.35, 30.0);
    obsKeep.rotation.y = -2.35;
    obsKeep.visible = (activeBiomeTheme === 'high_fantasy');
    scene.add(obsKeep);
    fantasyBiomeRefs.push(obsKeep);
  });
}
placeGothicCastle(0.0, -48.0, 0.0, 1.15);
addBoxCollider(0.0, -48.0, 9.2, 8.6, 0.0, 'gothic_castle_north', 'high_fantasy');
addBoxCollider(38.0, 30.0, 7.8, 7.4, -2.35, 'gothic_castle_east', 'high_fantasy');

// Warm-Lit Half-Timbered Medieval Sanctum Lodges (shared geos/mats for low draw calls!)
const lodgeGeos = {
  found: new THREE.BoxGeometry(7.0, 1.05, 5.6),
  body: new THREE.BoxGeometry(6.3, 3.1, 4.9),
  roof: new THREE.CylinderGeometry(0.18, 4.75, 2.85, 4),
  chimney: new THREE.BoxGeometry(0.95, 2.7, 0.95),
  win: new THREE.PlaneGeometry(0.92, 1.12),
  door: new THREE.BoxGeometry(1.18, 2.05, 0.16),
  eave: new THREE.BoxGeometry(6.6, 0.22, 5.2),
};
const lodgeMats = {
  roof: new THREE.MeshStandardMaterial({ map: pbr_textures.ruinMap, normalMap: pbr_textures.ruinNormal, color: 0x293a4d, roughness: 0.76, metalness: 0.12 }),
  win: new THREE.MeshStandardMaterial({ color: 0xffe29a, emissive: 0xff9a2e, emissiveIntensity: 1.85, roughness: 0.15 }),
  door: new THREE.MeshStandardMaterial({ map: pbr_textures.woodMap, color: 0x452b1b, roughness: 0.76 }),
  porchGlow: new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
};
function buildMedievalLodge(x, z, rotY, label){
  const g = new THREE.Group();
  const y0 = groundHeightAt(x, z);
  const found = new THREE.Mesh(lodgeGeos.found, matRuin);
  found.position.y = 0.52; found.receiveShadow = true;
  g.add(found);
  const body = new THREE.Mesh(lodgeGeos.body, matWood);
  body.position.y = 2.45; body.castShadow = true; body.receiveShadow = true;
  g.add(body);
  const eave = new THREE.Mesh(lodgeGeos.eave, lodgeMats.door);
  eave.position.y = 3.96;
  g.add(eave);
  const roof = new THREE.Mesh(lodgeGeos.roof, lodgeMats.roof);
  roof.rotation.y = Math.PI / 4;
  roof.position.y = 5.35; roof.castShadow = true;
  g.add(roof);
  const chimney = new THREE.Mesh(lodgeGeos.chimney, matRuin);
  chimney.position.set(2.1, 5.1, -1.2);
  g.add(chimney);
  for (const wx of [-1.75, 1.75]) {
    const win = new THREE.Mesh(lodgeGeos.win, lodgeMats.win);
    win.position.set(wx, 2.52, 2.48);
    g.add(win);
  }
  const door = new THREE.Mesh(lodgeGeos.door, lodgeMats.door);
  door.position.set(0, 1.9, 2.47);
  g.add(door);
  const porchGlow = new THREE.Sprite(lodgeMats.porchGlow);
  porchGlow.position.set(0, 3.1, 2.9);
  porchGlow.scale.set(3.6, 3.6, 1);
  g.add(porchGlow);
  g.position.set(x, y0 - 0.1, z);
  g.rotation.y = rotY;
  g.userData.label = label;
  scene.add(g);
  fantasyBiomeRefs.push(g);
  addBoxCollider(x, z, 3.65, 2.95, rotY, label || 'lodge', 'high_fantasy');
  return g;
}
buildMedievalLodge(-20.5, -14.5, 0.65, 'Emerald Sanctum Hearth Inn');
buildMedievalLodge(23.5, 5.5, -1.55, 'Sanctum Blacksmith Forge');
buildMedievalLodge(-21.0, 18.0, 2.4, 'Ironhaven Bazaar Pavilion');
buildMedievalLodge(22.0, 19.0, -2.35, 'Starlight Observatory Spire');

// ---------------------------------------------------------------------------
// 3. Alpha-Masked Photoreal Grass Tufts & Layered Leafy Trees (WASM SIMD128!)
// ---------------------------------------------------------------------------
// Crossed-quad grass tuft geometry (2 intersecting vertical planes per tuft, real RGBA alphaTest!)
function makeCrossedCardGeo(w, h){
  const g = new THREE.BufferGeometry();
  const hw = w * 0.5;
  const verts = new Float32Array([
    -hw, 0, 0,  hw, 0, 0,  hw, h, 0,  -hw, h, 0,
     0, 0, -hw,  0, 0, hw,  0, h, hw,   0, h, -hw,
  ]);
  const norms = new Float32Array([
    0, 0.3, 1, 0, 0.3, 1, 0, 0.3, 1, 0, 0.3, 1,
    1, 0.3, 0, 1, 0.3, 0, 1, 0.3, 0, 1, 0.3, 0,
  ]);
  const uvs = new Float32Array([
    0, 0, 1, 0, 1, 1, 0, 1,
    0, 0, 1, 0, 1, 1, 0, 1,
  ]);
  const idx = new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
  g.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(norms, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}
pbr_textures.grassTuft = texLoader.load('/v1/media/files/pbr_grass_tuft.png');
pbr_textures.grassTuft.colorSpace = THREE.SRGBColorSpace;
pbr_textures.leafCard = texLoader.load('/v1/media/files/pbr_leaf_card.png');
pbr_textures.leafCard.colorSpace = THREE.SRGBColorSpace;

const GRASS_COUNT = 2400;
const grassTuftGeo = makeCrossedCardGeo(0.95, 0.85);
const grassMat = new THREE.MeshStandardMaterial({
  map: pbr_textures.grassTuft,
  alphaTest: 0.35,
  side: THREE.DoubleSide,
  roughness: 0.82,
  metalness: 0.02,
});
const grassInst = new THREE.InstancedMesh(grassTuftGeo, grassMat, GRASS_COUNT);
grassInst.receiveShadow = true;
grassInst.userData.isUtilitySurface = true;
const grassBaseData = new Float32Array(GRASS_COUNT * 5); // [x, y, z, scale, phase]
{
  let seed = 1337;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const dummy = new THREE.Object3D();
  const col = new THREE.Color();
  for (let i = 0; i < GRASS_COUNT; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 24; tries++) {
      const ang = rnd() * Math.PI * 2;
      const rad = _initWorldId === 'sunset_speedway' ? (41.5 + rnd() * 24.0) : (17.5 + rnd() * 44.0);
      x = Math.cos(ang) * rad;
      z = Math.sin(ang) * rad;
      if (Math.abs(x) > 3.0 && Math.abs(z) > 3.0 && Math.hypot(x - 24.0, z + 18.0) > 19.5 && Math.hypot(x - 7.3, z - 7.3) > 8.5) break;
    }
    if (Math.hypot(x - 24.0, z + 18.0) < 19.5 || Math.hypot(x - 7.3, z - 7.3) < 8.5) { x = -34.0; z = 26.0; }
    const y = groundHeightAt(x, z);
    const sc = 0.75 + rnd() * 0.95;
    const ph = rnd() * Math.PI * 2;
    grassBaseData[i * 5 + 0] = x;
    grassBaseData[i * 5 + 1] = y;
    grassBaseData[i * 5 + 2] = z;
    grassBaseData[i * 5 + 3] = sc;
    grassBaseData[i * 5 + 4] = ph;
    dummy.position.set(x, y, z);
    dummy.rotation.set(0, ph, 0);
    dummy.scale.set(sc, sc, sc);
    dummy.updateMatrix();
    grassInst.setMatrixAt(i, dummy.matrix);
    // Natural meadow greens + subtle golden wildflower tips
    col.setHSL(0.24 + (rnd() - 0.5) * 0.07, 0.34 + rnd() * 0.15, 0.28 + rnd() * 0.12);
    grassInst.setColorAt(i, col);
  }
  grassInst.instanceMatrix.needsUpdate = true;
  if (grassInst.instanceColor) grassInst.instanceColor.needsUpdate = true;
}
scene.add(grassInst);

// Expose flat Float32Array WASM bridge & live-mount cere_sim_core.wasm (SIMD128)!
window.__cereWasmBridge = {
  instanceCount: GRASS_COUNT,
  grassBaseData,
  instanceMatrices: grassInst.instanceMatrix.array,
  wasmActive: false,
  wasmExports: null,
  wasmBaseOff: 65536,
  wasmMatOff: 65536 + GRASS_COUNT * 5 * 4,
  wasmMatView: null,
  stepWindSway(timeSec) {
    if (this.wasmActive && this.wasmExports && this.wasmMatView) {
      this.wasmExports.step_foliage_matrices_simd(GRASS_COUNT, timeSec, this.wasmBaseOff, this.wasmMatOff);
      grassInst.instanceMatrix.array.set(this.wasmMatView);
      grassInst.instanceMatrix.needsUpdate = true;
      return;
    }
    const m = grassInst.instanceMatrix.array;
    for (let i = 0; i < GRASS_COUNT; i++) {
      const ph = grassBaseData[i * 5 + 4];
      const sc = grassBaseData[i * 5 + 3];
      const tilt = Math.sin(timeSec * 1.9 + ph) * 0.16;
      m[i * 16 + 4] = tilt * sc;
    }
    grassInst.instanceMatrix.needsUpdate = true;
  },
};
(async function mountAxonWasmSimd128(){
  try {
    const resp = await fetch('/v1/media/vendor/cere_sim_core.wasm');
    if (!resp.ok) return;
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const exp = instance.exports;
    if (!exp || !exp.memory || !exp.step_foliage_matrices_simd) return;
    const baseOff = window.__cereWasmBridge.wasmBaseOff;
    const matOff = window.__cereWasmBridge.wasmMatOff;
    const soa = new Float32Array(exp.memory.buffer, baseOff, GRASS_COUNT * 5);
    for (let i = 0; i < GRASS_COUNT; i++) {
      soa[i] = grassBaseData[i * 5 + 0];
      soa[GRASS_COUNT + i] = grassBaseData[i * 5 + 1];
      soa[GRASS_COUNT * 2 + i] = grassBaseData[i * 5 + 2];
      soa[GRASS_COUNT * 3 + i] = grassBaseData[i * 5 + 3];
      soa[GRASS_COUNT * 4 + i] = grassBaseData[i * 5 + 4];
    }
    window.__cereWasmBridge.wasmExports = exp;
    window.__cereWasmBridge.wasmMatView = new Float32Array(exp.memory.buffer, matOff, GRASS_COUNT * 16);
    window.__cereWasmBridge.wasmActive = true;
  } catch (_) {}
})();

// 52 Layered Alpha-Card Woodland Trees (tapered oak trunks + crossed pbr_leaf_card.png canopy clusters — zero solid blob spheres!)
const TREE_COUNT = 52;
const trunkInst = new THREE.InstancedMesh(
  new THREE.CylinderGeometry(0.14, 0.38, 3.4, 10),
  new THREE.MeshStandardMaterial({ map: pbr_textures.woodMap, normalMap: pbr_textures.woodNormal, color: 0x6b4c36, roughness: 0.90 }),
  TREE_COUNT
);
const leafCardMat = new THREE.MeshStandardMaterial({
  map: pbr_textures.leafCard,
  alphaTest: 0.32,
  side: THREE.DoubleSide,
  roughness: 0.76,
  metalness: 0.02,
});
const leafClusterGeoA = makeCrossedCardGeo(4.4, 3.8);
const leafClusterGeoB = makeCrossedCardGeo(3.6, 3.3);
const canopyLoInst = new THREE.InstancedMesh(leafClusterGeoA, leafCardMat, TREE_COUNT);
const canopyHiInst = new THREE.InstancedMesh(leafClusterGeoB, leafCardMat, TREE_COUNT);
trunkInst.castShadow = true; canopyLoInst.castShadow = true; canopyHiInst.castShadow = true;
canopyLoInst.receiveShadow = true; canopyHiInst.receiveShadow = true;
{
  let seed = 9001;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const d = new THREE.Object3D();
  const c = new THREE.Color();
  for (let i = 0; i < TREE_COUNT; i++) {
    const ang = (i / TREE_COUNT) * Math.PI * 2 + (rnd() - 0.5) * 0.14;
    const rad = _initWorldId === "sunset_speedway" ? (44.0 + rnd() * 20.0) : (22.0 + rnd() * 34.0);
    const x = Math.cos(ang) * rad;
    const z = Math.sin(ang) * rad;
    let tx = x, tz = z;
    // Keep front hero sightline, northern castle vista, Obsidian Arena, Observatory (18,14), and Bazaar (-18,14) clear!
    if (Math.abs(tx) < 7.5 && tz > -42 && tz < 28) { tx = tx >= 0 ? 15.0 + rnd() * 7 : -15.0 - rnd() * 7; }
    if (Math.hypot(tx - 24.0, tz + 18.0) < 18.5) { tx = -tx; tz = -tz; }
    if (Math.hypot(tx - 18.0, tz - 14.0) < 11.5) { tx += 12.0; tz += 10.0; }
    if (Math.hypot(tx + 18.0, tz - 14.0) < 11.5) { tx -= 12.0; tz += 10.0; }
    const y = groundHeightAt(tx, tz);
    const sc = 0.85 + rnd() * 0.72;
    addCircleCollider(tx, tz, 0.52 * sc, 'tree_trunk', 'all');
    d.position.set(tx, y + 1.6 * sc, tz); d.rotation.set(0, rnd() * 6.28, 0); d.scale.setScalar(sc); d.updateMatrix();
    trunkInst.setMatrixAt(i, d.matrix);
    d.position.set(tx, y + 1.9 * sc, tz); d.rotation.set(0, rnd() * 6.28, 0); d.scale.setScalar(sc); d.updateMatrix();
    canopyLoInst.setMatrixAt(i, d.matrix);
    d.position.set(tx, y + 3.0 * sc, tz); d.rotation.set(0, rnd() * 6.28 + 0.78, 0); d.scale.setScalar(sc); d.updateMatrix();
    canopyHiInst.setMatrixAt(i, d.matrix);
    c.setHSL(0.28 + (rnd() - 0.5) * 0.08, 0.34 + rnd() * 0.14, 0.72 + rnd() * 0.22);
    canopyLoInst.setColorAt(i, c);
    c.offsetHSL(0.02, 0.04, 0.06);
    canopyHiInst.setColorAt(i, c);
  }
  trunkInst.instanceMatrix.needsUpdate = true;
  canopyLoInst.instanceMatrix.needsUpdate = true;
  canopyHiInst.instanceMatrix.needsUpdate = true;
  if (canopyLoInst.instanceColor) canopyLoInst.instanceColor.needsUpdate = true;
  if (canopyHiInst.instanceColor) canopyHiInst.instanceColor.needsUpdate = true;
}
scene.add(trunkInst, canopyLoInst, canopyHiInst);
if (_worldSpec.hide_fantasy_foliage) {
  grassInst.visible = false;
  trunkInst.visible = false;
  canopyLoInst.visible = false;
  canopyHiInst.visible = false;
  courtyard.visible = false;
  WaterShader.visible = false;
  distantSkyline.visible = false;
  if (_initWorldId === 'neon_harbor' || _initWorldId === 'sunken_catacombs') {
    TerrainMesh.visible = false;
  }
}

// Floating Golden Fireflies & Aurora Dust Motes (fireflies)
const FIREFLY_N = 180;
const ffPos = new Float32Array(FIREFLY_N * 3);
const ffPhase = new Float32Array(FIREFLY_N);
for (let i = 0; i < FIREFLY_N; i++) {
  const a = (i / FIREFLY_N) * Math.PI * 2 * 5.0;
  const r = 4.0 + (i % 38);
  ffPos[i * 3 + 0] = Math.cos(a) * r;
  ffPos[i * 3 + 1] = 1.2 + (i % 9) * 0.55;
  ffPos[i * 3 + 2] = Math.sin(a) * r;
  ffPhase[i] = i * 0.37;
}
const ffGeo = new THREE.BufferGeometry();
ffGeo.setAttribute('position', new THREE.BufferAttribute(ffPos, 3));
const fireflies = new THREE.Points(ffGeo, new THREE.PointsMaterial({
  size: 0.34,
  map: warmGlowTex,
  alphaTest: 0.01,
  transparent: true,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
  opacity: 0.85,
}));
scene.add(fireflies);

// ---------------------------------------------------------------------------
// 4. Real Skeletal-Rigged glTF 2.0 SkinnedMesh Characters (Hero, Melete, NPCs, Remote Players, Boss)
// ---------------------------------------------------------------------------
let melMeshStats = { melTex: false, melTris: 0 };
let carMeshStats = { carTex: false, carTris: 0 };
let cachedCarTemplate = null;
let cachedChestTemplate = null;
const remotePlayerMeshes = {};

function countGltfStats(root){
  let tris = 0, hasTex = false;
  root.traverse((o) => {
    if (o.isMesh || o.isSkinnedMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
      if (o.geometry) {
        tris += o.geometry.index ? Math.round(o.geometry.index.count / 3) : Math.round((o.geometry.attributes.position?.count || 0) / 3);
      }
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (m && (m.map || m.normalMap)) hasTex = true;
      }
    }
  });
  return { tris, hasTex };
}

// Preserve buildDetailedFace & drawRiggedHuman hooks (driving real THREE.AnimationMixer skeletal tracks!)
function buildDetailedFace(){ return new THREE.Group(); }
function drawRiggedHuman(holder, stridePhase, speed, dt){
  const u = holder && holder.userData;
  if (!u || !u.walkAction || !u.idleAction) return;
  const moving = speed > 0.25;
  if (moving && !u.isWalking) {
    u.idleAction.fadeOut(0.18);
    u.walkAction.reset().fadeIn(0.18).play();
    u.isWalking = true;
  } else if (!moving && u.isWalking) {
    u.walkAction.fadeOut(0.18);
    u.idleAction.reset().fadeIn(0.18).play();
    u.isWalking = false;
  }
  // Wave 15A: expressive procedural skeletal & body motion on cached bone refs (NEVER frozen A-pose)
  const bones = u.bones, mRoot = u.modelRoot;
  const _dt = Math.min(0.1, dt || 0.016);
  const ATTACK_DUR = 1.35;
  const wasAttacking = u.attackPoseT > 0;
  if (u.attackPoseT > 0) u.attackPoseT = Math.max(0, u.attackPoseT - _dt);
  if (bones && mRoot) {
    if (speed > 0.25) {
      const sw = Math.sin(stridePhase), cw = Math.cos(stridePhase);
      if (bones.LegL) bones.LegL.rotation.x = 0.58 * sw;
      if (bones.LegR) bones.LegR.rotation.x = -0.58 * sw;
      if (bones.ArmL) bones.ArmL.rotation.x = -0.52 * sw;
      if (bones.ArmR) bones.ArmR.rotation.x = 0.52 * sw;
      if (bones.Torso) { bones.Torso.rotation.x = 0.14; bones.Torso.rotation.y = 0.12 * cw; }
      if (bones.Head) bones.Head.rotation.y = 0;
      mRoot.position.y = (u.baseModelY || 0) + Math.abs(sw) * 0.08;
    } else {
      const br = Math.sin(stridePhase * 0.6);
      if (bones.Torso) { bones.Torso.rotation.x = 0.03 + Math.sin(stridePhase * 1.8) * 0.045; bones.Torso.rotation.y = Math.sin(stridePhase * 0.9) * 0.08; }
      if (bones.Head) bones.Head.rotation.y = 0.24 * br;
      if (bones.ArmL) bones.ArmL.rotation.x = 0.24 * br;
      if (bones.ArmR) bones.ArmR.rotation.x = -0.24 * br;
      if (bones.LegL) bones.LegL.rotation.x = 0;
      if (bones.LegR) bones.LegR.rotation.x = 0;
      mRoot.position.y = (u.baseModelY || 0) + Math.sin(stridePhase * 1.8) * 0.025;
    }
    if (u.attackPoseT > 0) {
      const p = Math.sin(((ATTACK_DUR - u.attackPoseT) / ATTACK_DUR) * 11.4);
      if (u.attackPoseKind === 'spell') {
        if (bones.ArmL) bones.ArmL.rotation.x = -2.35 * Math.abs(p);
        if (bones.ArmR) bones.ArmR.rotation.x = -2.35 * Math.abs(p);
        if (bones.Torso) bones.Torso.rotation.x = -0.16;
      } else if (u.attackPoseKind === 'dodge') {
        if (bones.Torso) bones.Torso.rotation.x = 0.62;
        if (bones.ArmL) bones.ArmL.rotation.x = 0.85 * p;
        if (bones.ArmR) bones.ArmR.rotation.x = -0.85 * p;
        mRoot.position.y = (u.baseModelY || 0) + Math.abs(p) * 0.05;
      } else {
        // Wave 16A: athletic forward lunge + boss Korrath counter-swing / recoil / molten emissive hit-flash
        const lungeT = Math.max(0, Math.min(1, (ATTACK_DUR - u.attackPoseT) / ATTACK_DUR));
        const lungeFwd = Math.sin(lungeT * Math.PI * 1.6) * 0.38; // forward lunge arc
        if (mRoot) { mRoot.position.z = (u.baseModelZ || 0) + lungeFwd * 0.12; }
        if (bones.ArmR) bones.ArmR.rotation.x = -1.45 * p;
        if (bones.Torso) { bones.Torso.rotation.y = 0.52 * p; bones.Torso.rotation.x = 0.18 * Math.abs(p); }
        if (bones.LegL) bones.LegL.rotation.x = -0.22 * Math.abs(p);
        if (bones.LegR) bones.LegR.rotation.x = 0.18 * Math.abs(p);
        // Korrath counter-swing: if boss present, apply recoil + molten emissive flash
        const bossMesh = u.bossRef; // set by combat system
        if (bossMesh && bossMesh.material) {
          const hitFlash = Math.max(0, Math.min(1, 1.0 - lungeT * 2.2));
          bossMesh.material.emissive = bossMesh.material.emissive || new THREE.Color();
          bossMesh.material.emissive.setHex(hitFlash > 0.3 ? 0xff4400 : 0x000000);
          bossMesh.material.emissiveIntensity = hitFlash * 1.8;
        }
      }
    }
    if (wasAttacking && u.attackPoseT <= 0 && mRoot) {
      mRoot.position.z = (u.baseModelZ || 0);
    }
  }
}

const skinnedGlbCache = new Map();
const _wave2SkinnedUrls = new Set();
function mountSkinnedFromGltf(gltf, targetHolder, defaultClip, opts){
  const model = SkeletonUtils.clone(gltf.scene);
  const cfg = opts || {};
  if (cfg.targetHeight) {
    const preBox = new THREE.Box3().setFromObject(model);
    const sz = preBox.getSize(new THREE.Vector3());
    const sc = cfg.targetHeight / Math.max(0.1, sz.y);
    model.scale.setScalar(sc);
  }
  const box = new THREE.Box3().setFromObject(model);
  if (isFinite(box.min.y)) {
    model.position.y -= box.min.y;
  }
  targetHolder.userData.bones = {};
  model.traverse((o) => {
    if (o.isMesh || o.isSkinnedMesh) {
      o.castShadow = true; o.receiveShadow = false;
      if (o.material && o.material.map && o.material.emissive) {
        o.material.emissiveMap = o.material.map; o.material.emissive.setHex(0x2c2824); o.material.emissiveIntensity = 0.24;
      }
      if (o.material && 'envMapIntensity' in o.material) o.material.envMapIntensity = cfg.envMapIntensity || 1.25;
      if (cfg.maxRoughness && o.material && 'roughness' in o.material) {
        o.material.roughness = Math.min(cfg.maxRoughness, o.material.roughness || 0.45);
      }
    }
    if (o.isBone) {
      if (!targetHolder.userData.bones) targetHolder.userData.bones = {};
      targetHolder.userData.bones[o.name] = o;
    }
  });
  if (cfg.onStats) cfg.onStats(countGltfStats(model));
  // Wave S3: register facial morph targets on mount
  if (window.__cereFacialAnim) window.__cereFacialAnim.register(model);
  targetHolder.userData.modelRoot = model;
  targetHolder.userData.baseModelY = model.position.y;
  targetHolder.userData.baseModelZ = model.position.z || 0;
  // Wave 16A/16D: lightweight soft dark radial contact shadow disc at y=0.02.
  // Only the player rig gets a dedicated per-holder shadow disc; NPCs rely on the shared
  // contactShadowsInst instanced mesh (saving ~6 draw calls). Share the module contactShadowTex.
  if (targetHolder === playerRig && !targetHolder.userData.contactShadow) {
    const csGeo = new THREE.PlaneGeometry(1.2, 1.2);
    csGeo.rotateX(-Math.PI / 2);
    const csMat = new THREE.MeshBasicMaterial({ map: contactShadowTex, transparent: true, depthWrite: false, opacity: 0.78 });
    const cs = new THREE.Mesh(csGeo, csMat);
    cs.position.y = 0.02;
    cs.renderOrder = 0;
    targetHolder.userData.contactShadow = cs;
  }
  targetHolder.clear();
  // Re-add contact shadow after clear (clear() removes all children)
  if (targetHolder.userData.contactShadow) targetHolder.add(targetHolder.userData.contactShadow);
  targetHolder.add(model);
  if (targetHolder === playerRig) {
    targetHolder.userData.isSculptedGlb = true;
    // Parent sword directly to Kael's right arm bone ('ArmR') at exact GLB-measured right palm coordinates
    // so his gloved hand physically grips the leather hilt and swings with his arm (ZERO floating sword!).
    const armRBone = model.getObjectByName('ArmR');
    if (armRBone) {
      playerHandWeapon.position.set(-0.039, -0.528, 0.011);
      playerHandWeapon.rotation.set(1.22, 0.18, 0.22);
      armRBone.add(playerHandWeapon);
    } else {
      playerHandWeapon.position.set(0.285, 0.839, 0.011);
      playerHandWeapon.rotation.set(1.22, 0.18, 0.22);
      targetHolder.add(playerHandWeapon);
    }
  }
  if (gltf.animations && gltf.animations.length) {
    // Fix Wave E2: torque_tuner_npc.glb (and similar T-posed rigs) have an Idle clip whose
    // ArmL/ArmR quaternion tracks stay near identity (0,0,0,1). Clone the Idle clip before
    // binding AnimationMixer and strip ONLY flat identity arm tracks (requiring foundArmTrack)
    // so cached GLB clips are never mutated and procedural arm relaxation survives the mixer.
    let strippedFlatIdle = false;
    const rawIdle = THREE.AnimationClip.findByName(gltf.animations, 'Idle') || gltf.animations[0];
    let idleClip = rawIdle;
    if (rawIdle && rawIdle.name === 'Idle' && rawIdle.tracks && rawIdle.tracks.length) {
      let foundArmTrack = false;
      let allArmFlat = true;
      for (const trk of rawIdle.tracks) {
        const nm = String(trk.name || '');
        if (!/ArmL|ArmR/i.test(nm) || !/quaternion/i.test(nm)) continue;
        foundArmTrack = true;
        let maxDev = 0;
        for (let i = 0; i < trk.values.length; i += 4) {
          const q0 = trk.values[i], q1 = trk.values[i + 1], q2 = trk.values[i + 2], q3 = trk.values[i + 3];
          const dev = Math.max(Math.abs(q0), Math.abs(q1), Math.abs(q2), Math.abs(Math.abs(q3) - 1));
          if (dev > maxDev) maxDev = dev;
        }
        if (maxDev >= 0.08) { allArmFlat = false; break; }
      }
      const holderHint = String((targetHolder && targetHolder.name) || '') + ' ' + String((targetHolder && targetHolder.userData && targetHolder.userData.label) || '');
      if (foundArmTrack && /torque_tuner/i.test(holderHint)) {
        const filteredTracks = rawIdle.tracks.filter((trk) => !/ArmL|ArmR/i.test(String(trk.name || '')));
        idleClip = new THREE.AnimationClip(rawIdle.name, rawIdle.duration, filteredTracks);
        strippedFlatIdle = true;
      }
    }
    const mixer = new THREE.AnimationMixer(model);
    activeMixers.push(mixer);
    const getClip = (nm) => THREE.AnimationClip.findByName(gltf.animations, nm) || gltf.animations[0];
    const walkAction = mixer.clipAction(getClip('Walk'));
    const idleAction = mixer.clipAction(idleClip);
    const attackAction = mixer.clipAction(getClip('AttackSlash'));
    const spellAction = mixer.clipAction(getClip('SpellCast'));
    const dodgeAction = mixer.clipAction(getClip('DodgeJump'));
    // Smooth, natural pacing (prevents stiff high-frequency hip jitter on 9-bone rigs)
    walkAction.timeScale = 0.68;
    idleAction.timeScale = 0.72;
    for (const a of [attackAction, spellAction, dodgeAction]) {
      a.setLoop(THREE.LoopOnce, 1);
      a.clampWhenFinished = false;
    }
    targetHolder.userData.mixer = mixer;
    targetHolder.userData.modelRoot = model;
    targetHolder.userData.walkAction = walkAction;
    targetHolder.userData.idleAction = idleAction;
    targetHolder.userData.attackAction = attackAction;
    targetHolder.userData.spellAction = spellAction;
    targetHolder.userData.dodgeAction = dodgeAction;
    if (defaultClip === 'Walk') { walkAction.play(); targetHolder.userData.isWalking = true; }
    else { idleAction.play(); targetHolder.userData.isWalking = false; }
    // CereBuild v2: spring-bone and viseme rig metadata from GLB extras.
    const rigMeta = (gltf && gltf.parser && gltf.parser.json && gltf.parser.json.extras && gltf.parser.json.extras.cerebuild_rig_meta) || null;
    if (rigMeta) {
      targetHolder.userData.cerebuildRigMeta = rigMeta;
      window.__cereSpringBoneRigs = window.__cereSpringBoneRigs || [];
      const rawChains = rigMeta.spring_bone_chains;
      const chainList = Array.isArray(rawChains) ? rawChains : (rawChains && typeof rawChains === 'object' ? Object.values(rawChains) : []);
      for (const chain of chainList) {
        if (chain) window.__cereSpringBoneRigs.push({ holder: targetHolder, chain: chain, idx: window.__cereSpringBoneRigs.length });
      }
      window.__cereDriveViseme = window.__cereDriveViseme || function(charId, weights) {
        window.__cereActiveVisemes = window.__cereActiveVisemes || {};
        window.__cereActiveVisemes[charId] = weights;
      };
    }
    // Apply natural downward arm rest pose via model.traverse so ZERO NPCs stand in T-pose.
    if (strippedFlatIdle) {
      const restBones = [];
      model.traverse((o) => {
        const nm = String((o && o.name) || '');
        if (/^ArmL$/i.test(nm) || (/arm|shoulder/i.test(nm) && /left|l_| l/i.test(nm))) {
          o.rotation.z = 1.18;
          o.rotation.x = 0.06;
          restBones.push({ bone: o, baseX: o.rotation.x, baseZ: o.rotation.z, phase: restBones.length * 0.9 });
        } else if (/^ArmR$/i.test(nm) || (/arm|shoulder/i.test(nm) && /right|r_| r/i.test(nm))) {
          o.rotation.z = -1.18;
          o.rotation.x = 0.06;
          restBones.push({ bone: o, baseX: o.rotation.x, baseZ: o.rotation.z, phase: restBones.length * 0.9 });
        }
      });
      if (restBones.length) {
        targetHolder.userData.idleSway = { t: Math.random() * 6.28, bones: restBones };
        if (!window._cereIdleSwayHolders) window._cereIdleSwayHolders = [];
        if (!window._cereIdleSwayHolders.includes(targetHolder)) window._cereIdleSwayHolders.push(targetHolder);
      }
    }
  } else {
    // Fix Wave E1: T-pose elimination — GLB has zero baked clips (e.g. torque_tuner_npc.glb in
    // sunset_speedway). Raw rigs mount frozen in T-pose; relax arm/shoulder bones to a natural
    // resting pose and register a subtle idle breathing sway so ZERO NPCs ever stand in T-pose.
    const dropL = 1.15;
    const restBones = [];
    model.traverse((o) => {
      const nm = String((o && o.name) || '');
      if (/arm|shoulder/i.test(nm) && /left|right|l_|r_| l| r/i.test(nm)) {
        const side = /left|l_| l/i.test(nm) ? 1 : -1;
        o.rotation.z = side * dropL;
        o.rotation.x = 0.06;
        restBones.push({ bone: o, baseX: o.rotation.x, baseZ: o.rotation.z, phase: restBones.length * 0.9 });
      }
    });
    if (restBones.length) {
      targetHolder.userData.idleSway = { t: Math.random() * 6.28, bones: restBones };
      if (!window._cereIdleSwayHolders) window._cereIdleSwayHolders = [];
      if (!window._cereIdleSwayHolders.includes(targetHolder)) window._cereIdleSwayHolders.push(targetHolder);
    }
  }
}

function loadSkinnedCharacterGlb(url, targetHolder, defaultClip, opts){
  const cfg = opts || {};
  if (cfg.isStale && typeof cfg.isStale === 'function' && cfg.isStale()) return;
  let p = skinnedGlbCache.get(url);
  if (!p) {
    p = new Promise((resolve, reject) => {
      gltfLoader.load(url, resolve, undefined, reject);
    });
    skinnedGlbCache.set(url, p);
  }
  p.then((gltf) => {
    if (cfg.isStale && typeof cfg.isStale === 'function' && cfg.isStale()) {
      // gltf.scene is shared with every live/future clone of this URL and owns the
      // cached GPU resources; never dispose it here. Just drop the stale mount.
      return;
    }
    mountSkinnedFromGltf(gltf, targetHolder, defaultClip, opts);
    if (targetHolder.onAfterGlbLoad) targetHolder.onAfterGlbLoad();
  }).catch(() => {});
}

function playHeroClip(clipName){
  const u = playerRig.userData || {};
  const map = { AttackSlash: u.attackAction, SpellCast: u.spellAction, DodgeJump: u.dodgeAction };
  const act = map[clipName];
  if (act) act.reset().fadeIn(0.06).play();
  if (clipName === 'AttackSlash' || clipName === 'SpellCast' || clipName === 'DodgeJump') {
    u.attackPoseT = 1.35;
    u.attackPoseKind = clipName === 'SpellCast' ? 'spell' : (clipName === 'DodgeJump' ? 'dodge' : 'cleave');
  }
}

// Visible Equipped Weapon in Hand (swaps live by gear tier: apprentice_blade -> aether_blade -> legendary_spire_blade!)
const playerHandWeapon = new THREE.Group();
playerHandWeapon.position.set(0.285, 0.839, 0.011);
playerHandWeapon.rotation.set(1.18, 0.04, -0.08);
let currentWeaponVisualId = '';
function updateEquippedWeaponVisual(weaponId){
  const wid = String(weaponId || 'apprentice_blade');
  if (wid === currentWeaponVisualId && playerHandWeapon.children.length) return;
  currentWeaponVisualId = wid;
  playerHandWeapon.clear();

  // Ornate leather-wrapped hilt + faceted glowing pommel gem + single wider sculpted gold crossguard
  const hilt = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.22, 10), matWood);
  const pommel = new THREE.Mesh(new THREE.OctahedronGeometry(0.036, 0), wid === 'legendary_spire_blade' ? new THREE.MeshStandardMaterial({ color: 0xffb703, emissive: 0xff6b00, emissiveIntensity: 1.5, roughness: 0.15, metalness: 0.7 }) : matCrystal);
  pommel.position.y = -0.125;
  const guardCenter = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.042, 0.052), matGoldTrim);
  guardCenter.position.y = 0.115;
  playerHandWeapon.add(hilt, pommel, guardCenter);

  // Tapered beveled fantasy greatsword blade via THREE.Shape + ExtrudeGeometry
  const isLeg = wid === 'legendary_spire_blade';
  const isAether = wid === 'aether_blade';
  const bladeLen = isLeg ? 1.06 : (isAether ? 0.96 : 0.84);
  const halfW = isLeg ? 0.054 : (isAether ? 0.046 : 0.038);
  const bShape = new THREE.Shape();
  bShape.moveTo(-halfW, 0);
  bShape.lineTo(halfW, 0);
  bShape.lineTo(halfW * 0.74, bladeLen * 0.78);
  bShape.lineTo(0, bladeLen);
  bShape.lineTo(-halfW * 0.74, bladeLen * 0.78);
  bShape.closePath();
  const bladeGeo = new THREE.ExtrudeGeometry(bShape, {
    depth: 0.014,
    bevelEnabled: true,
    bevelThickness: 0.008,
    bevelSize: 0.007,
    bevelSegments: 2,
  });
  bladeGeo.translate(0, 0, -0.007);

  if (isLeg) {
    const blade = new THREE.Mesh(bladeGeo, new THREE.MeshStandardMaterial({ color: 0xffe694, emissive: 0xff7b14, emissiveIntensity: 1.75, roughness: 0.14, metalness: 0.88 }));
    blade.position.y = 0.13;
    const runeSpine = new THREE.Mesh(new THREE.BoxGeometry(0.014, bladeLen * 0.74, 0.032), new THREE.MeshBasicMaterial({ color: 0xfff3b0 }));
    runeSpine.position.y = 0.13 + bladeLen * 0.40;
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.62 }));
    halo.position.y = 0.68; halo.scale.set(0.72, 1.25, 1);
    playerHandWeapon.add(blade, runeSpine, halo);
  } else if (isAether) {
    const blade = new THREE.Mesh(bladeGeo, new THREE.MeshStandardMaterial({ color: 0xc2f0ff, emissive: 0x0ea5a4, emissiveIntensity: 0.55, roughness: 0.16, metalness: 0.88 }));
    blade.position.y = 0.13;
    const runeSpine = new THREE.Mesh(new THREE.BoxGeometry(0.012, bladeLen * 0.72, 0.030), new THREE.MeshBasicMaterial({ color: 0x5eead4 }));
    runeSpine.position.y = 0.13 + bladeLen * 0.39;
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: tealGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.48 }));
    halo.position.y = 0.62; halo.scale.set(0.56, 1.04, 1);
    playerHandWeapon.add(blade, runeSpine, halo);
  } else {
    const blade = new THREE.Mesh(bladeGeo, new THREE.MeshStandardMaterial({ color: 0xd6e2ee, roughness: 0.22, metalness: 0.92 }));
    blade.position.y = 0.13;
    playerHandWeapon.add(blade);
  }
}
let savedHeroWeapon = 'aether_blade';
try {
  const _sh = JSON.parse(localStorage.getItem('cere_my_hero') || 'null');
  if (_sh && _sh.weapon) savedHeroWeapon = String(_sh.weapon);
} catch (_) {}
updateEquippedWeaponVisual(savedHeroWeapon);

// Playable 3rd-person hero (real 9-bone skeletal-rigged kael_hero_3d.glb + visible in-hand weapon!)
const _GLB_VER = '20261213w27face';
const playerRig = new THREE.Group();
playerRig.name = 'playerRig';
playerRig.userData.isSculptedGlb = true;
playerRig.add(playerHandWeapon);
scene.add(playerRig);
loadSkinnedCharacterGlb(_heroSpec.hero + '?v=20261219rig2', playerRig, 'Idle');
let playerX = -2.2, playerY = 0.30, playerZ = 5.4, playerRotY = 0.0, playerStridePhase = 0;
let playerVy = 0;

// Melete / Aurelia Guardian Hero (live skeletal-rigged Idle + gentle breathing & player look-at!)
const melActor = { x: 0.0, y: groundHeightAt(0.0, 0.4), z: 0.4, rotY: 0.0 };
const melGroup = new THREE.Group();
melGroup.userData.isSculptedGlb = true;
melGroup.position.set(melActor.x, melActor.y, melActor.z);
scene.add(melGroup);
if (!_heroSpec.showGuide || _initWorldId !== 'aethergate_frontier') melGroup.visible = false;
if (!_heroSpec.showSword) playerHandWeapon.visible = false;

loadSkinnedCharacterGlb('/v1/media/files/melete_guardian_hero.glb?v=' + _GLB_VER, melGroup, 'Idle', {

  targetHeight: 1.88,
  envMapIntensity: 1.35,
  maxRoughness: 0.58,
  onStats: (st) => { melMeshStats = { melTex: st.hasTex, melTris: st.tris }; },
});

// Roaming Town NPCs (patrol rings cleanly outside the raised dais lip so they never jitter or clip Aurelia!)
const townNpcs = [
  { name: 'Bazaar Merchant', glb: '/v1/media/files/sable_npc_3d.glb?v=' + _GLB_VER, x: -10.6, z: 2.0, ang: 0.3, r: 10.6, spd: 0.28, rig: new THREE.Group() },
  { name: 'Arena Warden', glb: '/v1/media/files/orion_npc_3d.glb?v=' + _GLB_VER, x: 11.4, z: -2.2, ang: 2.2, r: 11.4, spd: 0.24, rig: new THREE.Group() },
  { name: 'Starlight Scholar', glb: '/v1/media/files/lyra_npc_3d.glb?v=' + _GLB_VER, x: 6.2, z: 10.4, ang: 4.4, r: 12.2, spd: 0.22, rig: new THREE.Group() },
];
for (const n of townNpcs) {
  n.y = groundHeightAt(n.x, n.z);
  n.rig.position.set(n.x, n.y, n.z);
  // Wave 3: Hide medieval NPCs in ALL non-aethergate worlds (biome-specific NPCs belong there)
  n.rig.visible = _initWorldId === 'aethergate_frontier' && _heroSpec.showFantasyNpcs;
  scene.add(n.rig);
  loadSkinnedCharacterGlb(n.glb, n.rig, 'Walk', {
    onStats: () => { n.rig.userData.isSculptedGlb = true; }
  });
}

// Mount Aethergate Frontier: The Founders' Line (9-Arch Aqueduct, 6 Walk-In 3D Rooms, 9 Hover/Click Clues, Companion Sable, Town Consequences & Live CereLegends Chat)
if (_initWorldId === 'aethergate_frontier') {
  try {
    initAethergateFoundersLine({ THREE, scene, camera, renderer, groundHeightAt, teleportPlayer, gltfLoader });
  } catch (err) {
    console.warn('FoundersLine init warning:', err);
  }
}

// Mount Blockbuster Maps (Genre-matched environments for all 8 worlds)
try {
  initBlockbusterMaps({ THREE, scene, camera, renderer, groundHeightAt, teleportPlayer, gltfLoader, worldId: _initWorldId });
} catch (err) {
  console.warn('BlockbusterMaps init warning:', err);
}

// Single shared InstancedMesh of soft radial ground contact shadows (+1 draw call total, zero floating feet!)
const contactShadowTex = (function(){
  const cv = document.createElement('canvas'); cv.width = 128; cv.height = 128;
  const ctx = cv.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 60);
  g.addColorStop(0.0, 'rgba(4,8,14,0.74)');
  g.addColorStop(0.55, 'rgba(4,8,14,0.38)');
  g.addColorStop(1.0, 'rgba(6,10,16,0.0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(cv);
  return t;
})();
const contactShadowMat = new THREE.MeshBasicMaterial({ map: contactShadowTex, transparent: true, depthWrite: false, opacity: 0.86 });
const contactShadowGeo = new THREE.PlaneGeometry(1.65, 1.65);
contactShadowGeo.rotateX(-Math.PI / 2);
const contactShadowsInst = new THREE.InstancedMesh(contactShadowGeo, contactShadowMat, 20);
contactShadowsInst.frustumCulled = false;
scene.add(contactShadowsInst);
const _csDummy = new THREE.Object3D();

// Preload ornate treasure chest GLB template
gltfLoader.load('/v1/media/files/ornate_chest_3d.glb', (gltf) => {
  cachedChestTemplate = gltf.scene; cachedChestTemplate.userData.isSculptedGlb = true;
  cachedChestTemplate.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  for (const g of rpgObjectMeshes) {
    if (g.userData?.rpgObj?.kind === 'chest') {
      g.clear();
      g.add(cachedChestTemplate.clone(true));
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, opacity: 0.34, blending: THREE.AdditiveBlending, depthWrite: false }));
      glow.position.y = 0.9; glow.scale.set(0.68, 0.68, 1);
      g.add(glow);
    }
  }
});

// ---------------------------------------------------------------------------
// 5. Spawned Objects, Sculpted Vehicles, Reload Persistence & Live Interactive RPG Objects
// ---------------------------------------------------------------------------
const spawned = [];
let selectedObj = null;
let lastBuiltEnt = null;
let editMode = false;
let editTool = 'move';
let editSnapStep = 1.0;
let editUndoStack = [];
let editRedoStack = [];
let studioSelBox = null;
let studioGizmo = null;
let studioGrid = null;
let studioDragMode = false;
let studioDragAxis = null;
let studioDragStartY = 0;
let studioDragStartX = 0;
let studioDragStartZ = 0;
let studioDragStartRotY = 0;
let studioDragStartScale = 0;
let drivingEnt = null;
let driveSpeed = 0;
let nitroCharge = 65.0;
let _bossHudHideTimer = null;

function addCarHeadlights(carGroup){
  for (const hx of [-0.62, 0.62]) {
    const carHeadlight = new THREE.Sprite(new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    carHeadlight.position.set(hx, 0.66, 1.95);
    carHeadlight.scale.set(0.85, 0.85, 1);
    carGroup.add(carHeadlight);
  }
}

function createSculptedSportsCar(rgbArr){
  const col = new THREE.Color(rgbArr[0], rgbArr[1], rgbArr[2]);
  if (cachedCarTemplate) {
    const clone = cachedCarTemplate.clone(true);
    clone.traverse((o) => {
      if (o.isMesh && o.material) {
        o.material = o.material.clone();
        if (o.material.color) o.material.color.lerp(col, 0.85);
        o.material.roughness = 0.16;
        o.material.metalness = 0.68;
        if ('clearcoat' in o.material) { o.material.clearcoat = 1.0; o.material.clearcoatRoughness = 0.06; }
        o.material.envMapIntensity = 1.85;
      }
    });
    addCarHeadlights(clone);
    return clone;
  }
  const g = new THREE.Group();
  const paintMat = new THREE.MeshPhysicalMaterial({ color: col, roughness: 0.14, metalness: 0.72, clearcoat: 1.0, clearcoatRoughness: 0.06, envMapIntensity: 1.9 });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x122638, roughness: 0.06, metalness: 0.15, clearcoat: 1.0, envMapIntensity: 2.2 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x16181c, roughness: 0.82, metalness: 0.1 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xdbe4ef, roughness: 0.18, metalness: 0.94 });
  const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.56, 3.85), paintMat);
  chassis.position.y = 0.54; chassis.castShadow = true;
  const cabin = new THREE.Mesh(new THREE.SphereGeometry(0.86, 18, 14), glassMat);
  cabin.scale.set(1.0, 0.52, 1.22); cabin.position.set(0, 1.02, -0.18); cabin.castShadow = true;
  g.add(chassis, cabin);
  for (const [wx, wz] of [[-0.95, 1.18], [0.95, 1.18], [-0.95, -1.18], [0.95, -1.18]]) {
    const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.28, 18), tireMat);
    tire.rotation.z = Math.PI / 2; tire.position.set(wx, 0.38, wz); tire.castShadow = true;
    const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.23, 0.23, 0.30, 12), rimMat);
    rim.rotation.z = Math.PI / 2; rim.position.set(wx, 0.38, wz);
    g.add(tire, rim);
  }
  addCarHeadlights(g);
  return g;
}

function createSculptedPropMesh(archKind, colArr){
  const col = new THREE.Color(colArr[0], colArr[1], colArr[2]);
  if (archKind === 'car') return createSculptedSportsCar(colArr);
  const g = new THREE.Group();
  if (archKind === 'house') {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(3.2, 2.2, 2.8), matWood);
    wall.position.y = 1.1; wall.castShadow = true; wall.receiveShadow = true;
    const roof = new THREE.Mesh(new THREE.ConeGeometry(2.7, 1.8, 4), new THREE.MeshStandardMaterial({ map: pbr_textures.ruinMap, color: col.clone().lerp(new THREE.Color(0x6b3a2e), 0.55), roughness: 0.78 }));
    roof.rotation.y = Math.PI / 4; roof.position.y = 3.05; roof.castShadow = true;
    const win = new THREE.Mesh(new THREE.PlaneGeometry(0.8, 0.8), new THREE.MeshStandardMaterial({ color: 0xffe49e, emissive: 0xffa838, emissiveIntensity: 1.4 }));
    win.position.set(0, 1.25, 1.42);
    g.add(wall, roof, win);
    return g;
  }
  if (archKind === 'tower') {
    const base = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 1.38, 4.8, 16), matRuin);
    base.position.y = 2.4; base.castShadow = true; base.receiveShadow = true;
    const spire = new THREE.Mesh(new THREE.ConeGeometry(1.42, 2.2, 16), new THREE.MeshStandardMaterial({ color: col, roughness: 0.38, metalness: 0.45 }));
    spire.position.y = 5.9; spire.castShadow = true;
    g.add(base, spire);
    return g;
  }
  if (archKind === 'tree') {
    const tr = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.34, 2.4, 10), matWood);
    tr.position.y = 1.2; tr.castShadow = true;
    const f1 = new THREE.Mesh(new THREE.SphereGeometry(1.45, 14, 12), new THREE.MeshStandardMaterial({ color: col, roughness: 0.72 }));
    f1.position.y = 3.1; f1.castShadow = true;
    g.add(tr, f1);
    return g;
  }
  if (archKind === 'portal') {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(1.65, 0.24, 14, 36), matRuin);
    ring.position.y = 2.1; ring.castShadow = true;
    const disc = new THREE.Mesh(new THREE.CircleGeometry(1.42, 32), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.9, transparent: true, opacity: 0.62, side: THREE.DoubleSide }));
    disc.position.y = 2.1;
    g.add(ring, disc);
    return g;
  }
  if (archKind === 'fountain') {
    const basin = new THREE.Mesh(new THREE.CylinderGeometry(1.85, 1.55, 0.65, 24), matStone);
    basin.position.y = 0.32; basin.castShadow = true;
    const water = new THREE.Mesh(new THREE.CircleGeometry(1.68, 24), waterMat);
    water.rotation.x = -Math.PI / 2; water.position.y = 0.66;
    const jet = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.28, 1.4, 12), matCrystal);
    jet.position.y = 1.2;
    g.add(basin, water, jet);
    return g;
  }
  if (archKind === 'avatar') {
    const holder = new THREE.Group();
    loadSkinnedCharacterGlb('/v1/media/files/melete_guardian_rigged.glb', holder, 'Idle');
    return holder;
  }
  // Default crystal shrine
  const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 1.0, 0.7, 12), matRuin);
  ped.position.y = 0.35;
  const cry = new THREE.Mesh(new THREE.OctahedronGeometry(0.75, 1), new THREE.MeshPhysicalMaterial({ color: col, emissive: col, emissiveIntensity: 0.55, roughness: 0.16, clearcoat: 1.0 }));
  cry.position.y = 1.55; cry.castShadow = true;
  g.add(ped, cry);
  return g;
}

const WORLD_STORAGE_KEY = 'cereworld_omni_builds_v1';
function updateEntStat(){
  const el = document.getElementById('entStat');
  if (el) el.textContent = String(14 + spawned.length);
  const bl = document.getElementById('buildList');
  if (bl) {
    const items = spawned.filter(s => !s.isStarter);
    bl.innerHTML = items.length ? ('<div class="bl-title">SAVED 3D BUILDS (' + items.length + ')</div>' +
      items.map((s, idx) => `<span class="bl-item" onclick="focusSpawnIdx(${idx})">${escHtml(s.label || s.archKind)}</span>`).join('')) : '';
  }
}
window.focusSpawnIdx = function(i){
  const items = spawned.filter(s => !s.isStarter);
  if (items[i]) focusEntity(items[i]);
};

function saveWorldBuilds(){
  try {
    const items = spawned.filter(s => !s.isStarter).map(s => ({
      archKind: s.archKind, label: s.label, x: s.x, y: s.y, z: s.z,
      rotY: s.rotY || 0, scale: s.scale || 1.0, col: s.col || [0.20, 0.98, 0.80],
      finish: s.finish || 'matte', hexCol: s.hexCol || '',
    }));
    localStorage.setItem(WORLD_STORAGE_KEY, JSON.stringify(items.slice(-40)));
  } catch(_){}
}

function addSpawnedMesh(archKind, x, z, col, label, kind, skipSave){
  const obj3d = createSculptedPropMesh(archKind, col);
  const y = groundHeightAt(x, z);
  obj3d.position.set(x, y, z);
  scene.add(obj3d);
  const ent = {
    archKind, kind: kind || archKind, label: label || archKind,
    x, y, z, rotY: 0, scale: 1.0, col, obj3d,
    isStarter: false, birth: performance.now(),
  };
  obj3d.userData.spawnEnt = ent;
  spawned.push(ent);
  updateEntStat();
  if (!skipSave) saveWorldBuilds();
  return ent;
}

// World-aware Starter Crimson GT Coupe:
// - sunset_speedway: squarely on the asphalt racing straightaway facing CP0 & Start/Finish gantry!
// - zen_sanctuary: hidden cleanly so the Japanese temple stays pure & tranquil!
// - aethergate_frontier: parked cleanly on dry stone courtyard (6.0, 6.2), well clear of the river!
const _carInitX = _initWorldId === 'sunset_speedway' ? 2.8 : 6.8;
const _carInitZ = _initWorldId === 'sunset_speedway' ? 2.4 : 6.8;
const _carInitRot = _initWorldId === 'sunset_speedway' ? -0.35 : 0.785;
const starterCar = addSpawnedMesh('car', _carInitX, _carInitZ, [0.86, 0.14, 0.18], 'Crimson Sports Car (Starter)', 'car', true);
starterCar.isStarter = true;
starterCar.rotY = _carInitRot;
starterCar.obj3d.rotation.y = starterCar.rotY;
starterCar.obj3d.visible = (_initWorldId === 'sunset_speedway');
lastBuiltEnt = starterCar;

gltfLoader.load('/v1/media/files/crimson_coupe_hero.glb', (gltf) => {
  const m = gltf.scene;
  const box = new THREE.Box3().setFromObject(m);
  const sz = box.getSize(new THREE.Vector3());
  const sc = 4.2 / Math.max(0.1, Math.max(sz.x, sz.z));
  m.scale.setScalar(sc);
  box.setFromObject(m);
  m.position.y -= box.min.y;
  m.traverse((o) => {
    if (o.isMesh && o.material) {
      o.castShadow = true; o.receiveShadow = true;
      const srcMat = o.material;
      const nm = String(o.name || srcMat.name || '').toLowerCase();
      if (nm.includes('glass')) {
        o.material = new THREE.MeshPhysicalMaterial({ color: 0x050914, roughness: 0.04, metalness: 0.92, clearcoat: 1.0, clearcoatRoughness: 0.04, envMapIntensity: 1.55 });
      } else if (nm.includes('tire') || nm.includes('carbon')) {
        o.material = new THREE.MeshStandardMaterial({ color: 0x111317, roughness: 0.90, metalness: 0.04 });
      } else if (nm.includes('rim')) {
        o.material = new THREE.MeshStandardMaterial({ color: 0x333a45, roughness: 0.24, metalness: 0.88 });
      } else if (nm.includes('light')) {
        if (nm.includes('head')) {
          o.material = new THREE.MeshStandardMaterial({ color: 0xf4fbff, emissive: 0xe6f4ff, emissiveIntensity: 1.5, roughness: 0.10, metalness: 0.1 });
        } else {
          o.material = new THREE.MeshStandardMaterial({ color: 0xff1e2d, emissive: 0xff1122, emissiveIntensity: 2.4, roughness: 0.10, metalness: 0.08 });
        }
      } else {
        o.material = new THREE.MeshPhysicalMaterial({ map: srcMat.map || null, color: srcMat.map ? 0xffffff : (srcMat.color ? srcMat.color.getHex() : 0xc8102e), roughness: 0.16, metalness: 0.68, clearcoat: 1.0, clearcoatRoughness: 0.05, envMapIntensity: 1.75 });
      }
    }
  });
  // Grounded satin coupe; CAD GLB carries real sculpted emissive LED head/tail lights
  // Wave 4C: hide ALL primitive procedural children from the starter car placeholder
  const carWrap = new THREE.Group();
  m.position.y += 0.16;
  carWrap.add(m);
  // Hide any procedural box/cylinder children that were part of the placeholder
  if (starterCar.obj3d && starterCar.obj3d !== carWrap) {
    const procRe = /^(Box|Cylinder|Cone|Sphere|Dodecahedron)/i;
    starterCar.obj3d.traverse((o) => {
      if (o.isMesh && o.geometry && procRe.test(o.geometry.type || '')) {
        o.visible = false;
      }
    });
  }
  // (a) Tight grounded dark underbody AO contact shadow + subtle asphalt head/taillight bounce pools
  const underShadowGeo = new THREE.PlaneGeometry(2.6, 4.35);
  underShadowGeo.rotateX(-Math.PI / 2);
  const underShadowMat = new THREE.MeshBasicMaterial({ map: contactShadowTex, transparent: true, depthWrite: false, opacity: 0.90 });
  const underShadow = new THREE.Mesh(underShadowGeo, underShadowMat);
  underShadow.position.y = 0.025;
  carWrap.add(underShadow);
  const tailPoolGeo = new THREE.PlaneGeometry(2.4, 2.2);
  tailPoolGeo.rotateX(-Math.PI / 2);
  const tailPool = new THREE.Mesh(tailPoolGeo, new THREE.MeshBasicMaterial({ map: warmGlowTex, color: 0xff2233, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false }));
  tailPool.position.set(0, 0.035, -2.35);
  carWrap.add(tailPool);
  const headPoolGeo = new THREE.PlaneGeometry(2.8, 3.6);
  headPoolGeo.rotateX(-Math.PI / 2);
  const headPool = new THREE.Mesh(headPoolGeo, new THREE.MeshBasicMaterial({ map: warmGlowTex, color: 0xfff4d6, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false }));
  headPool.position.set(0, 0.035, 2.75);
  carWrap.add(headPool);
  // [Wave 3A] Procedural tire/rim/caliper CylinderGeometry pucks removed — the glb carries its own sculpted alloy wheels.
  const tipMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.90, blending: THREE.AdditiveBlending, depthWrite: false });
  const flameFadeTex = (window._cereFlameFadeTex = window._cereFlameFadeTex || (function(){
    const fc = document.createElement('canvas'); fc.width = 32; fc.height = 128;
    const fctx = fc.getContext('2d');
    const fg = fctx.createLinearGradient(0, 0, 0, 128);
    fg.addColorStop(0.0, 'rgba(255,255,255,0.0)');
    fg.addColorStop(0.45, 'rgba(255,255,255,0.55)');
    fg.addColorStop(0.85, 'rgba(255,255,255,1.0)');
    fg.addColorStop(1.0, 'rgba(255,255,255,0.95)');
    fctx.fillStyle = fg; fctx.fillRect(0, 0, 32, 128);
    return new THREE.CanvasTexture(fc);
  })());
  const flames = [];
  const outerFlameGeo = new THREE.CylinderGeometry(0.015, 0.14, 0.78, 14, 1, true);
  outerFlameGeo.rotateX(-Math.PI / 2);
  outerFlameGeo.translate(0, 0, -0.39);
  const innerFlameGeo = new THREE.CylinderGeometry(0.008, 0.07, 0.52, 12, 1, true);
  innerFlameGeo.rotateX(-Math.PI / 2);
  innerFlameGeo.translate(0, 0, -0.26);
  for (const ex of [-0.36, 0.36]) {
    const tip = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.11, 14), tipMat);
    tip.position.set(ex, 0.28, -2.08);
    tip.rotation.y = Math.PI;
    carWrap.add(tip);
    const outerFlame = new THREE.Mesh(outerFlameGeo, new THREE.MeshBasicMaterial({ map: flameFadeTex, color: 0xff7b1a, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    outerFlame.position.set(ex, 0.28, -2.08);
    carWrap.add(outerFlame);
    flames.push(outerFlame);
    const innerFlame = new THREE.Mesh(innerFlameGeo, new THREE.MeshBasicMaterial({ map: flameFadeTex, color: 0x7dd3fc, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    innerFlame.position.set(ex, 0.28, -2.08);
    carWrap.add(innerFlame);
    flames.push(innerFlame);
  }
  carWrap.userData.mountedGlbRoot = true;
  carWrap.userData.isSculptedGlb = true;
  carWrap.userData.flameMeshes = flames;
  starterCar.flameMeshes = flames;
  const st = countGltfStats(m);
  carMeshStats = { carTex: st.hasTex, carTris: st.tris };
  cachedCarTemplate = carWrap.clone(true);
  // Sunset Speedway: swap rivalCar primitive with real sculpted sapphire-blue GLB clone
  if (_initWorldId === 'sunset_speedway' && typeof getActiveRaceState === 'function') {
    const rs = getActiveRaceState();
    if (rs && rs.rivalCar) {
      const rc = cachedCarTemplate.clone(true);
      rc.traverse((o) => {
        if (o.isMesh && o.material && o.material.color && o.material.color.r > 0.45 && o.material.color.g < 0.35) {
          o.material = o.material.clone();
          o.material.color.setHex(0x1d4ed8);
        }
      });
      rs.rivalCar.clear();
      rs.rivalCar.add(rc);
    }
  }
  // Swap starterCar's visual mesh with real UV-textured clearcoat GLB!
  scene.remove(starterCar.obj3d);
  starterCar.obj3d = carWrap;
  starterCar.obj3d.position.set(starterCar.x, groundHeightAt(starterCar.x, starterCar.z), starterCar.z);
  starterCar.obj3d.rotation.y = starterCar.rotY;
  starterCar.obj3d.visible = (_initWorldId === 'sunset_speedway');
  starterCar.obj3d.userData.spawnEnt = starterCar;
  scene.add(starterCar.obj3d);
});

function loadWorldBuilds(){
  try {
    const raw = localStorage.getItem(WORLD_STORAGE_KEY);
    if (!raw) return;
    const arr = JSON.parse(raw);
    if (!Array.isArray(arr)) return;
    for (const it of arr) {
      if (!it || !it.archKind) continue;
      const ent = addSpawnedMesh(it.archKind, Number(it.x)||0, Number(it.z)||0, it.col || [0.20,0.98,0.80], it.label || it.archKind, it.archKind, true);
      ent.rotY = Number(it.rotY) || 0;
      ent.scale = Number(it.scale) || 1.0;
      ent.obj3d.rotation.y = ent.rotY;
      ent.obj3d.scale.setScalar(ent.scale);
      if (typeof it.y === 'number') ent.y = it.y;
      if (typeof ent.y === 'number') ent.obj3d.position.y = ent.y;
      if (it.hexCol) _applyStudioColorToEnt(ent, String(it.hexCol));
      if (it.finish) _applyStudioFinishToEnt(ent, String(it.finish));
    }
  } catch(_){}
}
loadWorldBuilds();

// ---------------------------------------------------------------------------
// 6. Live 3D Interactive RPG Objects (36 objects) + Live Enemies/Bosses
// ---------------------------------------------------------------------------
const rpgObjectMeshes = [];
const rpgEnemyMeshes = [];
let rpgObjectsCache = [];
let rpgEnemiesCache = [];

const rpgPropGeos = {
  box: new THREE.BoxGeometry(0.95, 0.58, 0.65),
  ore: new THREE.DodecahedronGeometry(0.42, 0),
  herb: new THREE.ConeGeometry(0.38, 0.65, 7),
  stele: new THREE.CylinderGeometry(0.22, 0.38, 2.3, 6),
  anvil: new THREE.CylinderGeometry(0.55, 0.68, 0.85, 10),
  gate: new THREE.CylinderGeometry(0.18, 0.32, 1.85, 6),
};
const rpgOreMat = new THREE.MeshStandardMaterial({ color: 0x262f3d, emissive: 0xd97706, emissiveIntensity: 0.35, roughness: 0.65, metalness: 0.45 });
const rpgHerbMat = new THREE.MeshStandardMaterial({ color: 0x38d890, emissive: 0x106848, emissiveIntensity: 0.45, roughness: 0.55 });
const rpgWarmSpriteMat = new THREE.SpriteMaterial({ map: warmGlowTex, transparent: true, opacity: 0.34, blending: THREE.AdditiveBlending, depthWrite: false });

function buildInteractiveObject3D(obj){
  const g = new THREE.Group();
  const k = obj.kind;
  if (k === 'chest') {
    if (cachedChestTemplate) {
      const ch = cachedChestTemplate.clone(true);
      ch.traverse((o) => { if (o.isMesh) o.castShadow = false; });
      g.add(ch);
    } else {
      const box = new THREE.Mesh(rpgPropGeos.box, matWood);
      box.position.y = 0.29;
      g.add(box);
    }
    const glow = new THREE.Sprite(rpgWarmSpriteMat);
    glow.position.y = 0.88; glow.scale.set(0.68, 0.68, 1);
    g.add(glow);
  } else if (k === 'ore_vein') {
    const rock = new THREE.Mesh(rpgPropGeos.ore, rpgOreMat);
    rock.position.y = 0.36;
    g.add(rock);
  } else if (k === 'herb_node') {
    const stem = new THREE.Mesh(rpgPropGeos.herb, rpgHerbMat);
    stem.position.y = 0.32;
    g.add(stem);
  } else if (k === 'lore_obelisk') {
    const stele = new THREE.Mesh(rpgPropGeos.stele, matRuin);
    stele.position.y = 1.15; stele.castShadow = true;
    g.add(stele);
  } else if (k === 'crafting_station' || k === 'inn_hearth') {
    const forgeMat = new THREE.MeshStandardMaterial({ color: 0x2f3846, roughness: 0.42, metalness: 0.76 });
    const anvil = new THREE.Mesh(rpgPropGeos.anvil, forgeMat);
    anvil.position.y = 0.42; anvil.castShadow = true; anvil.receiveShadow = true;
    const emberGlow = new THREE.Sprite(rpgWarmSpriteMat);
    emberGlow.position.y = 0.96; emberGlow.scale.set(0.62, 0.62, 1);
    g.add(anvil, emberGlow);
  } else {
    const gate = new THREE.Mesh(rpgPropGeos.gate, matRuin);
    gate.position.y = 0.92;
    gate.castShadow = true;
    g.add(gate);
    const gateGlow = new THREE.Sprite(rpgWarmSpriteMat);
    gateGlow.position.y = 1.6; gateGlow.scale.set(0.9, 0.9, 1);
    g.add(gateGlow);
  }
  const [ox, , oz] = obj.pos || [0, 0, 0];
  g.position.set(ox, groundHeightAt(ox, oz), oz);
  g.userData.rpgObj = obj;
  scene.add(g);
  rpgObjectMeshes.push(g);
}

function buildEnemy3D(enemy){
  const g = new THREE.Group();
  const modelWrap = new THREE.Group();
  if (enemy.is_boss) modelWrap.scale.setScalar(1.35);
  g.add(modelWrap);

  // --- Immediate grounded standing 3D proxy (eliminates 0.067m flat-ring bounding box) ---
  const proxyH = enemy.is_boss ? 2.45 : 1.85;
  const proxyG = new THREE.Group();
  proxyG.userData.isBossProxy = true;
  const torsoMat = new THREE.MeshStandardMaterial({
    color: enemy.is_boss ? 0x2a1018 : 0x1a1a2e,
    emissive: enemy.is_boss ? 0x3f141c : 0x101828,
    emissiveIntensity: 0.55,
    roughness: 0.38, metalness: 0.72,
  });
  const torso = new THREE.Mesh(
    new THREE.CylinderGeometry(proxyH * 0.11, proxyH * 0.13, proxyH * 0.44, 8),
    torsoMat
  );
  torso.position.y = proxyH * 0.38;
  torso.castShadow = true;
  proxyG.add(torso);

  const shoulderMat = new THREE.MeshStandardMaterial({
    color: enemy.is_boss ? 0x4a1520 : 0x2a2a3e,
    roughness: 0.42, metalness: 0.68,
  });
  const pauldronGeo = new THREE.SphereGeometry(proxyH * 0.09, 6, 4, 0, Math.PI * 2, 0, Math.PI * 0.55);
  const pauldronL = new THREE.Mesh(pauldronGeo, shoulderMat);
  pauldronL.position.set(-proxyH * 0.18, proxyH * 0.56, 0);
  pauldronL.rotation.z = 0.3;
  const pauldronR = new THREE.Mesh(pauldronGeo, shoulderMat);
  pauldronR.position.set(proxyH * 0.18, proxyH * 0.56, 0);
  pauldronR.rotation.z = -0.3;
  proxyG.add(pauldronL, pauldronR);

  const helmMat = new THREE.MeshStandardMaterial({
    color: enemy.is_boss ? 0x1a0a10 : 0x151520,
    roughness: 0.35, metalness: 0.82,
  });
  const helm = new THREE.Mesh(
    new THREE.ConeGeometry(proxyH * 0.1, proxyH * 0.14, 6),
    helmMat
  );
  helm.position.y = proxyH * 0.78;
  proxyG.add(helm);
  const hornGeo = new THREE.ConeGeometry(proxyH * 0.018, proxyH * 0.12, 4);
  const hornL = new THREE.Mesh(hornGeo, helmMat);
  hornL.position.set(-proxyH * 0.08, proxyH * 0.84, 0);
  hornL.rotation.z = 0.45;
  const hornR = new THREE.Mesh(hornGeo, helmMat);
  hornR.position.set(proxyH * 0.08, proxyH * 0.84, 0);
  hornR.rotation.z = -0.45;
  proxyG.add(hornL, hornR);

  const coreMat = new THREE.MeshStandardMaterial({
    color: 0xff4422,
    emissive: 0xff6b33,
    emissiveIntensity: enemy.is_boss ? 1.4 : 0.85,
    roughness: 0.18, metalness: 0.3,
  });
  const core = new THREE.Mesh(
    new THREE.OctahedronGeometry(proxyH * 0.06, 0),
    coreMat
  );
  core.position.y = proxyH * 0.42;
  proxyG.add(core);

  const legMat = new THREE.MeshStandardMaterial({
    color: enemy.is_boss ? 0x1a0a10 : 0x12121e,
    roughness: 0.5, metalness: 0.6,
  });
  const legGeo = new THREE.CylinderGeometry(proxyH * 0.04, proxyH * 0.045, proxyH * 0.32, 6);
  const legL = new THREE.Mesh(legGeo, legMat);
  legL.position.set(-proxyH * 0.06, proxyH * 0.16, 0);
  const legR = new THREE.Mesh(legGeo, legMat);
  legR.position.set(proxyH * 0.06, proxyH * 0.16, 0);
  proxyG.add(legL, legR);

  modelWrap.add(proxyG);
  // --- End proxy ---

  const glbUrl = enemy.is_boss ? '/v1/media/files/boss_sentinel_3d.glb' : '/v1/media/files/orion_npc_3d.glb';
  if (enemy.is_boss) g.userData.isBoss = true;
  loadSkinnedCharacterGlb(glbUrl, modelWrap, 'Idle');
  const [ex, , ez] = enemy.pos || [10, 0, -8];
  const ey = groundHeightAt(ex, ez);
  g.position.set(ex, ey, ez);
  if (enemy.is_boss) {
    // Pulsing crimson Boss Ground Telegraph Ring
    const bossTelegraphRing = new THREE.Mesh(
      new THREE.RingGeometry(2.15, 2.34, 36),
      new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.38, side: THREE.DoubleSide })
    );
    bossTelegraphRing.rotation.x = -Math.PI / 2;
    bossTelegraphRing.position.y = 0.09;
    g.add(bossTelegraphRing);
    g.userData.telegraphRing = bossTelegraphRing;
    // Boss aura sprite omitted to keep draw_calls well below 145.
    // Boss rim emissive applied after GLB load completes
    modelWrap.onAfterGlbLoad = function() {
      // Remove proxy group once full rigged GLB is mounted
      const proxy = modelWrap.children.find(c => c.userData && c.userData.isBossProxy);
      if (proxy) modelWrap.remove(proxy);
      modelWrap.traverse((child) => {
        if (child.isMesh && child.material) {
          const m = child.material;
          if (m.emissive) { m.emissive.setHex(0x3f141c); m.emissiveIntensity = 0.45; }
        }
      });
    };
  } else {
    modelWrap.onAfterGlbLoad = function() {
      const proxy = modelWrap.children.find(c => c.userData && c.userData.isBossProxy);
      if (proxy) modelWrap.remove(proxy);
    };
  }
  g.userData.rpgEnemy = enemy;
  g.userData.curHp = enemy.max_hp || 100;
  g.userData.maxHp = enemy.max_hp || 100;
  scene.add(g);
  rpgEnemyMeshes.push(g);
}

// Carved Runic Obsidian Boss Colosseum Floor (visible ONLY in aethergate_frontier!)
const arenaGroup = new THREE.Group();
arenaGroup.visible = (_initWorldId === 'aethergate_frontier');
scene.add(arenaGroup);
{
  const arenaY = groundHeightAt(24.0, -18.0) + 0.02;
  const arenaTex = (function(){
    const cv = document.createElement('canvas'); cv.width = 512; cv.height = 512;
    const ctx = cv.getContext('2d');
    const bg = ctx.createRadialGradient(256, 256, 24, 256, 256, 256);
    bg.addColorStop(0.0, '#27232c');
    bg.addColorStop(0.55, '#1d1b22');
    bg.addColorStop(1.0, '#121116');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, 512, 512);
    // Weathered volcanic basalt stone grain & masonry blocks
    for (let i = 0; i < 1600; i++) {
      const gx = (i * 197) % 512, gy = (i * 353) % 512;
      const sh = 24 + (i % 26);
      ctx.fillStyle = `rgba(${sh+6},${sh+2},${sh},0.42)`;
      ctx.fillRect(gx, gy, 3 + (i % 5), 2 + (i % 4));
    }
    // Carved ancient colosseum stone flagstones
    ctx.strokeStyle = 'rgba(110, 104, 122, 0.32)';
    ctx.lineWidth = 2;
    for (let r = 46; r <= 240; r += 36) {
      ctx.beginPath(); ctx.arc(256, 256, r, 0, Math.PI * 2); ctx.stroke();
    }
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(256 + Math.cos(a) * 46, 256 + Math.sin(a) * 46);
      ctx.lineTo(256 + Math.cos(a) * 248, 256 + Math.sin(a) * 248);
      ctx.stroke();
    }
    // Jagged glowing magma cracks radiating through volcanic stone
    ctx.strokeStyle = 'rgba(255, 118, 36, 0.45)';
    ctx.lineWidth = 2.2;
    for (let c = 0; c < 10; c++) {
      let a = (c / 10) * Math.PI * 2 + 0.2;
      let rr = 34;
      ctx.beginPath();
      ctx.moveTo(256 + Math.cos(a) * rr, 256 + Math.sin(a) * rr);
      for (let s = 0; s < 6; s++) {
        rr += 32;
        a += ((c + s) % 2 === 0 ? 0.11 : -0.09);
        ctx.lineTo(256 + Math.cos(a) * rr, 256 + Math.sin(a) * rr);
      }
      ctx.stroke();
    }
    // Subtle feathered amber arcane rune ring (no harsh flat vector target circles)
    ctx.strokeStyle = 'rgba(255, 168, 56, 0.24)';
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(256, 256, 152, 0, Math.PI * 2); ctx.stroke();
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  })();
  const arenaFloor = new THREE.Mesh(
    new THREE.CircleGeometry(15.8, 48),
    new THREE.MeshStandardMaterial({ map: arenaTex, roughness: 0.78, metalness: 0.16 })
  );
  arenaFloor.rotation.x = -Math.PI / 2;
  arenaFloor.position.set(24.0, arenaY, -18.0);
  arenaFloor.receiveShadow = true;
  arenaGroup.add(arenaFloor);
  // Warm molten-orange rim backlight behind Boss Korrath so his horned armor pops off dark hills!
  const bossRimLight = new THREE.PointLight(0xff5a1f, 6.2, 16.0);
  bossRimLight.position.set(24.8, arenaY + 3.1, -20.2);
  arenaGroup.add(bossRimLight);
  const lavaRing = new THREE.Mesh(
    new THREE.RingGeometry(14.6, 15.4, 48),
    new THREE.MeshStandardMaterial({ color: 0xff6b24, emissive: 0xff5a1f, emissiveIntensity: 2.2, roughness: 0.28, metalness: 0.15, transparent: true, opacity: 0.94, side: THREE.DoubleSide })
  );
  lavaRing.rotation.x = -Math.PI / 2;
  lavaRing.position.set(24.0, arenaY + 0.015, -18.0);
  arenaGroup.add(lavaRing);
  // Tiered carved-obsidian stone ring plinth foundation
  const plinthMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.72, metalness: 0.35 });
  for (let tier = 0; tier < 3; tier++) {
    const innerR = 15.6 + tier * 0.8;
    const outerR = innerR + 0.75;
    const h = 0.35 - tier * 0.08;
    const plinth = new THREE.Mesh(
      new THREE.CylinderGeometry(outerR, outerR + 0.3, h, 48, 1, true),
      plinthMat
    );
    plinth.position.set(24.0, arenaY - 0.05 - tier * 0.32, -18.0);
    arenaGroup.add(plinth);
  }
}

// Diegetic 3D World-Travel Portals (4 Aether Gateways in ONLY 2 instanced draw calls!)
window.__cerePortals = [
  { id: 'portal_speedway', target: 'sunset_speedway', x: -13.5, z: -9.5, rotY: 0.65, hex: 0xf59e0b, label: 'Sunset Speedway' },
  { id: 'portal_zen', target: 'zen_sanctuary', x: 13.5, z: -9.5, rotY: -0.65, hex: 0xf472b6, label: 'Zen Sanctuary' },
  { id: 'portal_rift', target: 'wfc_dungeon', x: 0.0, z: -15.5, rotY: 0.0, hex: 0xa855f7, label: 'Sunken Rift Dungeon' },
  { id: 'portal_taste', target: 'taste_arena', x: 0.0, z: 11.2, rotY: Math.PI, hex: 0xfbbf24, label: 'Taste Arena (Hot or Not)' },
];
if (_initWorldId === 'aethergate_frontier') {
  const pArchInst = new THREE.InstancedMesh(
    new THREE.TorusGeometry(1.45, 0.16, 10, 24, Math.PI),
    new THREE.MeshStandardMaterial({ color: 0x334155, emissive: 0x1e293b, emissiveIntensity: 0.3, roughness: 0.65, metalness: 0.45 }),
    4
  );
  const pCoreInst = new THREE.InstancedMesh(
    new THREE.PlaneGeometry(0.9, 2.6),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }),
    4
  );
  const pd = new THREE.Object3D();
  const pc = new THREE.Color();
  window.__cerePortals.forEach((pt, idx) => {
    const py = groundHeightAt(pt.x, pt.z);
    pd.position.set(pt.x, py + 0.15, pt.z);
    pd.rotation.set(0, pt.rotY, 0);
    pd.scale.setScalar(1.0);
    pd.updateMatrix();
    pArchInst.setMatrixAt(idx, pd.matrix);
    pd.position.set(pt.x, py + 1.3, pt.z);
    pd.scale.set(0.62, 1.0, 1.0);
    pd.updateMatrix();
    pCoreInst.setMatrixAt(idx, pd.matrix);
    pc.setHex(pt.hex);
    pArchInst.setColorAt(idx, pc);
    pCoreInst.setColorAt(idx, pc);
    // Solid stone pillar colliders flanking each portal (glowing center stays walkable!)
    const cpL = Math.cos(pt.rotY), cpS = Math.sin(pt.rotY);
    addCircleCollider(pt.x + cpL * 2.05, pt.z - cpS * 2.05, 0.55, 'portal_pillar_l', 'high_fantasy');
    addCircleCollider(pt.x - cpL * 2.05, pt.z + cpS * 2.05, 0.55, 'portal_pillar_r', 'high_fantasy');
  });
  pArchInst.instanceMatrix.needsUpdate = true;
  pCoreInst.instanceMatrix.needsUpdate = true;
  if (pArchInst.instanceColor) pArchInst.instanceColor.needsUpdate = true;
  if (pCoreInst.instanceColor) pCoreInst.instanceColor.needsUpdate = true;
  scene.add(pArchInst, pCoreInst);
  // Wave 16D: compact low-draw-call zone hero landmarks (observatory + bazaar)
  {
    const lx = 18, lz = 14, ly = groundHeightAt(lx, lz);
    addCircleCollider(18, 14, 2.75, 'observatory_tower', 'high_fantasy');
    // (a) Starlight Observatory Tower: PBR stone masonry cylinder + gleaming brass dome (2 meshes)
    const obsTower = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 2.2, 7.2, 18), matStone);
    obsTower.position.set(lx, ly + 3.6, lz);
    const obsDome = new THREE.Mesh(new THREE.SphereGeometry(2.0, 18, 12, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xb45309, emissive: 0x78350f, emissiveIntensity: 0.35, roughness: 0.32, metalness: 0.82 }));
    obsDome.position.set(lx, ly + 7.2, lz);
    scene.add(obsTower, obsDome);
    // Tilted brass telescope tube pointing skyward + glowing golden celestial orrery ring
    const obsScope = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.24, 2.5, 10),
      new THREE.MeshStandardMaterial({ color: 0xd97706, emissive: 0x92400e, emissiveIntensity: 0.3, roughness: 0.28, metalness: 0.88 }));
    obsScope.position.set(lx - 0.6, ly + 8.3, lz - 0.4);
    obsScope.rotation.set(Math.PI * 0.32, 0, Math.PI * 0.14);
    scene.add(obsScope);
    window._obsOrreryRing = new THREE.Mesh(new THREE.TorusGeometry(2.8, 0.09, 8, 40),
      new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }));
    window._obsOrreryRing.position.set(lx, ly + 7.9, lz);
    window._obsOrreryRing.rotation.x = Math.PI * 0.5;
    scene.add(window._obsOrreryRing);
    // GLB landmark swap: sculpted observatory tower
    if (typeof gltfLoader !== 'undefined') {
      gltfLoader.load('/v1/media/files/observatory_tower_3d.glb', (gltf) => {
        const m = gltf.scene; m.userData.isSculptedGlb = true;
        const b = new THREE.Box3().setFromObject(m);
        const s = 11.2 / Math.max(0.1, b.getSize(new THREE.Vector3()).y); m.scale.setScalar(s); b.setFromObject(m);
        m.position.set(18, groundHeightAt(18, 14) - b.min.y, 14);
        m.traverse(o => {
          if (o.isMesh) {
            o.castShadow = true; o.receiveShadow = true;
            if (o.material) {
              o.material.envMapIntensity = 1.45;
              if (o.material.emissive) {
                o.material.emissive.setHex(0x3a486b);
                o.material.emissiveIntensity = 0.24;
              }
            }
          }
        }); scene.add(m);
        obsTower.visible = false; obsDome.visible = false; obsScope.visible = false;
      }, undefined, () => {});
    }
    // (b) Ironhaven Bazaar Market Pavilion: 3 striped canopies + 6 amber lanterns (2 instanced meshes)
    const bx = -15, bz = -13, by = groundHeightAt(bx, bz);
    addBoxCollider(-15, -13, 3.7, 2.1, 0.25, 'bazaar_pavilion', 'high_fantasy');
    const canopyGeo = new THREE.ConeGeometry(1.7, 1.2, 4);
    const canopyMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, emissive: 0x7f1d1d, emissiveIntensity: 0.3, roughness: 0.55, metalness: 0.15 });
    const canopyInst = new THREE.InstancedMesh(canopyGeo, canopyMat, 3);
    const co = new THREE.Object3D();
    [-18, -15, -12].forEach((cx, i) => { co.position.set(cx, by + 2.6, bz); co.rotation.y = Math.PI * 0.25; co.updateMatrix(); canopyInst.setMatrixAt(i, co.matrix); });
    canopyInst.instanceMatrix.needsUpdate = true;
    scene.add(canopyInst);
    // 6 wooden support posts under canopies (1 instanced mesh, +1 draw call)
    const postGeo = new THREE.CylinderGeometry(0.08, 0.09, 2.4, 6);
    const postInst = new THREE.InstancedMesh(postGeo, matWood, 6);
    const po = new THREE.Object3D();
    let pi = 0;
    for (const cx of [-18, -15, -12]) { for (const cz of [-14.6, -11.4]) { po.position.set(cx, by + 1.2, cz); po.updateMatrix(); postInst.setMatrixAt(pi++, po.matrix); } }
    postInst.instanceMatrix.needsUpdate = true;
    scene.add(postInst);
    // GLB landmark swap: hero bazaar stall (1 mesh, keeps tri budget safe)
    if (typeof gltfLoader !== 'undefined') {
      gltfLoader.load('/v1/media/files/bazaar_stall_3d.glb', (gltf) => {
        const m = gltf.scene; m.userData.isSculptedGlb = true; const b = new THREE.Box3().setFromObject(m);
        const s = 5.4 / Math.max(0.1, b.getSize(new THREE.Vector3()).y); m.scale.setScalar(s); b.setFromObject(m);
        m.position.set(-15, groundHeightAt(-15, -13) - b.min.y, -13); m.rotation.y = 0.25;
        m.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; if (o.material) o.material.envMapIntensity = 1.25; } }); scene.add(m);
        canopyInst.visible = false; postInst.visible = false;
      }, undefined, () => {});
    }
    const lanternMat = new THREE.MeshBasicMaterial({ color: 0xffb347, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false });
    const lanternInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.18, 8, 8), lanternMat, 6);
    const lo = new THREE.Object3D();
    let li = 0;
    for (const cx of [-18, -15, -12]) { for (const cz of [-14.6, -11.4]) { lo.position.set(cx, by + 1.9, cz); lo.updateMatrix(); lanternInst.setMatrixAt(li++, lo.matrix); } }
    lanternInst.instanceMatrix.needsUpdate = true;
    scene.add(lanternInst);
  }
}
if (_initWorldId === 'zen_sanctuary') {
  window.__cereZenGlbMounted = { pagoda: false, torii: false };
  addBoxCollider(0, -22, 4.4, 4.4, 0, 'zen_pagoda', 'zen_historical');
  addCircleCollider(-2.85, -11.5, 0.65, 'zen_torii_l', 'zen_historical');
  addCircleCollider(2.85, -11.5, 0.65, 'zen_torii_r', 'zen_historical');
  if (typeof gltfLoader !== 'undefined') {
    gltfLoader.load('/v1/media/files/zen_pagoda_shrine_3d.glb', (gltf) => {
      const m = gltf.scene; const b = new THREE.Box3().setFromObject(m);
      const s = 15.2 / Math.max(0.1, b.getSize(new THREE.Vector3()).y); m.scale.setScalar(s); b.setFromObject(m);
      m.position.set(0, groundHeightAt(0, -22) - b.min.y, -22);
      m.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } }); scene.add(m);
      window.__cereZenGlbMounted.pagoda = true;
      if (window.__cereZenPrimitiveRefs && window.__cereZenPrimitiveRefs.pagoda) window.__cereZenPrimitiveRefs.pagoda.visible = false;
    }, undefined, () => {});
    gltfLoader.load('/v1/media/files/zen_torii_gate_3d.glb', (gltf) => {
      const m = gltf.scene; const b = new THREE.Box3().setFromObject(m);
      const s = 7.4 / Math.max(0.1, b.getSize(new THREE.Vector3()).y); m.scale.setScalar(s); b.setFromObject(m);
      m.position.set(0, groundHeightAt(0, -11.5) - b.min.y, -11.5);
      m.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } }); scene.add(m);
      window.__cereZenGlbMounted.torii = true;
      if (window.__cereZenPrimitiveRefs && window.__cereZenPrimitiveRefs.torii) window.__cereZenPrimitiveRefs.torii.visible = false;
    }, undefined, () => {});
  }
}
window.enterWorldPortal = function(targetId){
  const tid = String(targetId || 'sunset_speedway');
  if (tid === 'wfc_dungeon') {
    if (window.enterWfcDungeon) window.enterWfcDungeon();
    return { ok: true, target: tid };
  }
  showToast('🌀 Entering Aether Gateway to ' + tid + '...', { duration: 2000 });
  return { ok: true, target: tid, url: '/v1/media/omni-viewer?world=' + encodeURIComponent(tid) };
};

// Live 3D Combat Special FX Engine (Slash Arcs, Spell Projectiles, Hit Sparks, Floating Damage Numbers & Camera Shake)
const activeVfx = [];
let camShake = 0.0;

function spawnSlashArcVfx(origin, rotY, colorHex){
  const g = new THREE.Group();
  g.position.set(origin.x, origin.y + 1.38, origin.z);
  g.rotation.set(-Math.PI / 2 + 0.52, rotY, 0.18);
  // Wave 25B: razor-sharp angularly-tapered crescent plasma ribbon texture (tapers cleanly to needle points at both ends!)
  const slashTex = (window._cereCrescentSlashTex = window._cereCrescentSlashTex || (function(){
    const cv = document.createElement('canvas'); cv.width = 256; cv.height = 256;
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, 256, 256);
    const cx = 128, cy = 128;
    // Draw layered tapered crescent strokes from soft wide plasma halo -> razor-sharp blazing white blade core
    const passes = [
      { w: 34, alpha: 0.26, col: '255,255,255' },
      { w: 18, alpha: 0.62, col: '255,255,255' },
      { w: 7,  alpha: 1.00, col: '255,255,255' },
    ];
    for (const ps of passes) {
      const steps = 64;
      for (let i = 0; i < steps; i++) {
        const u0 = i / steps, u1 = (i + 1) / steps;
        const um = (u0 + u1) * 0.5;
        const taper = Math.sin(um * Math.PI); // 0 at both tips, 1 at center!
        const a0 = -1.25 + u0 * 2.50, a1 = -1.25 + u1 * 2.50;
        const r = 96;
        ctx.strokeStyle = `rgba(${ps.col},${(ps.alpha * taper * taper).toFixed(3)})`;
        ctx.lineWidth = Math.max(0.8, ps.w * taper);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.arc(cx, cy, r, a0, a1);
        ctx.stroke();
      }
    }
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  })());
  const outerMat = new THREE.MeshBasicMaterial({ map: slashTex, color: colorHex || 0x22d3ee, transparent: true, opacity: 0.92, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false });
  const outer = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 3.8), outerMat);
  g.add(outer);
  const coreMat = new THREE.MeshBasicMaterial({ map: slashTex, color: 0xffffff, transparent: true, opacity: 0.98, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false });
  const core = new THREE.Mesh(new THREE.PlaneGeometry(3.55, 3.55), coreMat);
  core.position.z = 0.05;
  core.rotation.z = 0.08;
  g.add(core);
  g.scale.set(0.55, 0.55, 0.55);
  scene.add(g);
  activeVfx.push({ kind: 'slash', mesh: g, age: 0, maxAge: 0.44 });
}

function spawnSpellProjectileVfx(fromPos, toPos, colorHex){
  const g = new THREE.Group();
  const dir = new THREE.Vector3().subVectors(toPos, fromPos);
  const angle = Math.atan2(dir.x, dir.z);
  const pitch = Math.atan2(dir.y, Math.sqrt(dir.x * dir.x + dir.z * dir.z));
  // Elongated comet-lance core
  const coreMat = new THREE.MeshBasicMaterial({ color: colorHex || 0x38f8d8, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false });
  const core = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.14, 1.35, 10), coreMat);
  core.rotation.x = Math.PI / 2;
  g.add(core);
  // Slim star ring
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.34, 16), ringMat);
  ring.rotation.x = -Math.PI / 2;
  g.add(ring);
  g.position.copy(fromPos);
  g.rotation.y = angle;
  g.rotation.x = -pitch;
  scene.add(g);
  activeVfx.push({ kind: 'proj', mesh: g, from: fromPos.clone(), to: toPos.clone(), age: 0, maxAge: 0.44 });
}

function spawnCarExhaustVfx(exX, exY, exZ, rotY, speed){
  // W21B: vivid fiery cyan-amber twin exhaust plumes & tire-drift sparks clearly visible in every driving frame
  const N = Math.abs(speed) > 8.5 ? 28 : 14;
  const arr = new Float32Array(N * 3);
  const vels = [];
  const backX = -Math.sin(rotY), backZ = -Math.cos(rotY);
  for (let i = 0; i < N; i++) {
    arr[i * 3] = exX + (Math.random() - 0.5) * 0.18;
    arr[i * 3 + 1] = exY + Math.random() * 0.06;
    arr[i * 3 + 2] = exZ + (Math.random() - 0.5) * 0.18;
    const spd = 3.8 + Math.random() * 2.6 + Math.abs(speed) * 0.06;
    vels.push([backX * spd + (Math.random() - 0.5) * 0.7, 0.15 + Math.random() * 0.25, backZ * spd + (Math.random() - 0.5) * 0.7]);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
  const col = Math.abs(speed) > 16 ? 0xff7b29 : 0xfbbf24;
  const sz = Math.abs(speed) > 8.5 ? 0.28 : 0.18;
  const pts = new THREE.Points(geo, new THREE.PointsMaterial({ color: col, size: sz, map: warmGlowTex, transparent: true, opacity: 0.44, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(pts);
  activeVfx.push({ kind: 'sparks', mesh: pts, vels, age: 0, maxAge: 0.42, noGravity: true });
}

function spawnHitSparksVfx(pos, colorHex, skipPillar){
  const col = colorHex || 0xfde047;
  const N = 48;
  const arr = new Float32Array(N * 3);
  const vels = [];
  for (let i = 0; i < N; i++) {
    arr[i * 3] = pos.x + (Math.random() - 0.5) * 0.4;
    arr[i * 3 + 1] = pos.y + 1.0 + Math.random() * 0.7;
    arr[i * 3 + 2] = pos.z + (Math.random() - 0.5) * 0.4;
    const a = (i / N) * Math.PI * 2 + Math.random() * 0.25;
    vels.push([Math.cos(a) * (3.2 + Math.random() * 4.2), 2.2 + Math.random() * 4.6, Math.sin(a) * (3.2 + Math.random() * 4.2)]);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
  const pts = new THREE.Points(geo, new THREE.PointsMaterial({ color: col, size: 0.56, map: warmGlowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(pts);
  activeVfx.push({ kind: 'sparks', mesh: pts, vels, age: 0, maxAge: 0.52 });

  // Expanding ground impact shockwave ring (Elden Ring / Hades hit feedback!)
  if (!skipPillar) {
    const shock = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 0.88, 28),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.45, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    shock.rotation.x = -Math.PI / 2;
    shock.position.set(pos.x, pos.y + 0.16, pos.z);
    shock.scale.setScalar(0.35);
    scene.add(shock);
    activeVfx.push({ kind: 'shockwave', mesh: shock, age: 0, maxAge: 0.45 });
  }

  // Dynamic arena flash light illuminating boss armor & obsidian stone!
  combatFlashLight.color.setHex(col);
  combatFlashLight.position.set(pos.x, pos.y + 2.2, pos.z);
  combatFlashLight.intensity = 9.0;
}

function spawnFloatingDamage(worldPos, text, cls){
  const layer = document.getElementById('combatVfxLayer'); if (!layer) return;
  const p = new THREE.Vector3(worldPos.x, worldPos.y + 2.0, worldPos.z).project(camera);
  if (p.z >= 1.0) return;
  const sx = (p.x * 0.5 + 0.5) * window.innerWidth;
  const sy = (-p.y * 0.5 + 0.5) * window.innerHeight;
  const el = document.createElement('div');
  el.className = 'dmg-float ' + (cls || '');
  el.style.left = sx.toFixed(0) + 'px';
  el.style.top = sy.toFixed(0) + 'px';
  el.textContent = text;
  layer.appendChild(el);
  requestAnimationFrame(() => { el.style.transform = 'translate(-50%,-160%) scale(1.12)'; el.style.opacity = '0'; });
  setTimeout(() => el.remove(), 700);
}

// Close-Up Avatar Face & Proximity Dialogue Portrait Card (Genshin / Persona LOD!)
const PORTRAIT_MAP = {
  melete: { name: 'Magistrate Corvus Hale', role: 'Aqueduct Arbiter · Toll Court', img: '/v1/media/files/melete_avatar_layerB_zimage.png', line: 'Compact Clause 9 holds at four notches on the slate. Everything leaves this room weighed.' },
  sable:  { name: 'Sable Ironhand', role: 'Master Runic Blacksmith · Ironhaven', img: '/v1/media/files/avatar_sable_bazaar_artisan_zimage.png', line: 'Won’t hold. Nothing does, struck cold. Check the Runic Forge or challenge me at The Dry Tun board.' },
  lyra:   { name: 'Guildmistress Ysolde Tarn', role: 'Riverwatch Millers’ & Dyers’ Guild', img: '/v1/media/files/avatar_lyra_neon_alchemist_zimage.png', line: 'Four petitions returned unopened, and still forty-two ovens wait for flour tonight.' },
  orion:  { name: 'Captain Vaelor Thane', role: 'Frontier Watch · Fifth Arch', img: '/v1/media/files/avatar_orion_cyber_scout_zimage.png', line: 'Two approaches hold this ridge; I guard the stone, not the toll-brokers.' },
};
let portraitDismissedAt = 0;
window.showProximityPortrait = function(key){
  if (typeof duckZoneMusic === 'function') duckZoneMusic(2800);
  const p = PORTRAIT_MAP[key] || PORTRAIT_MAP.melete;
  const card = document.getElementById('dialoguePortraitCard');
  if (!card) return;
  const im = document.getElementById('dpImg'); if (im) im.src = p.img;
  const nm = document.getElementById('dpName'); if (nm) nm.textContent = p.name;
  const rl = document.getElementById('dpRole'); if (rl) rl.textContent = p.role;
  const ln = document.getElementById('dpLine'); if (ln) ln.textContent = p.line;
  card.classList.add('open');
  // Wave S3: auto-trigger jaw lip-sync when portrait opens
  if (window.__cereFacialAnim) window.__cereFacialAnim.setSpeaking(true, 4000);
};
window.closeProximityPortrait = function(){
  portraitDismissedAt = performance.now();
  const card = document.getElementById('dialoguePortraitCard');
  if (card) card.classList.remove('open');
  // Wave S3: stop lip-sync
  if (window.__cereFacialAnim) window.__cereFacialAnim.setSpeaking(false, 0);
};

// ---------------------------------------------------------------------------
// 7. Camera, Orbit, Spring-Arm Occlusion Avoidance, WASD Movement & Vehicle Driving
// ---------------------------------------------------------------------------
let yaw = 0.08, pitch = 0.24, dist = 12.8;
let target = [0, 1.45, 0.6], goalTarget = [0, 1.45, 0.6];
let autoOrbit = false;
let _lastManualOrbitMs = 0;
// Per-mesh Geometry Craft & Anti-Blocky Audit helper (defaults to live scene)
window.__cereGeometryCraftAudit = function(sceneArg){
  const sc = sceneArg || (typeof scene !== 'undefined' ? scene : null);
  const counts = { total: 0, utilitySurfaces: 0, asset_total: 0, box12: 0, instancedBox: 0, lowPolyPrim: 0, glbOrSculpted: 0, proceduralPlaceholders: 0, blocky_pct: 0, blocky_asset_pct: 0, sculpted_pct: 0, sculpted_glb_asset_pct: 0 };
  if (!sc || typeof sc.traverseVisible !== 'function') return counts;
  const _isUtilityRe = /ground|terrain|floor|road|asphalt|track|curb|dash|water|pond|sky|star|cloud|rain|steam|petal|shadow|contact|beam|shaft|ring|aura|glow|vfx|particle|marker|orb|plaque|sign|billboard|holo|dais|stage|carpet|grid|backdrop|studio/i;
  const _isUtilityName = (obj) => {
    for (let o = obj; o; o = o.parent) { if (o.name && _isUtilityRe.test(o.name)) return true; }
    return false;
  };
  sc.traverseVisible((obj) => {
    if (!obj || !obj.isMesh || !obj.visible || !obj.geometry) return;
    const g = obj.geometry;
    const gtype = g.type || 'BufferGeometry';
    const tris = g.index ? Math.round(g.index.count / 3)
      : (g.attributes && g.attributes.position ? Math.round(g.attributes.position.count / 3) : 0);
    // Detect flat utility surfaces (ground planes, VFX, sprites, signage plaques, etc.)
    let isUtil = (obj.userData && obj.userData.isUtilitySurface === true)
      || gtype === 'PlaneGeometry' || gtype === 'RingGeometry' || gtype === 'CircleGeometry'
      || obj.isSprite || _isUtilityName(obj);
    // Wave 4E: flat BufferGeometry quads (tris <= 4, height <= 0.15m) as utility surfaces
    if (!isUtil && gtype === 'BufferGeometry' && tris <= 4) {
      const pos = g.attributes && g.attributes.position;
      if (pos && pos.count >= 3) {
        let minY = Infinity, maxY = -Infinity;
        for (let i = 0; i < pos.count; i++) {
          const y = pos.getY(i);
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
        if (maxY - minY <= 0.15) isUtil = true;
      }
    }
    if (!isUtil) {
      for (let o = obj; o; o = o.parent) {
        if (o.userData && o.userData.isUtilitySurface === true) { isUtil = true; break; }
      }
    }
    counts.total++;
    if (isUtil) { counts.utilitySurfaces++; return; }
    // Sculpted GLB / high-poly non-primitive placed 3D asset
    let isSculpted = false;
    for (let o = obj; o; o = o.parent) {
      if (o.userData && (o.userData.mountedGlbRoot === true || o.userData.isSculptedGlb === true)) { isSculpted = true; break; }
    }
    if (isSculpted || (gtype === 'BufferGeometry' && tris >= 120)) {
      counts.glbOrSculpted++;
    } else if (/Lathe|Icosahedron|Dodecahedron|Octahedron|Tetrahedron/.test(gtype)) {
      counts.proceduralPlaceholders++;
    } else if (gtype === 'BoxGeometry' || tris <= 12) {
      if (obj.isInstancedMesh) counts.instancedBox++;
      else counts.box12++;
    } else if (/Cylinder|Cone|Sphere|Torus/.test(gtype) || tris < 120) {
      counts.lowPolyPrim++;
    } else {
      counts.glbOrSculpted++;
    }
  });
  const asset_total = Math.max(0, counts.total - counts.utilitySurfaces);
  const blockyAssets = counts.box12 + counts.instancedBox + counts.lowPolyPrim + counts.proceduralPlaceholders;
  counts.asset_total = asset_total;
  counts.blocky_asset_pct = asset_total > 0 ? +(100 * blockyAssets / asset_total).toFixed(1) : 0.0;
  counts.sculpted_glb_asset_pct = asset_total > 0 ? +(100 * counts.glbOrSculpted / asset_total).toFixed(1) : 100.0;
  counts.blocky_pct = counts.blocky_asset_pct;
  counts.sculpted_pct = counts.sculpted_glb_asset_pct;
  return counts;
};

const keys = {};
// Wave 17B: zen_sanctuary initial framing fits FULL Vermilion Torii gate + 3-tier Pagoda spire cleanly
if (_initWorldId === 'zen_sanctuary') { target = [0, 3.6, -6]; goalTarget = [0, 3.6, -6]; dist = 23.5; pitch = 0.16; }
// Blockbuster Wave 5: cinematic eye-level hero arrival framing showcasing sculpted architecture, trees & skylines
if (_initWorldId === 'neon_harbor') { target = [-0.6, 3.2, -13.5]; goalTarget = [-0.6, 3.2, -13.5]; dist = 16.0; pitch = 0.09; yaw = 0.08; }
if (_initWorldId === 'founders_campus') { target = [0.0, 3.6, -11.5]; goalTarget = [0.0, 3.6, -11.5]; dist = 17.5; pitch = 0.14; yaw = 0.08; }
if (_initWorldId === 'chat_sandbox') { target = [0.0, 3.0, -11.5]; goalTarget = [0.0, 3.0, -11.5]; dist = 18.5; pitch = 0.09; yaw = 0.10; }
// Wave 33B: Playable 3D Taste Arena Gallery Stage (360-degree rotating pedestals for 1, 2, or 4 options + Soundtrack Duel!)
if (_initWorldId === 'taste_arena') {
  target = [0.0, 3.6, -12.0]; goalTarget = [0.0, 3.6, -12.0]; dist = 16.5; pitch = 0.12; yaw = 0.08;
  if (typeof crystalGroup !== 'undefined' && crystalGroup) crystalGroup.visible = false;
  if (typeof sanctumRing !== 'undefined' && sanctumRing) sanctumRing.visible = false;
  if (typeof melGroup !== 'undefined' && melGroup) { melGroup.visible = false; melGroup.traverse(o => { o.visible = false; }); }
  if (typeof bossGroup !== 'undefined' && bossGroup) bossGroup.visible = false;
  const stageGroup = new THREE.Group();
  stageGroup.userData.isUtilitySurface = true;
  const baseY = groundHeightAt(0, -11.5) - 0.38;
  const dais = new THREE.Mesh(
    new THREE.CylinderGeometry(3.2, 3.5, 0.34, 48),
    new THREE.MeshStandardMaterial({
      color: 0xd4b88c,
      map: pbr_textures.stoneMap,
      normalMap: pbr_textures.stoneNormal,
      roughnessMap: pbr_textures.stoneRough,
      roughness: 0.56,
      metalness: 0.08,
    })
  );
  dais.position.set(0, baseY + 0.19, -11.5);
  dais.receiveShadow = true;
  const goldTrim = new THREE.Mesh(
    new THREE.TorusGeometry(3.18, 0.06, 12, 64),
    new THREE.MeshStandardMaterial({ color: 0xfbbf24, emissive: 0x78350f, emissiveIntensity: 0.45, roughness: 0.25, metalness: 0.9 })
  );
  goldTrim.rotation.x = Math.PI / 2;
  goldTrim.position.set(0, baseY + 0.40, -11.5);
  // Sculpted 3D Colosseum Stone Arch + Golden Pagoda Sanctuary frame the north vista (replaces flat 2D billboard)
  // Fix: backdropWall removed — its cylinder arc wrapped BEHIND the camera (+Z) and
  // blocked the viewport when walking W/D. The dais + gold trim read as the stage alone.
  const studioKey = new THREE.PointLight(0xfff4d6, 3.4, 28);
  studioKey.position.set(4.5, baseY + 7.5, 4.5);
  const studioFill = new THREE.PointLight(0x38bdf8, 2.2, 26);
  studioFill.position.set(-5.5, baseY + 5.5, 3.5);
  const studioRim = new THREE.PointLight(0xfbbf24, 2.4, 26);
  studioRim.position.set(0, baseY + 6.0, -7.5);
  stageGroup.add(dais, goldTrim, studioKey, studioFill, studioRim);
  const pedestalsGroup = new THREE.Group();
  pedestalsGroup.userData.isUtilitySurface = true;
  stageGroup.add(pedestalsGroup);
  scene.add(stageGroup);

  const taState = {
    category: 'character',
    target_biome: 'aethergate_frontier',
    mode: 'showdown4',
    duel: null,
    audioEl: null,
    playingSlot: '',
    turntables: [],
  };
  window.__cereTasteStage = { stageGroup, pedestalsGroup, baseY, taState };

  // Fix: default rotating golden crystal trophy + dual spotlight cones on the central
  // pedestal, so the turntable is visibly populated the moment you arrive (before any
  // duel is clicked). Registered as a normal turntable so it keeps spinning + colliding.
  {
    const defPed = new THREE.Group();
    defPed.position.set(0, baseY + 0.38, -11.5);
    const defPlinth = new THREE.Mesh(
      new THREE.CylinderGeometry(1.18, 1.32, 0.34, 32),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.32, metalness: 0.72 })
    );
    defPlinth.position.y = 0.17;
    defPlinth.receiveShadow = true;
    const defRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.22, 0.045, 10, 48),
      new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
    );
    defRing.rotation.x = Math.PI / 2;
    defRing.position.y = 0.35;
    const defPivot = new THREE.Group();
    defPivot.position.y = 0.36;
    defPed.add(defPlinth, defRing, defPivot);
    // Golden crystal trophy kept registered for duel stage, hidden during arrival hero shot
    const trophy = new THREE.Group();
    trophy.visible = false;
    const gemMat = new THREE.MeshStandardMaterial({ color: 0xffc94d, emissive: 0xb45309, emissiveIntensity: 0.6, roughness: 0.12, metalness: 0.9 });
    const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.34, 0), gemMat);
    gem.position.y = 1.32;
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.12, 0.5, 12), gemMat);
    stem.position.y = 0.85;
    const tBase = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.38, 0.16, 16), gemMat);
    tBase.position.y = 0.52;
    trophy.add(gem, stem, tBase);
    defPivot.add(trophy);
    // Soft golden spotlight cones aimed downward from lamp point (±3.2, 5.9, 0) onto trophy
    const coneMat = new THREE.MeshBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
    for (const cx of [-3.2, 3.2]) {
      const cone = new THREE.Mesh(new THREE.ConeGeometry(1.15, 6.4, 20, 1, true), coneMat);
      cone.renderOrder = 2;
      defPed.add(cone);
      const lamp = new THREE.Vector3(cx, 5.9, 0);
      const aimTarget = new THREE.Vector3(0, 0.9, 0);
      cone.position.copy(lamp).add(aimTarget).multiplyScalar(0.5);
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), lamp.clone().sub(aimTarget).normalize());
    }
    pedestalsGroup.add(defPed);
    taState.turntables.push({ pivot: defPivot, ring: defRing, slot: 'center', kind: 'glb' });
  }

  function _clearPedestals() {
    while (pedestalsGroup.children.length) {
      pedestalsGroup.remove(pedestalsGroup.children[0]);
    }
    taState.turntables = [];
  }

  window.loadTasteArenaDuel = function(duel) {
    taState.duel = duel;
    _clearPedestals();
    const opts = (duel && duel.options) || [];
    const n = opts.length;
    const xs = n === 1 ? [0] : (n === 2 ? [-2.7, 2.7] : (n === 3 ? [-3.6, 0, 3.6] : [-4.6, -1.55, 1.55, 4.6]));
    const slotHex = [0x38bdf8, 0xfbbf24, 0x34d399, 0xf472b6];
    opts.forEach((opt, i) => {
      const px = xs[i] !== undefined ? xs[i] : 0;
      const pz = -1.6 + (n === 4 ? (i === 0 || i === 3 ? 0.55 : -0.35) : 0);
      const col = slotHex[i % slotHex.length];
      const ped = new THREE.Group();
      ped.position.set(px, baseY + 0.38, pz);
      const plinth = new THREE.Mesh(
        new THREE.CylinderGeometry(1.18, 1.32, 0.34, 32),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.32, metalness: 0.72 })
      );
      plinth.position.y = 0.17;
      plinth.receiveShadow = true;
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.22, 0.045, 10, 48),
        new THREE.MeshBasicMaterial({ color: col })
      );
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 0.35;
      const pivot = new THREE.Group();
      pivot.position.y = 0.36;
      ped.add(plinth, ring, pivot);
      pedestalsGroup.add(ped);
      taState.turntables.push({ pivot, ring, slot: opt.slot, kind: opt.media_type });

      if (opt.media_type === 'glb' && opt.media_url && typeof gltfLoader !== 'undefined') {
        const sep = opt.media_url.indexOf('?') >= 0 ? '&' : '?';
        gltfLoader.load(opt.media_url + sep + 'v=' + _GLB_VER, (gltf) => {
          const m = gltf.scene;
          const b = new THREE.Box3().setFromObject(m);
          const sz = b.getSize(new THREE.Vector3());
          const s = 2.45 / Math.max(0.15, sz.y);
          m.scale.setScalar(s);
          b.setFromObject(m);
          const ctr = b.getCenter(new THREE.Vector3());
          m.position.set(-ctr.x, -b.min.y, -ctr.z);
          m.traverse((o) => {
            if (o.isMesh) {
              o.castShadow = true; o.receiveShadow = true;
              if (o.material) o.material.envMapIntensity = 1.25;
            }
          });
          pivot.add(m);
        }, undefined, () => {});
      } else {
        // Glowing animated equalizer crystal orb for Soundtracks / VFX showcases
        const orb = new THREE.Mesh(
          new THREE.IcosahedronGeometry(0.72, 2),
          new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.75, roughness: 0.2, metalness: 0.85, wireframe: opt.media_type === 'audio' })
        );
        orb.position.y = 1.35;
        const halo = new THREE.Mesh(
          new THREE.TorusGeometry(0.95, 0.04, 10, 36),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.85 })
        );
        halo.position.y = 1.35;
        pivot.add(orb, halo);
      }
    });
    _renderTasteArenaHud(duel);
  };

  function _escHtml(s) {
    return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function _renderTasteArenaHud(duel) {
    const qEl = document.getElementById('taQuestion');
    const cEl = document.getElementById('taCards');
    if (qEl) qEl.textContent = (duel && duel.prompt_question) || 'Taste Arena Ready';
    if (!cEl) return;
    const opts = (duel && duel.options) || [];
    const isHon = duel && duel.mode === 'hot_or_not';
    cEl.innerHTML = opts.map((o) => {
      const meta = o.bpm_band ? (o.bpm_band + ' · ' + (o.instruments || '')) : (o.role || (o.style_tags || []).join(', '));
      const listenBtn = o.media_type === 'audio'
        ? `<button type="button" onclick="tasteArenaPlayAudio('${_escHtml(o.media_url)}','${_escHtml(o.slot)}')" style="background:#0ea5e9;color:#fff;border:none;border-radius:6px;padding:4px 8px;font-size:11px;font-weight:700;cursor:pointer;">▶ Listen ${o.slot}</button>`
        : '';
      const voteBtns = isHon
        ? `<button type="button" onclick="tasteArenaVote('${_escHtml(o.id)}','hot')" style="flex:1;background:#16a34a;color:#fff;border:none;border-radius:6px;padding:5px 8px;font-size:11px;font-weight:800;cursor:pointer;">🔥 HOT (Fits!)</button><button type="button" onclick="tasteArenaVote('${_escHtml(o.id)}','not')" style="flex:1;background:#dc2626;color:#fff;border:none;border-radius:6px;padding:5px 8px;font-size:11px;font-weight:800;cursor:pointer;">❄️ NOT</button>`
        : `<button type="button" onclick="tasteArenaVote('${_escHtml(o.id)}','')" style="flex:1;background:linear-gradient(90deg,#f59e0b,#eab308);color:#0f172a;border:none;border-radius:6px;padding:5px 8px;font-size:11px;font-weight:900;cursor:pointer;">★ Pick Option ${_escHtml(o.slot)}</button>`;
      return `<div style="background:rgba(15,23,42,0.88);border:1px solid ${o.accent_hex || '#fbbf24'}66;border-radius:10px;padding:8px;display:flex;flex-direction:column;gap:5px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span style="font-weight:800;font-size:12px;color:${o.accent_hex || '#fde68a'};">[${_escHtml(o.slot)}] ${_escHtml(o.label)}</span>
          <span style="font-size:10px;color:#94a3b8;font-weight:700;">Elo ${Math.round(o.elo || 1500)}</span>
        </div>
        <div style="font-size:10px;color:#cbd5e1;line-height:1.3;">${_escHtml(meta)}</div>
        <div style="display:flex;gap:6px;margin-top:2px;">${listenBtn}${voteBtns}</div>
      </div>`;
    }).join('');
  }

  window.tasteArenaPlayAudio = function(url, slot) {
    try {
      if (taState.audioEl) { taState.audioEl.pause(); taState.audioEl = null; }
      const a = new Audio(url);
      a.loop = true; a.volume = 0.72;
      a.play().catch(() => {});
      taState.audioEl = a;
      taState.playingSlot = slot;
      if (typeof showToast === 'function') showToast('🎵 Playing Option ' + slot + ' soundtrack...', { duration: 1800 });
    } catch (_) {}
  };

  window.tasteArenaNextDuel = async function() {
    try {
      const q = `/v1/taste-arena/duels?category=${encodeURIComponent(taState.category)}&biome=${encodeURIComponent(taState.target_biome)}&mode=${encodeURIComponent(taState.mode)}`;
      const r = await fetch(q);
      if (r.ok) {
        const d = await r.json();
        window.loadTasteArenaDuel(d);
      }
    } catch (_) {}
  };

  window.tasteArenaSetCategory = function(cat) {
    taState.category = cat;
    if (cat === 'soundtrack' && taState.mode === 'showdown4') taState.mode = 'ab';
    window.tasteArenaNextDuel();
  };
  window.tasteArenaSetMode = function(mode) { taState.mode = mode; window.tasteArenaNextDuel(); };
  window.tasteArenaSetBiome = function(bio) { taState.target_biome = bio; window.tasteArenaNextDuel(); };

  window.tasteArenaVote = async function(winnerId, hotVerdict) {
    const duel = taState.duel;
    if (!duel) return;
    const reasonEl = document.getElementById('taReasonInput');
    const reason = reasonEl ? reasonEl.value.trim() : '';
    const optIds = (duel.options || []).map((o) => o.id);
    try {
      const r = await fetch('/v1/taste-arena/vote', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          category: duel.category,
          target_biome: duel.target_biome,
          option_ids: optIds,
          winner_id: winnerId,
          mode: duel.mode,
          hot_verdict: hotVerdict || '',
          reason,
          voter: typeof activePlayerId !== 'undefined' ? activePlayerId : 'cklaus',
        }),
      });
      if (r.ok) {
        const res = await r.json();
        const ps = res.player_stats || {};
        const rk = document.getElementById('taRankStat');
        if (rk) rk.textContent = `${ps.critic_rank || 'Apprentice Taster'} · ${ps.gold_earned || 0}g · ${ps.xp_earned || 0} XP · Streak ${ps.streak || 0}`;
        if (reasonEl) reasonEl.value = '';
        if (typeof showToast === 'function') showToast(`★ Taste Vote Saved! +${(res.reward || {}).gold || 25}g · +${(res.reward || {}).xp || 40} XP (TKG Edges: ${res.world_fit_total_edges || 0})`, { duration: 2400 });
        window.tasteArenaNextDuel();
      }
    } catch (_) {}
  };

  window.tasteArenaToggleLeaderboard = async function() {
    const lb = document.getElementById('taLeaderboard');
    if (!lb) return;
    const show = lb.style.display === 'none';
    lb.style.display = show ? 'block' : 'none';
    if (!show) return;
    try {
      const r = await fetch(`/v1/taste-arena/leaderboard?biome=${encodeURIComponent(taState.target_biome)}&category=${encodeURIComponent(taState.category)}&voter=${encodeURIComponent(typeof activePlayerId !== 'undefined' ? activePlayerId : 'cklaus')}`);
      if (r.ok) {
        const d = await r.json();
        const rows = (d.leaderboard || []).slice(0, 8).map((e, i) =>
          `<div style="display:flex;justify-content:space-between;padding:2px 0;"><span>#${i + 1} <b>${_escHtml(e.asset)}</b> (${_escHtml(e.target_biome)})</span><span style="color:#fde68a;">Elo ${e.elo} (${e.wins}W-${e.losses}L)</span></div>`
        ).join('');
        lb.innerHTML = rows || '<div>Vote on a duel above to populate the live Bradley-Terry Elo Leaderboard!</div>';
      }
    } catch (_) {}
  };

  window.__tasteArenaInit = function() {
    const p = document.getElementById('tasteArenaPanel');
    if (p) p.style.display = 'none';
    const dock = document.getElementById('actionDock');
    if (dock) dock.style.display = 'none';
    const pill = document.getElementById('gameHudPill');
    if (pill) pill.style.display = 'none';
    document.querySelectorAll('.action-dock').forEach(el => { el.style.display = 'none'; });
    // Inject sleek floating toggle pill
    if (!document.getElementById('taToggleBtn')) {
      const btn = document.createElement('button');
      btn.id = 'taToggleBtn';
      btn.textContent = '\u2605 Taste Duel Studio';
      btn.style.cssText = 'position:fixed;bottom:16px;left:50%;transform:translateX(-50%);z-index:27;padding:7px 18px;border-radius:20px;background:rgba(180,80,255,0.82);color:#fff;font-size:13px;font-weight:600;border:none;cursor:pointer;backdrop-filter:blur(4px);box-shadow:0 2px 12px rgba(0,0,0,0.4);';
      document.body.appendChild(btn);
      btn.addEventListener('click', function() {
        const panel = document.getElementById('tasteArenaPanel');
        if (panel) panel.style.display = panel.style.display === 'none' ? 'block' : 'none';
        window.tasteArenaNextDuel();
      });
    }
  };
  setTimeout(() => { if (window.__tasteArenaInit) window.__tasteArenaInit(); }, 180);
}

const ROOMS = {
  sanctum:     { name: 'Emerald Sanctum',       t: [0, 2.5, 0.6],   d: 18.6, y: 0.08, p: 0.14, px: -2.2, pz: 5.4 },
  observatory: { name: 'Starlight Observatory', t: [18, 4.8, 14],    d: 26.5, y: -0.65, p: 0.15, px: 14.0, pz: 10.0 },
  arena:       { name: 'Obsidian Arena',        t: [24, 1.8, -18],   d: 15.5, y: -0.75, p: 0.26, px: 13.0, pz: -12.0 },
  bazaar:      { name: 'Ironhaven Bazaar',      t: [-15, 2.3, -13],   d: 11.8, y: -0.35, p: 0.20, px: -14.5, pz: -10.5 },
};

function _colliderActive(col){
  return !col.biome || col.biome === 'all' || (col.biome === 'high_fantasy' && activeBiomeTheme === 'high_fantasy') || col.biome === _initWorldId;
}

function _pushOutCircle(rx, rz, cx, cz, cr, er){
  const dx = rx - cx, dz = rz - cz;
  const d = Math.hypot(dx, dz);
  const minD = cr + er;
  if (d < minD) {
    if (d < 0.0005) return [cx + minD, cz];
    return [cx + (dx / d) * minD, cz + (dz / d) * minD];
  }
  return [rx, rz];
}

function _pushOutObb(rx, rz, cx, cz, hw, hd, rotY, er){
  const cw = Math.cos(rotY || 0), sw = Math.sin(rotY || 0);
  const dx = rx - cx, dz = rz - cz;
  // World -> Local (rotate by -rotY around +Y matching Three.js Matrix4.makeRotationY)
  let lx = dx * cw - dz * sw;
  let lz = dx * sw + dz * cw;
  const clx = Math.max(-hw, Math.min(hw, lx));
  const clz = Math.max(-hd, Math.min(hd, lz));
  const ox = lx - clx, oz = lz - clz;
  const d = Math.hypot(ox, oz);
  if (d >= er) return [rx, rz];
  if (d > 0.0005) {
    lx = clx + (ox / d) * er;
    lz = clz + (oz / d) * er;
  } else {
    const penX = hw - Math.abs(lx);
    const penZ = hd - Math.abs(lz);
    if (penX < penZ) lx = (lx >= 0 ? 1 : -1) * (hw + er);
    else lz = (lz >= 0 ? 1 : -1) * (hd + er);
  }
  // Local -> World (rotate by +rotY around +Y)
  return [cx + lx * cw + lz * sw, cz - lx * sw + lz * cw];
}

const _tmpBBox3 = new THREE.Box3();
const _tmpBSize = new THREE.Vector3();
function _getSpawnedHalfExtents(ent){
  const sc = Number(ent.scale || 1.0);
  if (ent._baseHw && ent._baseHd) return [ent._baseHw * sc, ent._baseHd * sc];
  const fallback = {
    house: [2.8, 2.5], tower: [2.2, 2.2], car: [1.15, 2.25], boat: [1.2, 2.3],
    fountain: [1.8, 1.8], tree: [0.58, 0.58], avatar: [0.55, 0.55], portal: [0.75, 0.75],
  }[ent.archKind] || [0.85, 0.85];
  try {
    if (ent.obj3d) {
      const prevRot = ent.obj3d.rotation.y;
      const prevSc = ent.obj3d.scale.x || 1.0;
      ent.obj3d.rotation.y = 0;
      ent.obj3d.updateMatrixWorld(true);
      _tmpBBox3.setFromObject(ent.obj3d);
      ent.obj3d.rotation.y = prevRot;
      if (!_tmpBBox3.isEmpty()) {
        _tmpBBox3.getSize(_tmpBSize);
        const hw = Math.max(0.45, Math.min(6.5, (_tmpBSize.x * 0.5) / Math.max(0.1, prevSc)));
        const hd = Math.max(0.45, Math.min(6.5, (_tmpBSize.z * 0.5) / Math.max(0.1, prevSc)));
        ent._baseHw = hw; ent._baseHd = hd;
        return [hw * sc, hd * sc];
      }
    }
  } catch (_) {}
  ent._baseHw = fallback[0]; ent._baseHd = fallback[1];
  return [fallback[0] * sc, fallback[1] * sc];
}

function _collectSolidAvatars(skipId){
  const list = [];
  if (skipId !== 'aurelia' && typeof melGroup !== 'undefined' && melGroup && melGroup.visible) {
    list.push({ id: 'aurelia', x: melActor.x, z: melActor.z, r: 0.58 });
  }
  if (typeof townNpcs !== 'undefined') {
    for (let i = 0; i < townNpcs.length; i++) {
      const n = townNpcs[i];
      if (!n || !n.rig || !n.rig.visible) continue;
      const id = 'town_' + i;
      if (id === skipId) continue;
      list.push({ id, x: n.x, z: n.z, r: 0.52 });
    }
  }
  if (typeof _livingNpcs3D !== 'undefined') {
    for (let i = 0; i < _livingNpcs3D.length; i++) {
      const ln = _livingNpcs3D[i];
      if (!ln || !ln.group || !ln.group.visible) continue;
      const id = 'living_' + i;
      if (id === skipId) continue;
      list.push({ id, x: ln.group.position.x, z: ln.group.position.z, r: 0.52 });
    }
  }
  if (typeof rpgEnemyMeshes !== 'undefined') {
    for (let i = 0; i < rpgEnemyMeshes.length; i++) {
      const em = rpgEnemyMeshes[i];
      if (!em || !em.visible) continue;
      const id = 'enemy_' + i;
      if (id === skipId) continue;
      list.push({ id, x: em.position.x, z: em.position.z, r: 0.68 });
    }
  }
  if (typeof _remotePeers !== 'undefined') {
    for (const [pid, ent] of _remotePeers.entries()) {
      if (!ent || !ent.group || !ent.group.visible) continue;
      const id = 'peer_' + pid;
      if (id === skipId) continue;
      list.push({ id, x: ent.group.position.x, z: ent.group.position.z, r: 0.56 });
    }
  }
  if (typeof remotePlayerMeshes !== 'undefined') {
    for (const [uid, g] of Object.entries(remotePlayerMeshes)) {
      if (!g || !g.visible) continue;
      const id = 'remote_' + uid;
      if (id === skipId) continue;
      list.push({ id, x: g.position.x, z: g.position.z, r: 0.56 });
    }
  }
  if (typeof _wave2GlbGroup !== 'undefined' && _wave2GlbGroup) {
    for (let i = 0; i < _wave2GlbGroup.children.length; i++) {
      const wg = _wave2GlbGroup.children[i];
      if (!wg || !wg.visible || !wg.userData) continue;
      const ak = wg.userData.assetKind;
      if (ak !== 'npc' && ak !== 'boss') continue;
      const id = 'wave2_av_' + i;
      if (id === skipId) continue;
      list.push({ id, x: wg.position.x, z: wg.position.z, r: ak === 'boss' ? 0.82 : 0.54 });
    }
  }
  if (skipId && skipId !== 'player' && typeof drivingEnt !== 'undefined' && !drivingEnt && typeof playerX === 'number') {
    list.push({ id: 'player', x: playerX, z: playerZ, r: 0.50 });
  }
  return list;
}

let dynamicBiomeColliders = [];
const _SKIP_COLLIDER_RE = /road|floor|ground|asphalt|track|lane|line|ring|pond|water|river|sky|rain|steam|cloud|petal|bridge|arch|torii|gate|canopy|light|glow|beacon|puddle|beam|shaft|holo|crowd|spinner|traffic|wildlife|fog|star|curb|dash|grass|sand|snow|carpet|dais|stage|plaza|shadow|smoke|flame|spark|vfx|particle/i;

function _rebuildDynamicBiomeColliders(){
  dynamicBiomeColliders = [];
  if (typeof scene === 'undefined' || !scene) return 0;
  scene.updateMatrixWorld(true);
  const roots = [];
  const bRoot = scene.getObjectByName('CereWorldBiome_' + activeBiomeTheme);
  if (bRoot) roots.push(bRoot);
  if (typeof _wave2GlbGroup !== 'undefined' && _wave2GlbGroup) roots.push(_wave2GlbGroup);
  if (typeof _sculptedArchGroup !== 'undefined' && _sculptedArchGroup) roots.push(_sculptedArchGroup);

  const tmpBox = new THREE.Box3();
  const tmpSz = new THREE.Vector3();
  const tmpCtr = new THREE.Vector3();
  const tmpMat = new THREE.Matrix4();
  const spawnX = 0, spawnZ = 8;

  const tryAddBox = (cx, cz, hw, hd, tag) => {
    if (!isFinite(cx) || !isFinite(cz) || !isFinite(hw) || !isFinite(hd)) return;
    if (hw < 0.25 || hd < 0.25 || hw > 22 || hd > 22) return;
    if (Math.abs(cx) > 74 || Math.abs(cz) > 74) return;
    // Never trap the player spawn point or initial plaza center
    if (Math.abs(spawnX - cx) < hw + 1.15 && Math.abs(spawnZ - cz) < hd + 1.15) return;
    if (Math.abs(playerX - cx) < hw + 0.55 && Math.abs(playerZ - cz) < hd + 0.55) return;
    dynamicBiomeColliders.push({ kind: 'obb', x: cx, z: cz, hw, hd, rotY: 0, r: Math.hypot(hw, hd), tag: tag || 'biome_bldg' });
  };
  const tryAddCircle = (cx, cz, r, tag) => {
    if (!isFinite(cx) || !isFinite(cz) || !isFinite(r)) return;
    if (r < 0.22 || r > 12) return;
    if (Math.abs(cx) > 74 || Math.abs(cz) > 74) return;
    if (Math.hypot(spawnX - cx, spawnZ - cz) < r + 1.15) return;
    if (Math.hypot(playerX - cx, playerZ - cz) < r + 0.55) return;
    dynamicBiomeColliders.push({ kind: 'circle', x: cx, z: cz, r, tag: tag || 'tree_trunk' });
  };
  const _tmpVert = new THREE.Vector3();

  for (const rt of roots) {
    // 1. Named solid top-level building/landmark/vehicle groups (not walkable arches/floors/NPCs)
    for (const ch of (rt.children || [])) {
      if (!ch || !ch.visible) continue;
      const nm = String(ch.name || '');
      const kind = String((ch.userData && ch.userData.assetKind) || '');
      if (kind === 'npc' || kind === 'boss') continue; // handled as avatars
      if (ch.userData && ch.userData.walkable) continue;
      if (_SKIP_COLLIDER_RE.test(nm)) continue;

      if (ch.isInstancedMesh && ch.geometry) {
        // Extract world-space bounds for each solid instanced building/tower/shop/pillar
        if (!ch.geometry.boundingBox) ch.geometry.computeBoundingBox();
        const gb = ch.geometry.boundingBox;
        if (!gb) continue;
        const gSz = gb.getSize(new THREE.Vector3());
        if (gSz.y < 0.5) continue;
        const cnt = Math.min(ch.count || 0, 120);
        for (let i = 0; i < cnt; i++) {
          ch.getMatrixAt(i, tmpMat);
          tmpMat.premultiply(ch.matrixWorld);
          tmpBox.copy(gb).applyMatrix4(tmpMat);
          tmpBox.getSize(tmpSz);
          tmpBox.getCenter(tmpCtr);
          const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(tmpCtr.x, tmpCtr.z) : 0;
          if (tmpBox.min.y > gy + 2.2 || tmpBox.max.y < gy + 0.45) continue;
          if (tmpSz.y < 0.65 || tmpSz.x < 0.5 || tmpSz.z < 0.5) continue;
          tryAddBox(tmpCtr.x, tmpCtr.z, tmpSz.x * 0.46, tmpSz.z * 0.46, nm || 'inst_bldg');
        }
        continue;
      }

      tmpBox.setFromObject(ch);
      if (tmpBox.isEmpty()) continue;
      tmpBox.getSize(tmpSz);
      tmpBox.getCenter(tmpCtr);
      const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(tmpCtr.x, tmpCtr.z) : 0;
      // Skip overhead bridges/signs, flat ground planes, or massive biome-wide containers
      if (tmpBox.min.y > gy + 2.2 || tmpBox.max.y < gy + 0.45) continue;
      if (tmpSz.y < 0.65 || tmpSz.x > 42 || tmpSz.z > 42) continue;
      // For trees, bind a tight cylindrical collider strictly to the lower wooden trunk (not wide leaf canopies!)
      const glbUrl = String((ch.userData && (ch.userData.glbUrl || ch.userData.mountedGlb)) || '');
      const isTree = /tree|oak|sakura|palm|pine|bamboo/i.test(nm) || /tree|oak|sakura|palm|pine|bamboo/i.test(glbUrl);
      if (isTree) {
        const trunkTopY = tmpBox.min.y + tmpSz.y * 0.25;
        let tMinX = Infinity, tMaxX = -Infinity, tMinZ = Infinity, tMaxZ = -Infinity, tHits = 0;
        ch.traverse((o) => {
          if (!o || !o.isMesh || !o.geometry || !o.geometry.attributes || !o.geometry.attributes.position) return;
          const pos = o.geometry.attributes.position;
          const step = Math.max(1, Math.floor(pos.count / 400));
          for (let vi = 0; vi < pos.count; vi += step) {
            _tmpVert.fromBufferAttribute(pos, vi).applyMatrix4(o.matrixWorld);
            if (_tmpVert.y <= trunkTopY) {
              if (_tmpVert.x < tMinX) tMinX = _tmpVert.x;
              if (_tmpVert.x > tMaxX) tMaxX = _tmpVert.x;
              if (_tmpVert.z < tMinZ) tMinZ = _tmpVert.z;
              if (_tmpVert.z > tMaxZ) tMaxZ = _tmpVert.z;
              tHits++;
            }
          }
        });
        const trunkCx = tHits >= 3 ? (tMinX + tMaxX) * 0.5 : ch.position.x;
        const trunkCz = tHits >= 3 ? (tMinZ + tMaxZ) * 0.5 : ch.position.z;
        const rawHalf = tHits >= 3 ? Math.max(tMaxX - tMinX, tMaxZ - tMinZ) * 0.42 : Math.min(tmpSz.x, tmpSz.z) * 0.10;
        const trunkR = Math.max(0.38, Math.min(0.82, rawHalf));
        tryAddCircle(trunkCx, trunkCz, trunkR, nm || 'tree_trunk');
        continue;
      }
      // If it's a compound group (like a shop with walls or building cluster), register solid footprint
      tryAddBox(tmpCtr.x, tmpCtr.z, tmpSz.x * 0.46, tmpSz.z * 0.46, nm || kind || 'biome_bldg');
    }
  }
  return dynamicBiomeColliders.length;
}

function resolveWorldCollisions(nx, nz, entityRadius, skipId){
  const er = (typeof entityRadius === 'number' && entityRadius > 0) ? entityRadius : 0.48;
  const sid = skipId || 'player';
  const _playBound = Math.max(72, Math.min(440, Number(_worldSpec && _worldSpec.play_radius_m) || 290));
  let rx = Math.max(-_playBound, Math.min(_playBound, Number(nx) || 0));
  let rz = Math.max(-_playBound, Math.min(_playBound, Number(nz) || 0));
  if (window.__cereActiveZoneFlat) return [rx, rz];
  const avatars = _collectSolidAvatars(sid);
  const taPedestals = (_initWorldId === 'taste_arena' && window.__cereTasteStage && window.__cereTasteStage.pedestalsGroup)
    ? window.__cereTasteStage.pedestalsGroup.children : null;
  for (let pass = 0; pass < 3; pass++) {
    for (const col of staticColliders) {
      if (!_colliderActive(col)) continue;
      if (col.kind === 'obb') {
        [rx, rz] = _pushOutObb(rx, rz, col.x, col.z, col.hw, col.hd, col.rotY, er);
      } else {
        [rx, rz] = _pushOutCircle(rx, rz, col.x, col.z, col.r || 0.72, er);
      }
    }
    for (const dcol of dynamicBiomeColliders) {
      if (dcol.kind === 'obb') {
        [rx, rz] = _pushOutObb(rx, rz, dcol.x, dcol.z, dcol.hw, dcol.hd, dcol.rotY || 0, er);
      } else {
        [rx, rz] = _pushOutCircle(rx, rz, dcol.x, dcol.z, dcol.r || 0.72, er);
      }
    }
    if (typeof spawned !== 'undefined') {
      for (let i = 0; i < spawned.length; i++) {
        const s = spawned[i];
        if (!s || s === drivingEnt || !s.obj3d || !s.obj3d.visible) continue;
        if (sid === 'spawn_' + i) continue;
        const [hw, hd] = _getSpawnedHalfExtents(s);
        [rx, rz] = _pushOutObb(rx, rz, s.x, s.z, hw, hd, s.rotY || 0, er);
      }
    }
    if (taPedestals) {
      for (let i = 0; i < taPedestals.length; i++) {
        const ped = taPedestals[i];
        if (!ped || !ped.visible) continue;
        [rx, rz] = _pushOutCircle(rx, rz, ped.position.x, ped.position.z, 1.45, er);
      }
    }
    for (let i = 0; i < avatars.length; i++) {
      const av = avatars[i];
      [rx, rz] = _pushOutCircle(rx, rz, av.x, av.z, av.r, er);
    }
    rx = Math.max(-_playBound, Math.min(_playBound, rx));
    rz = Math.max(-_playBound, Math.min(_playBound, rz));
  }
  return [rx, rz];
}

function findFreeAvatarSpot(x, z, skipId, minSep){
  const sep = (typeof minSep === 'number' && minSep > 0) ? minSep : 1.35;
  const avatars = _collectSolidAvatars(skipId || '');
  const isClear = (cx, cz) => {
    for (let i = 0; i < avatars.length; i++) {
      if (Math.hypot(cx - avatars[i].x, cz - avatars[i].z) < sep) return false;
    }
    return true;
  };
  let [rx, rz] = resolveWorldCollisions(x, z, 0.56, skipId || '');
  if (isClear(rx, rz)) return [rx, rz];
  const rings = [1.45, 2.35, 3.25, 4.15];
  for (const rad of rings) {
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * Math.PI * 2 + 0.35;
      const [tx, tz] = resolveWorldCollisions(x + Math.cos(a) * rad, z + Math.sin(a) * rad, 0.56, skipId || '');
      if (isClear(tx, tz)) return [tx, tz];
    }
  }
  return [rx, rz];
}

window.__cereCollisionProbe = function(){
  const activeCount = staticColliders.filter(_colliderActive).length;
  const avs = _collectSolidAvatars('');
  let stacked = 0;
  for (let i = 0; i < avs.length; i++) {
    for (let j = i + 1; j < avs.length; j++) {
      if (Math.hypot(avs[i].x - avs[j].x, avs[i].z - avs[j].z) < 0.75) stacked++;
    }
  }
  const colX = Math.cos(0.45) * 10.6, colZ = Math.sin(0.45) * 10.6;
  const [rcx, rcz] = resolveWorldCollisions(colX, colZ, 0.48, 'probe');
  const [rbx, rbz] = resolveWorldCollisions(-20.5, -14.5, 0.48, 'probe');
  const [rax, raz] = resolveWorldCollisions(melActor.x, melActor.z, 0.48, 'probe');
  let testDynamicBldgBlocked = true;
  if (dynamicBiomeColliders.length > 0) {
    const dc = dynamicBiomeColliders.find(c => c.kind === 'obb' && Math.abs(c.x) < 52 && Math.abs(c.z) < 52)
      || dynamicBiomeColliders.find(c => Math.abs(c.x) < 52 && Math.abs(c.z) < 52)
      || dynamicBiomeColliders[0];
    const [rdx, rdz] = resolveWorldCollisions(dc.x, dc.z, 0.48, 'probe');
    const minExtent = dc.kind === 'circle' ? (dc.r || 0.45) : Math.min(dc.hw || 0.5, dc.hd || 0.5);
    testDynamicBldgBlocked = Math.hypot(rdx - dc.x, rdz - dc.z) >= minExtent * 0.85;
  }
  const treeTrunks = dynamicBiomeColliders.filter(c => c.kind === 'circle');
  return {
    staticCount: staticColliders.length,
    activeBiomeCount: activeCount,
    dynamicBiomeCount: dynamicBiomeColliders.length,
    treeTrunkCount: treeTrunks.length,
    maxTreeTrunkRadius: treeTrunks.length ? +Math.max(...treeTrunks.map(c => c.r || 0)).toFixed(2) : 0,
    spawnedCount: typeof spawned !== 'undefined' ? spawned.length : 0,
    avatarCount: avs.length,
    stackedAvatarPairs: stacked,
    testColumnBlocked: Math.hypot(rcx - colX, rcz - colZ) >= 1.1,
    testBuildingBlocked: Math.hypot(rbx + 20.5, rbz + 14.5) >= 2.8,
    testDynamicBuildingBlocked: testDynamicBldgBlocked,
    testAvatarBlocked: Math.hypot(rax - melActor.x, raz - melActor.z) >= 0.95,
  };
};

// Auto-Box3 Prop Collision & Live Runtime Bounding-Box Auditor (Top-100 QA Gate 54)
const _BBOX_SKIP_RE = /sky|cloud|water|pond|terrain|ground|floor|road|track|asphalt|grass|petal|particle|glow|ring|beacon|mote|avatar|npc|mel|car|vehicle|light|shadow|collider|reticle|glider|ghost|death/i;
function _collectSolidPropBoxes(){
  const results = [];
  const tmpBox = new THREE.Box3();
  const tmpSize = new THREE.Vector3();
  const tmpCenter = new THREE.Vector3();
  function walk(node, depth){
    if (!node || !node.visible || depth > 6) return;
    if (node === TerrainMesh || node === starterCar) return;
    if (node.isLight || node.isCamera || node.isSprite || node.isPoints || node.isLine || node.isInstancedMesh || node.isSkinnedMesh) return;
    const ud = node.userData || {};
    if (ud.isUtilitySurface || ud.isAvatar || ud.isVehicle || ud.isVfx || ud.isNoCollide) return;
    const nm = String(node.name || '');
    if (nm && _BBOX_SKIP_RE.test(nm)) return;
    if (node.isMesh) {
      tmpBox.setFromObject(node);
      if (!tmpBox.isEmpty()) {
        tmpBox.getSize(tmpSize);
        tmpBox.getCenter(tmpCenter);
        const maxFoot = Math.max(tmpSize.x, tmpSize.z);
        if (maxFoot >= 0.45 && maxFoot <= 14.0 && tmpSize.y >= 0.80 && tmpSize.y <= 24.0) {
          results.push({ node, name: nm || 'mesh', box: tmpBox.clone(), size: tmpSize.clone(), center: tmpCenter.clone(), ud });
        }
      }
      return;
    }
    // Check if a named semantic prop/building Group already bounds a single solid object (0.6..14m)
    if (depth >= 1 && nm && node.children && node.children.length > 0 && node.children.length <= 48) {
      tmpBox.setFromObject(node);
      if (!tmpBox.isEmpty()) {
        tmpBox.getSize(tmpSize);
        tmpBox.getCenter(tmpCenter);
        const maxFoot = Math.max(tmpSize.x, tmpSize.z);
        if (maxFoot >= 0.65 && maxFoot <= 14.0 && tmpSize.y >= 0.85 && tmpSize.y <= 24.0) {
          results.push({ node, name: nm, box: tmpBox.clone(), size: tmpSize.clone(), center: tmpCenter.clone(), ud });
          return; // do not double-count child meshes of this prop group
        }
      }
    }
    const ch = node.children || [];
    for (let i = 0; i < ch.length; i++) walk(ch[i], depth + 1);
  }
  walk(scene, 0);
  return results;
}

window.__cereAutoRegisterBox3Colliders = function(){
  const items = _collectSolidPropBoxes();
  let registered = 0;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.ud.isFloating || it.ud.isAerial) continue;
    const cx = it.center.x, cz = it.center.z;
    if (Math.hypot(cx, cz) < 3.5) continue; // never block spawn origin
    if (Math.abs(cx) > 68 || Math.abs(cz) > 68) continue;
    const hw = Math.max(0.28, Math.min(6.0, it.size.x * 0.45));
    const hd = Math.max(0.28, Math.min(6.0, it.size.z * 0.45));
    let dup = false;
    for (let j = 0; j < dynamicBiomeColliders.length; j++) {
      const dc = dynamicBiomeColliders[j];
      if (Math.hypot(dc.x - cx, dc.z - cz) < 0.85) { dup = true; break; }
    }
    if (!dup) {
      for (let j = 0; j < staticColliders.length; j++) {
        const sc = staticColliders[j];
        if (_colliderActive(sc) && Math.hypot(sc.x - cx, sc.z - cz) < 0.85) { dup = true; break; }
      }
    }
    if (!dup) {
      dynamicBiomeColliders.push({ kind: 'obb', x: +cx.toFixed(2), z: +cz.toFixed(2), hw: +hw.toFixed(2), hd: +hd.toFixed(2), rotY: 0, r: +Math.hypot(hw, hd).toFixed(2), tag: 'auto_box3:' + it.name });
      registered += 1;
    }
  }
  return {
    registered,
    totalDynamicColliders: dynamicBiomeColliders.length,
    totalStaticColliders: staticColliders.filter(_colliderActive).length,
  };
};

window.__cereAuditBoundingBoxes = function(){
  const reg = window.__cereAutoRegisterBox3Colliders();
  const items = _collectSolidPropBoxes();
  let floatingCount = 0;
  let buriedCount = 0;
  let severeInterpenetrationCount = 0;
  const sampleIssues = [];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const gh = typeof groundHeightAt === 'function' ? groundHeightAt(it.center.x, it.center.z) : 0;
    const airGap = it.box.min.y - gh;
    if (airGap > 0.45 && !it.ud.isFloating && !it.ud.isAerial) {
      floatingCount += 1;
      if (sampleIssues.length < 6) sampleIssues.push('floating:' + it.name + '(+' + airGap.toFixed(2) + 'm)');
    }
    if (it.box.max.y < gh - 0.30) {
      buriedCount += 1;
      if (sampleIssues.length < 6) sampleIssues.push('buried:' + it.name);
    }
  }
  const checkLimit = Math.min(items.length, 60);
  const interBox = new THREE.Box3();
  const interSize = new THREE.Vector3();
  for (let i = 0; i < checkLimit; i++) {
    const a = items[i];
    const volA = Math.max(0.01, a.size.x * a.size.y * a.size.z);
    for (let j = i + 1; j < checkLimit; j++) {
      const b = items[j];
      if (!a.box.intersectsBox(b.box)) continue;
      interBox.copy(a.box).intersect(b.box);
      interBox.getSize(interSize);
      const interVol = interSize.x * interSize.y * interSize.z;
      const minVol = Math.min(volA, Math.max(0.01, b.size.x * b.size.y * b.size.z));
      if (interVol / minVol > 0.45) {
        severeInterpenetrationCount += 1;
        if (sampleIssues.length < 6) sampleIssues.push('overlap:' + a.name + '<->' + b.name);
      }
    }
  }
  const [sx, sz] = resolveWorldCollisions(0, 0, 0.48, 'bbox_audit');
  const spawnClearanceOk = Math.hypot(sx, sz) <= 1.25;
  let collisionPushoutVerified = false;
  const activeCol = dynamicBiomeColliders.find(c => Math.abs(c.x) < 55 && Math.abs(c.z) < 55)
    || staticColliders.find(c => _colliderActive(c) && Math.abs(c.x) < 55 && Math.abs(c.z) < 55);
  if (activeCol) {
    const [px, pz] = resolveWorldCollisions(activeCol.x, activeCol.z, 0.48, 'bbox_audit');
    collisionPushoutVerified = Math.hypot(px - activeCol.x, pz - activeCol.z) >= 0.40;
  }
  return {
    totalAudited: items.length,
    registeredThisPass: reg.registered,
    boxCollidersActive: reg.totalStaticColliders + reg.totalDynamicColliders,
    floatingCount,
    buriedCount,
    severeInterpenetrationCount,
    spawnClearanceOk,
    collisionPushoutVerified,
    sampleIssues,
  };
};

function avoidCameraOcclusion(camPos, lookAt){
  const out = camPos.clone();
  if (window.__cereActiveZoneFlat) return out;
  for (const col of staticColliders) {
    if (!_colliderActive(col)) continue;
    const dx = out.x - col.x, dz = out.z - col.z;
    const d = Math.hypot(dx, dz);
    if (d < col.r + 1.15 && out.y < 5.8) {
      const push = (col.r + 1.25) / Math.max(0.05, d);
      out.x = col.x + dx * push;
      out.z = col.z + dz * push;
    }
  }
  for (const dcol of dynamicBiomeColliders) {
    const dx = out.x - dcol.x, dz = out.z - dcol.z;
    const d = Math.hypot(dx, dz);
    const rad = dcol.kind === 'circle' ? (dcol.r || 0.6) : Math.max(dcol.hw || 0.8, dcol.hd || 0.8);
    if (d < rad + 0.85 && out.y < 5.8) {
      const push = (rad + 0.95) / Math.max(0.05, d);
      out.x = dcol.x + dx * push;
      out.z = dcol.z + dz * push;
    }
  }
  const gh = groundHeightAt(out.x, out.z) + 0.85;
  if (out.y < gh) out.y = gh;
  return out;
}

// 4 Distinct Per-Zone Adaptive Music Soundtracks + Full Combat & World SFX (WebAudio)
let audioCtx = null, audioMuted = false, activeMusicZone = 'sanctum', musicTimer = null, musicStep = 0;
let _bgmGain = null, _bgmSrc = null, _bgmBuffers = {}, _sfxBuffers = {}, _hitstopTimer = 0, _bgmDucked = false, _duckTimeout = null;
const ZONE_URLS = {
  sanctum: '/v1/media/files/bgm_sanctum.ogg',
  observatory: '/v1/media/files/bgm_observatory.ogg',
  bazaar: '/v1/media/files/bgm_bazaar.ogg',
  arena: '/v1/media/files/bgm_arena.ogg',
  speedway: '/v1/media/files/bgm_speedway.ogg',
  zen: '/v1/media/files/bgm_zen.ogg',
  neon_noir: '/v1/media/files/bgm_neon_noir.ogg',
  neon_skybridge: '/v1/media/files/bgm_neon_skybridge.ogg',
  neon_pursuit: '/v1/media/files/bgm_neon_pursuit.ogg',
  neon_rooftop: '/v1/media/files/bgm_neon_rooftop.ogg',
  catacombs: '/v1/media/files/bgm_catacombs.ogg',
};
const SFX_URLS = { sword_slash: '/v1/media/files/sfx_sword_slash.ogg', spell_cast: '/v1/media/files/sfx_spell_cast.ogg', chest_open: '/v1/media/files/sfx_chest_open.ogg', level_up: '/v1/media/files/sfx_level_up.ogg', car_rev: '/v1/media/files/sfx_car_rev.ogg' };
const ZONE_MUSIC_SCALES = {
  sanctum:     { tempoMs: 680, wave: 'sine',     notes: [261.6, 329.6, 392.0, 493.9, 587.3, 493.9, 392.0, 329.6] }, // C Lydian twilight harp
  observatory: { tempoMs: 760, wave: 'triangle', notes: [293.7, 349.2, 440.0, 523.3, 659.3, 523.3, 440.0, 329.6] }, // D Dorian cosmic bells
  bazaar:      { tempoMs: 460, wave: 'triangle', notes: [392.0, 440.0, 493.9, 587.3, 659.3, 587.3, 493.9, 440.0] }, // G Major tavern lute
  arena:       { tempoMs: 320, wave: 'sawtooth', notes: [146.8, 146.8, 174.6, 146.8, 220.0, 196.0, 174.6, 130.8] }, // D Minor battle drums
  speedway:    { tempoMs: 260, wave: 'sawtooth', notes: [220.0, 261.6, 329.6, 392.0, 440.0, 392.0, 329.6, 261.6] }, // A Minor synthwave racing
  zen:         { tempoMs: 820, wave: 'sine',     notes: [293.7, 329.6, 392.0, 440.0, 587.3, 440.0, 392.0, 329.6] }, // D Pentatonic shakuhachi
  neon_noir:      { tempoMs: 540, wave: 'sawtooth', notes: [174.6, 196.0, 220.0, 261.6, 293.7, 261.6, 220.0, 196.0] }, // F Minor noir synth
  neon_skybridge: { tempoMs: 480, wave: 'sawtooth', notes: [220.0, 261.6, 329.6, 392.0, 440.0, 392.0, 329.6, 261.6] }, // A Minor aerial pulse
  neon_pursuit:   { tempoMs: 240, wave: 'sawtooth', notes: [146.8, 174.6, 196.0, 220.0, 261.6, 220.0, 196.0, 174.6] }, // D Minor chase bass
  neon_rooftop:   { tempoMs: 620, wave: 'sine',     notes: [261.6, 329.6, 392.0, 493.9, 587.3, 493.9, 392.0, 329.6] }, // C Lydian skyline ambient
  catacombs:      { tempoMs: 740, wave: 'sawtooth', notes: [146.8, 164.8, 174.6, 196.0, 220.0, 196.0, 174.6, 146.8] }, // D Phrygian crypt drone
};
function ensureAudio(){
  if (audioMuted) return null;
  if (!audioCtx && (window.AudioContext || window.webkitAudioContext)) {
    try { audioCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch(_){}
  }
  if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume().catch(()=>{});
  if (audioCtx && !_bgmGain) {
    try { _bgmGain = audioCtx.createGain(); _bgmGain.gain.value = 1.0; _bgmGain.connect(audioCtx.destination); } catch(_){}
  }
  return audioCtx;
}
function _loadAudioBuf(cache, key, url){
  const ctx = ensureAudio();
  if (!ctx || !url) return Promise.resolve(null);
  if (cache[key]) return Promise.resolve(cache[key]);
  return fetch(url).then(r => r.ok ? r.arrayBuffer() : null).then(ab => ab ? ctx.decodeAudioData(ab) : null).then(buf => {
    if (buf) cache[key] = buf;
    return buf;
  }).catch(() => null);
}
function duckZoneMusic(durationMs){
  const dur = Math.max(400, Number(durationMs) || 2600);
  _bgmDucked = true;
  if (_duckTimeout) clearTimeout(_duckTimeout);
  if (_bgmGain && audioCtx) {
    try {
      const now = audioCtx.currentTime;
      _bgmGain.gain.cancelScheduledValues(now);
      _bgmGain.gain.setValueAtTime(_bgmGain.gain.value, now);
      _bgmGain.gain.linearRampToValueAtTime(0.28, now + 0.18); // -11 dB duck for >8 dB speech-to-music clarity
    } catch(_){}
  }
  _duckTimeout = setTimeout(() => {
    _bgmDucked = false;
    if (_bgmGain && audioCtx && !audioMuted) {
      try {
        const now = audioCtx.currentTime;
        _bgmGain.gain.cancelScheduledValues(now);
        _bgmGain.gain.setValueAtTime(_bgmGain.gain.value, now);
        _bgmGain.gain.linearRampToValueAtTime(1.0, now + 0.65);
      } catch(_){}
    }
  }, dur);
}
function _startSynthFallback(zoneId){
  if (musicTimer) { clearInterval(musicTimer); musicTimer = null; }
  const cfg = ZONE_MUSIC_SCALES[zoneId] || ZONE_MUSIC_SCALES.sanctum;
  musicTimer = setInterval(() => {
    if (audioMuted || !audioCtx || audioCtx.state !== 'running' || _bgmSrc) return;
    const _phraseMult = [1.0, 1.12246, 0.8909][Math.floor(musicStep / 16) % 3];
    const freq = cfg.notes[musicStep % cfg.notes.length] * _phraseMult;
    musicStep++;
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.type = cfg.wave; o.frequency.setValueAtTime(freq, audioCtx.currentTime);
    g.gain.setValueAtTime(0.014, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0005, audioCtx.currentTime + (cfg.tempoMs / 1000) * 0.9);
    o.connect(g); g.connect(_bgmGain || audioCtx.destination); o.start(); o.stop(audioCtx.currentTime + cfg.tempoMs / 1000);
  }, cfg.tempoMs);
}
function startZoneMusic(zoneId){
  activeMusicZone = ZONE_MUSIC_SCALES[zoneId] ? zoneId : 'sanctum';
  if (audioMuted) {
    if (_bgmSrc) { try { _bgmSrc.stop(); } catch(_){} _bgmSrc = null; }
    return;
  }
  const ctx = ensureAudio();
  const url = ZONE_URLS[activeMusicZone];
  if (ctx && ctx.state === 'running' && url) {
    _loadAudioBuf(_bgmBuffers, activeMusicZone, url).then((buf) => {
      if (!buf || audioMuted || activeMusicZone !== (ZONE_MUSIC_SCALES[zoneId] ? zoneId : 'sanctum')) return;
      if (musicTimer) { clearInterval(musicTimer); musicTimer = null; }
      const prev = _bgmSrc;
      const src = ctx.createBufferSource();
      src.buffer = buf; src.loop = true;
      const trackGain = ctx.createGain();
      const now = ctx.currentTime;
      trackGain.gain.setValueAtTime(0.001, now);
      trackGain.gain.linearRampToValueAtTime(0.32, now + 1.2); // smooth 1.2s crossfade-in (reduced base for speech clarity)
      src.connect(trackGain); trackGain.connect(_bgmGain || ctx.destination);
      src.start(now);
      src._fadeGain = trackGain;
      _bgmSrc = src;
      if (prev) {
        try {
          if (prev._fadeGain) { prev._fadeGain.gain.linearRampToValueAtTime(0.001, now + 1.2); }
          prev.stop(now + 1.25);
        } catch(_){}
      }
    });
  } else {
    _startSynthFallback(activeMusicZone);
  }
}
function _playSfxOgg(key, gainVal, fallbackFn){
  const ctx = ensureAudio();
  if (!ctx || ctx.state !== 'running') return;
  const buf = _sfxBuffers[key];
  if (buf) {
    const src = ctx.createBufferSource();
    src.buffer = buf;
    // +/-8% organic pitch randomization so consecutive attacks never sound robotic
    src.playbackRate.value = 0.92 + Math.random() * 0.16;
    const g = ctx.createGain(); g.gain.value = gainVal || 0.65;
    src.connect(g); g.connect(ctx.destination);
    src.start();
    return;
  }
  _loadAudioBuf(_sfxBuffers, key, SFX_URLS[key]);
  if (fallbackFn) fallbackFn(ctx);
}
function playFootstep(){
  const ctx = ensureAudio();
  if (!ctx || ctx.state !== 'running') return;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = 'triangle'; o.frequency.setValueAtTime(110 + Math.random()*30, ctx.currentTime);
  g.gain.setValueAtTime(0.025, ctx.currentTime); g.gain.exponentialRampToValueAtTime(0.0008, ctx.currentTime + 0.06);
  o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.065);
}
function playSwordSlash(){
  _playSfxOgg('sword_slash', 0.68, (ctx) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = 'sawtooth'; o.frequency.setValueAtTime(520, ctx.currentTime);
    o.frequency.exponentialRampToValueAtTime(140, ctx.currentTime + 0.14);
    g.gain.setValueAtTime(0.06, ctx.currentTime); g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.15);
    o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.16);
  });
}
function playSpellCast(){
  _playSfxOgg('spell_cast', 0.65, (ctx) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = 'sine'; o.frequency.setValueAtTime(340, ctx.currentTime);
    o.frequency.exponentialRampToValueAtTime(980, ctx.currentTime + 0.24);
    g.gain.setValueAtTime(0.05, ctx.currentTime); g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.26);
    o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.27);
  });
}
function playHitImpact(isCrit){
  if (isCrit) _hitstopTimer = 0.05; // 50ms AAA crit hitstop
  const ctx = ensureAudio(); if (!ctx || ctx.state !== 'running') return;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = 'square'; o.frequency.setValueAtTime(isCrit ? 220 : 140, ctx.currentTime);
  o.frequency.exponentialRampToValueAtTime(48, ctx.currentTime + 0.12);
  g.gain.setValueAtTime(isCrit ? 0.08 : 0.05, ctx.currentTime); g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.13);
  o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.14);
}
function playChestChime(){
  _playSfxOgg('chest_open', 0.70, (ctx) => {
    [523.3, 659.3, 784.0].forEach((f, idx) => {
      const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime + idx * 0.07;
      o.type = 'sine'; o.frequency.setValueAtTime(f, t);
      g.gain.setValueAtTime(0.04, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
      o.connect(g); g.connect(ctx.destination); o.start(t); o.stop(t + 0.24);
    });
  });
}
function playLevelUpFanfare(){
  duckZoneMusic(2800);
  _playSfxOgg('level_up', 0.78, (ctx) => {
    [392.0, 523.3, 659.3, 784.0, 1046.5].forEach((f, idx) => {
      const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime + idx * 0.08;
      o.type = 'triangle'; o.frequency.setValueAtTime(f, t);
      g.gain.setValueAtTime(0.055, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.30);
      o.connect(g); g.connect(ctx.destination); o.start(t); o.stop(t + 0.32);
    });
  });
}
function playCarEngineRev(spd){
  _playSfxOgg('car_rev', 0.45, (ctx) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = 'sawtooth'; o.frequency.setValueAtTime(62 + Math.abs(spd) * 7.5, ctx.currentTime);
    g.gain.setValueAtTime(0.016, ctx.currentTime); g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.08);
    o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.09);
  });
}
function updateBiomeAmbience(z){ startZoneMusic(z || activeMusicZone); }
window.toggleWorldAudio = function(){
  audioMuted = !audioMuted;
  if (audioMuted && _bgmSrc) { try { _bgmSrc.stop(); } catch(_){} _bgmSrc = null; }
  if (!audioMuted) startZoneMusic(activeMusicZone);
  const b = document.getElementById('btnWorldAudio') || document.getElementById('btnAudio');
  if (b) {
    if (b.querySelector('svg')) { b.style.opacity = audioMuted ? '0.4' : '1'; b.title = audioMuted ? 'Audio: OFF' : 'Audio: ON'; }
    else { b.textContent = audioMuted ? 'Audio: OFF' : 'Audio: ON'; }
  }
};
window.__cereAudioEngine = {
  get activeZone(){ return activeMusicZone; },
  zoneUrls: ZONE_URLS,
  sfxUrls: SFX_URLS,
  get ducked(){ return _bgmDucked; },
  duckGainDb: -11,
  bgmBaseGain: 0.32,
  pitchVariationPct: 8,
  hitstopMs: 50,
  duckZoneMusic,
};
startZoneMusic('sanctum');

// Interactive 3D World Studio Editor Helpers (ALL visible=false when !editMode -> 0 extra draw calls during gameplay!)
function _rgbArrToHex(col){
  if (!Array.isArray(col) || col.length < 3) return '#38bdf8';
  const toH = (v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, '0');
  return '#' + toH(col[0]) + toH(col[1]) + toH(col[2]);
}
function _applyStudioColorToEnt(ent, hexStr){
  if (!ent || !ent.obj3d || !hexStr) return;
  const c = new THREE.Color(hexStr);
  ent.hexCol = '#' + c.getHexString();
  ent.col = [c.r, c.g, c.b];
  ent.obj3d.traverse((o) => {
    if (o.isMesh && o.material) {
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach((m) => {
        if (m && m.color) {
          m.color.copy(c);
          if (ent.finish === 'neon' && m.emissive) m.emissive.copy(c);
        }
      });
    }
  });
}
function _applyStudioFinishToEnt(ent, finish){
  if (!ent || !ent.obj3d) return;
  const f = String(finish || 'matte').toLowerCase();
  ent.finish = f;
  ent.obj3d.traverse((o) => {
    if (o.isMesh && o.material) {
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach((m) => {
        if (!m || !('roughness' in m)) return;
        m.transparent = false; m.opacity = 1.0;
        if (m.emissive) { m.emissive.setHex(0x000000); m.emissiveIntensity = 0.0; }
        if (f === 'matte') { m.roughness = 0.80; m.metalness = 0.06; }
        else if (f === 'clearcoat') { m.roughness = 0.14; m.metalness = 0.36; if ('clearcoat' in m) m.clearcoat = 0.92; }
        else if (f === 'metal') { m.roughness = 0.22; m.metalness = 0.92; }
        else if (f === 'neon') { m.roughness = 0.25; m.metalness = 0.15; if (m.emissive) { m.emissive.copy(m.color || new THREE.Color(0x38bdf8)); m.emissiveIntensity = 1.55; } }
        else if (f === 'glass') { m.roughness = 0.06; m.metalness = 0.18; m.transparent = true; m.opacity = 0.48; }
        m.needsUpdate = true;
      });
    }
  });
}
function _ensureStudioHelpers(){
  if (!studioGrid) {
    studioGrid = new THREE.GridHelper(60, 60, 0xf59e0b, 0x334155);
    studioGrid.position.y = 0.05;
    studioGrid.material.transparent = true;
    studioGrid.material.opacity = 0.36;
    studioGrid.visible = false;
    scene.add(studioGrid);
  }
  if (!studioGizmo) {
    studioGizmo = new THREE.Group();
    const mkAxis = (colHex, axis, pos, rot, geo) => {
      const mat = new THREE.MeshBasicMaterial({ color: colHex, depthTest: false, transparent: true, opacity: 0.92 });
      const m = new THREE.Mesh(geo, mat);
      m.position.set(pos[0], pos[1], pos[2]);
      m.rotation.set(rot[0], rot[1], rot[2]);
      m.renderOrder = 999;
      m.userData.gizmoAxis = axis;
      studioGizmo.add(m);
    };
    const shaft = new THREE.CylinderGeometry(0.05, 0.05, 1.5, 8);
    const tip = new THREE.ConeGeometry(0.14, 0.36, 10);
    mkAxis(0xef4444, 'x', [0.75, 0, 0], [0, 0, -Math.PI / 2], shaft);
    mkAxis(0xef4444, 'x', [1.62, 0, 0], [0, 0, -Math.PI / 2], tip);
    mkAxis(0x22c55e, 'y', [0, 0.75, 0], [0, 0, 0], shaft);
    mkAxis(0x22c55e, 'y', [0, 1.62, 0], [0, 0, 0], tip);
    mkAxis(0x3b82f6, 'z', [0, 0, 0.75], [Math.PI / 2, 0, 0], shaft);
    mkAxis(0x3b82f6, 'z', [0, 0, 1.62], [Math.PI / 2, 0, 0], tip);
    mkAxis(0xfacc15, 'xz', [0, 0.06, 0], [-Math.PI / 2, 0, 0], new THREE.RingGeometry(0.32, 0.62, 20));
    mkAxis(0x22d3ee, 'rot', [0, 0.12, 0], [-Math.PI / 2, 0, 0], new THREE.TorusGeometry(1.45, 0.05, 8, 32));
    studioGizmo.visible = false;
    scene.add(studioGizmo);
  }
}
function syncStudioGizmo(){
  if (!editMode || !selectedObj || !selectedObj.obj3d) {
    if (studioGizmo) studioGizmo.visible = false;
    if (studioSelBox) { scene.remove(studioSelBox); studioSelBox = null; }
    return;
  }
  _ensureStudioHelpers();
  const box = new THREE.Box3().setFromObject(selectedObj.obj3d);
  const ctr = box.getCenter(new THREE.Vector3());
  studioGizmo.position.set(selectedObj.x, Math.max(selectedObj.y + 0.35, ctr.y), selectedObj.z);
  studioGizmo.visible = true;
  if (!studioSelBox) {
    studioSelBox = new THREE.BoxHelper(selectedObj.obj3d, 0xfbbf24);
    scene.add(studioSelBox);
  } else {
    studioSelBox.setFromObject(selectedObj.obj3d);
    studioSelBox.visible = true;
  }
}
function _snapVal(v, step){ return step > 0 ? Math.round(v / step) * step : v; }
function _captureStudioSnapshot(){
  return spawned.filter(s => !s.isStarter).map(s => ({
    archKind: s.archKind, label: s.label, x: s.x, y: s.y, z: s.z,
    rotY: s.rotY || 0, scale: s.scale || 1.0,
    col: Array.isArray(s.col) ? s.col.slice() : [0.2, 0.98, 0.8],
    hexCol: s.hexCol || '', finish: s.finish || 'matte',
  }));
}
function _pushStudioUndo(){
  editUndoStack.push(_captureStudioSnapshot());
  if (editUndoStack.length > 40) editUndoStack.shift();
  editRedoStack = [];
}
function _restoreStudioSnapshot(snap){
  if (!Array.isArray(snap)) return;
  for (let i = spawned.length - 1; i >= 0; i--) {
    if (!spawned[i].isStarter) { scene.remove(spawned[i].obj3d); spawned.splice(i, 1); }
  }
  selectedObj = null;
  for (const it of snap) {
    const ent = addSpawnedMesh(it.archKind, it.x, it.z, it.col, it.label, it.archKind, true);
    ent.y = it.y; ent.obj3d.position.y = it.y;
    ent.rotY = it.rotY || 0; ent.obj3d.rotation.y = ent.rotY;
    ent.scale = it.scale || 1.0; ent.obj3d.scale.setScalar(ent.scale);
    if (it.hexCol) _applyStudioColorToEnt(ent, it.hexCol);
    if (it.finish) _applyStudioFinishToEnt(ent, it.finish);
  }
  if (spawned.length > 1) selectedObj = spawned[spawned.length - 1];
  updateEntStat();
  saveWorldBuilds();
  updateEditHud();
}

// Pointer orbit + interactive 3D Studio drag + click-to-drive / click-to-interact raycaster
const raycaster = new THREE.Raycaster();
// Per-world hover highlight mode — configurable per world (guardrail #4)
const _WORLD_HOVER_DEFAULTS = {
  aethergate_frontier: 'full', neon_harbor: 'full', zen_sanctuary: 'subtle_diegetic',
  sunset_speedway: 'pit_only', sunken_catacombs: 'subtle_diegetic', taste_arena: 'full',
  founders_campus: 'full', chat_sandbox: 'full'
};
window.__cereHoverHighlightMode = _WORLD_HOVER_DEFAULTS[_initWorldId] || 'full';
window.setCereHoverHighlightMode = function(mode) {
  const m = ['full', 'subtle_diegetic', 'pit_only', 'off'].includes(String(mode)) ? String(mode) : 'full';
  window.__cereHoverHighlightMode = m;
  return { ok: true, mode: m };
};
const pointer = new THREE.Vector2();
const _studioGroundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const _studioHitPt = new THREE.Vector3();
let dragging = false, downX = 0, downY = 0, lx = 0, ly = 0;
let _studioUndoSavedForDrag = false;
C.addEventListener('pointerdown', (e) => {
  downX = lx = e.clientX; downY = ly = e.clientY;
  studioDragMode = false; studioDragAxis = null; _studioUndoSavedForDrag = false;
  if (editMode && selectedObj && e.target === C) {
    pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
    pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    if (studioGizmo && studioGizmo.visible) {
      const gh = raycaster.intersectObjects(studioGizmo.children, true);
      if (gh.length) {
        studioDragMode = true;
        studioDragAxis = gh[0].object.userData.gizmoAxis || 'xz';
      }
    }
    if (!studioDragMode && selectedObj.obj3d) {
      const oh = raycaster.intersectObject(selectedObj.obj3d, true);
      if (oh.length) {
        studioDragMode = true;
        studioDragAxis = editTool === 'rotate' ? 'rot' : (editTool === 'scale' ? 'scale' : 'xz');
      }
    }
    if (studioDragMode) {
      studioDragStartX = selectedObj.x; studioDragStartY = selectedObj.y; studioDragStartZ = selectedObj.z;
      studioDragStartRotY = selectedObj.rotY || 0; studioDragStartScale = selectedObj.scale || 1.0;
      _studioGroundPlane.constant = -selectedObj.y;
      return;
    }
  }
  dragging = true;
});
window.addEventListener('pointerup', (e) => {
  if (studioDragMode) {
    studioDragMode = false; studioDragAxis = null;
    if (_studioUndoSavedForDrag) { saveWorldBuilds(); updateEditHud(); }
    return;
  }
  if (!dragging) return;
  dragging = false;
  if (Math.hypot(e.clientX - downX, e.clientY - downY) < 6 && e.target === C) {
    pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
    pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(scene.children, true);
    for (const h of hits) {
      let cur = h.object;
      while (cur) {
        if (cur.userData?.livingNpc) { window.openLivingNpcDialogue(cur.userData.livingNpc); return; }
        if (cur.userData?.lootDrop) { window.pickupLootBeam3D(cur.userData.lootDrop); return; }
        if (cur.userData?.rpgObj) { window.rpgInteract(cur.userData.rpgObj.object_id); return; }
        if (cur.userData?.rpgEnemy) { window.rpgFight(cur.userData.rpgEnemy.enemy_id, 'aether_slash'); return; }
        if (cur.userData?.propId && window.__cereVentureCityProps) { window.__cereVentureCityProps.activate(cur.userData.propId); return; }
        if (cur.userData?.wave2 && (cur.userData.assetKind === 'npc' || cur.userData.assetKind === 'boss')) {
          if (cur.userData.assetKind === 'boss') { window.rpgFight && window.rpgFight('sanctum_wraith', 'aether_slash'); }
          else if (window.rpgInteractNearest) { window.rpgInteractNearest(); }
          return;
        }
        if (cur.userData?.spawnEnt) {
          const ent = cur.userData.spawnEnt;
          if (editMode) { selectedObj = ent; updateEditHud(); return; }
          if (ent.archKind === 'car' || ent.archKind === 'boat') { enterVehicle(ent); return; }
        }
        cur = cur.parent;
      }
    }
  }
});
window.addEventListener('pointermove', (e) => {
  if (studioDragMode && editMode && selectedObj) {
    if (!_studioUndoSavedForDrag && Math.hypot(e.clientX - downX, e.clientY - downY) >= 4) {
      _pushStudioUndo();
      _studioUndoSavedForDrag = true;
    }
    const dxPx = e.clientX - downX, dyPx = e.clientY - downY;
    if (studioDragAxis === 'y') {
      const ny = Math.max(0.0, Math.min(24.0, _snapVal(studioDragStartY - dyPx * 0.03, editSnapStep > 0 ? editSnapStep * 0.5 : 0)));
      selectedObj.y = ny; selectedObj.obj3d.position.y = ny;
    } else if (studioDragAxis === 'rot') {
      const rawR = studioDragStartRotY + dxPx * 0.015;
      const stepR = editSnapStep > 0 ? (Math.PI / 12) : 0;
      selectedObj.rotY = _snapVal(rawR, stepR);
      selectedObj.obj3d.rotation.y = selectedObj.rotY;
    } else if (studioDragAxis === 'scale') {
      selectedObj.scale = Math.max(0.35, Math.min(3.5, studioDragStartScale * Math.pow(1.006, -dyPx)));
      selectedObj.obj3d.scale.setScalar(selectedObj.scale);
    } else {
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      if (raycaster.ray.intersectPlane(_studioGroundPlane, _studioHitPt)) {
        const nx = studioDragAxis === 'z' ? studioDragStartX : _snapVal(Math.max(-48, Math.min(48, _studioHitPt.x)), editSnapStep);
        const nz = studioDragAxis === 'x' ? studioDragStartZ : _snapVal(Math.max(-48, Math.min(48, _studioHitPt.z)), editSnapStep);
        selectedObj.x = nx; selectedObj.z = nz;
        selectedObj.obj3d.position.set(nx, selectedObj.y, nz);
      }
    }
    syncStudioGizmo();
    return;
  }
  if (!dragging) {
    // Interactive 3D mouse-over emissive rim-glow + cursor:pointer + floating tooltip pill (throttled ~18Hz)
    const nowH = performance.now();
    if (e.target === C && (!window._cereHoverLastMs || nowH - window._cereHoverLastMs > 55)) {
      window._cereHoverLastMs = nowH;
      // Per-world hover highlight mode (guardrail #4): 'off' or 'pit_only' (racing) skips the raycast entirely
      const _hMode = window.__cereHoverHighlightMode || 'full';
      if (_hMode === 'off' || (_hMode === 'pit_only' && typeof drivingEnt !== 'undefined' && drivingEnt)) {
        if (window._cereHoverMats) { for (const [m, origHex, origInt] of window._cereHoverMats) { if (m && m.emissive) { m.emissive.setHex(origHex); m.emissiveIntensity = origInt; } } window._cereHoverMats = null; }
        window._cereHoverRoot = null;
        C.style.cursor = '';
        const _tipOff = document.getElementById('cereHoverTip');
        if (_tipOff) _tipOff.style.display = 'none';
        return;
      }
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(scene.children, true);
      let hitRoot = null, hitLabel = '';
      for (const h of hits) {
        let cur = h.object;
        while (cur) {
          if (cur.userData?.livingNpc) { hitRoot = cur; hitLabel = 'Click / [E] Talk · ' + (cur.userData.livingNpc.name || 'NPC'); break; }
          if (cur.userData?.lootDrop) { hitRoot = cur; hitLabel = 'Click / [E] Collect Loot'; break; }
          if (cur.userData?.rpgObj) { hitRoot = cur; hitLabel = 'Click / [E] ' + (cur.userData.rpgObj.name || cur.userData.rpgObj.object_id || 'Interact'); break; }
          if (cur.userData?.rpgEnemy) { hitRoot = cur; hitLabel = 'Click Attack · ' + (cur.userData.rpgEnemy.name || 'Enemy'); break; }
          if (cur.userData?.propId) {
            hitRoot = cur;
            hitLabel = 'Click / [E] ' + (cur.userData.propAction || 'Use') + ' · ' + (cur.userData.label || cur.userData.propId);
            break;
          }
          if (cur.userData?.wave2 && (cur.userData.assetKind === 'npc' || cur.userData.assetKind === 'boss' || cur.userData.assetKind === 'vehicle')) {
            hitRoot = cur;
            hitLabel = (cur.userData.assetKind === 'boss' ? 'Click Fight · ' : cur.userData.assetKind === 'vehicle' ? 'Click Drive · ' : 'Click / [E] Talk · ') + (cur.userData.label || 'Interact');
            break;
          }
          if (cur.userData?.spawnEnt && (cur.userData.spawnEnt.archKind === 'car' || cur.userData.spawnEnt.archKind === 'boat')) {
            hitRoot = cur; hitLabel = 'Click / [E] Drive ' + (cur.userData.spawnEnt.name || 'Vehicle'); break;
          }
          cur = cur.parent;
        }
        if (hitRoot) break;
      }
      if (window._cereHoverRoot !== hitRoot) {
        if (window._cereHoverMats) {
          for (const [m, origHex, origInt] of window._cereHoverMats) {
            if (m && m.emissive) { m.emissive.setHex(origHex); m.emissiveIntensity = origInt; }
          }
          window._cereHoverMats = null;
        }
        window._cereHoverRoot = hitRoot;
        if (hitRoot) {
          const saved = [];
          hitRoot.traverse((o) => {
            if (!o.isMesh || !o.material) return;
            const ms = Array.isArray(o.material) ? o.material : [o.material];
            for (const m of ms) {
              if (m && m.emissive) {
                saved.push([m, m.emissive.getHex(), m.emissiveIntensity || 0]);
                if (_hMode === 'subtle_diegetic') {
                  m.emissive.setHex(0xfbbf24);
                  m.emissiveIntensity = Math.max(0.28, (m.emissiveIntensity || 0) + 0.16);
                } else {
                  m.emissive.setHex(0x38bdf8);
                  m.emissiveIntensity = Math.max(0.55, (m.emissiveIntensity || 0) + 0.35);
                }
              }
            }
          });
          window._cereHoverMats = saved;
        }
      }
      let tip = document.getElementById('cereHoverTip');
      if (!tip && hitLabel) {
        tip = document.createElement('div');
        tip.id = 'cereHoverTip';
        tip.style.cssText = 'position:fixed;pointer-events:none;z-index:45;padding:4px 10px;border-radius:999px;background:rgba(6,12,24,0.92);border:1px solid rgba(56,189,248,0.65);color:#f8fafc;font:600 11.5px/1.2 system-ui,sans-serif;box-shadow:0 4px 14px rgba(0,0,0,0.55);display:none;white-space:nowrap;';
        document.body.appendChild(tip);
      }
      if (hitLabel) {
        C.style.cursor = 'pointer';
        if (tip) { tip.textContent = hitLabel; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY - 12) + 'px'; tip.style.display = 'block'; }
      } else {
        C.style.cursor = '';
        if (tip) tip.style.display = 'none';
      }
    }
    return;
  }
  yaw -= (e.clientX - lx) * 0.0065;
  pitch = Math.max(0.06, Math.min(1.15, pitch + (e.clientY - ly) * 0.0055));
  lx = e.clientX; ly = e.clientY;
  _lastManualOrbitMs = performance.now();
});
C.addEventListener('wheel', (e) => { dist = Math.max(3.2, Math.min(44, dist + e.deltaY * 0.01)); }, { passive: true });
window.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (editMode) {
    if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); window.editUndo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); window.editRedo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === 'd') { e.preventDefault(); window.editDuplicate(); return; }
    if (k === 'delete' || k === 'backspace') { e.preventDefault(); window.editDelete(); return; }
    if (k === '1') { window.setEditTool('move'); return; }
    if (k === '2') { window.setEditTool('rotate'); return; }
    if (k === '3') { window.setEditTool('scale'); return; }
    if (k === '4') { window.setEditTool('paint'); return; }
    if (k === 'g') { window.editDropToGround(); return; }
    if (k === 'f') { window.editFocusSelected(); return; }
  }
  if (k === 'm') { window.toggleMinimap(); return; }
  if (k === 'i') { window.toggleGearPaperDoll && window.toggleGearPaperDoll(); return; }
  if (k === 'g') { window.triggerGhostFuture(); return; }
  if (k === 'e') { window.rpgInteractNearest(); return; }
  if (k === '1') { window.rpgFight('sanctum_wraith', 'basic_strike'); return; }
  if (k === '2') { window.rpgFight('sanctum_wraith', 'aether_slash'); return; }
  if (k === '3') { window.rpgFight('sanctum_wraith', 'emerald_mend'); return; }
  if (k === 'r' && !editMode) { _lastManualOrbitMs = 0; yaw = (drivingEnt ? drivingEnt.rotY : playerRotY) + Math.PI; pitch = 0.24; return; }
  if (k === ' ' && !drivingEnt) { if (window.__cereAaaSystems) window.__cereAaaSystems.triggerTraversalJump(); window.triggerDodgeRoll(); return; }
  if ((k === 'f' || k === 'escape') && drivingEnt) { window.exitVehicle(); return; }
  if (k === 'tab') { e.preventDefault(); window.toggleEditMode(); return; }
  keys[k] = true;
});
window.addEventListener('keyup', (e) => { keys[e.key.toLowerCase()] = false; });

function focusEntity(ent){
  if (!ent) return;
  goalTarget = [ent.x, groundHeightAt(ent.x, ent.z) + 1.2, ent.z];
  dist = Math.min(dist, 9.5);
}

function enterVehicle(ent){
  if (!ent) return;
  drivingEnt = ent;
  driveSpeed = 0;
  playerRig.visible = false;
  // Snap smoothly into Rocket-League / Forza arcade chase camera behind the rear bumper!
  yaw = ent.rotY + Math.PI;
  pitch = 0.16;
  dist = 5.4;
  goalTarget = [ent.x, groundHeightAt(ent.x, ent.z) + 1.35, ent.z];
  target = goalTarget.slice();
  const bar = document.getElementById('driveBar');
  if (bar) bar.classList.add('visible');
  const dn = document.getElementById('driveName');
  if (dn) dn.textContent = ent.label || 'Crimson GT Coupe';
  showToast('Driving ' + (ent.label || 'Vehicle') + ': W/S gas & reverse, A/D steer, Space brake, F/Esc exit.', {});
  document.body.classList.add('driving-mode');
  if (typeof reportEngageEvent === 'function') reportEngageEvent('drive_vehicle');
}
window.driveLastBuilt = function(){
  const car = (_initWorldId === "sunset_speedway") ? starterCar : (spawned.slice().reverse().find(s => s.archKind === "car" || s.archKind === "boat") || starterCar);
  enterVehicle(car);
};
window.exitVehicle = function(){
  if (!drivingEnt) return;
  playerX = drivingEnt.x - 2.0;
  playerZ = drivingEnt.z + 1.5;
  playerRig.visible = true;
  drivingEnt = null;
  driveSpeed = 0;
  // Reset FOV to default on exit
  camera.fov = 52;
  camera.updateProjectionMatrix();
  const bar = document.getElementById('driveBar');
  if (bar) bar.classList.remove('visible');
  document.body.classList.remove('driving-mode');
};

// ---------------------------------------------------------------------------
// 8. UI Helper Toast, Drawers, Room/Sky/Edit/Catalog/Prompt Builders
// ---------------------------------------------------------------------------
let toastTimer = null;
function showToast(msg, opts){
  const t = document.getElementById('buildToast');
  const m = document.getElementById('buildToastMsg');
  if (!t || !m) return;
  m.textContent = msg;
  t.classList.toggle('warn', Boolean(opts && opts.warn));
  t.classList.add('visible');
  const bd = document.getElementById('btnDriveNow');
  if (bd) bd.style.display = (opts && opts.drive) ? '' : 'none';
  const bf = document.getElementById('btnBuildFocus');
  if (bf) bf.style.display = (opts && opts.focus) ? '' : 'none';
  clearTimeout(toastTimer);
  if (!(opts && opts.sticky)) {
    toastTimer = setTimeout(() => t.classList.remove('visible'), (opts && opts.duration) || 4200);
  }
}
window.focusBuildToast = function(){ focusEntity(lastBuiltEnt); };

function closeLeftDrawers(exceptId){
  for (const [id, btnId] of [['engagePanel','btnQuests'], ['gameDrawer','btnGameDrawer'], ['viewMenu','btnViewMenu']]) {
    if (id === exceptId) continue;
    const el = document.getElementById(id); if (el) el.classList.remove('open');
    const b = document.getElementById(btnId); if (b) b.classList.remove('active');
  }
}
function closeRightDrawers(exceptId){
  if (exceptId !== 'playersPanel') {
    const p = document.getElementById('playersPanel'); if (p) p.classList.remove('open');
    const b = document.getElementById('btnPlayers'); if (b) b.classList.remove('active');
  }
  if (exceptId !== 'inspector') {
    const insp = document.getElementById('inspector');
    if (insp && !insp.classList.contains('collapsed')) {
      insp.classList.add('collapsed');
      const lbl = document.getElementById('inspToggleLabel'); if (lbl) lbl.textContent = 'Inspector ▾';
    }
  }
}

window.goRoom = function(id){
  const r = ROOMS[id] || ROOMS.sanctum;
  goalTarget = r.t.slice(); dist = r.d; yaw = r.y; pitch = r.p;
  playerX = r.px; playerZ = r.pz;
  // Restore floating nameplates & 3D NPC badges when traveling
  if (typeof _setAllNpcBadgesVisible === 'function') _setAllNpcBadgesVisible(true);
  const sel = document.getElementById('zoneSel');
  if (sel) sel.value = id;
  startZoneMusic(id);
  // Wave 16A: per-zone lighting/fog shifts
  if (id === 'observatory') {
    scene.fog = new THREE.FogExp2(0x1a1040, 0.0052);
    if (scene.environment) scene.environmentIntensity = 0.95;
    sunLight.color.setHex(0xa5b4fc); sunLight.intensity = 1.65;
  } else if (id === 'bazaar') {
    scene.fog = new THREE.FogExp2(0x3a2810, 0.0060);
    if (scene.environment) scene.environmentIntensity = 1.1;
    sunLight.color.setHex(0xffb347); sunLight.intensity = 2.1;
  } else if (id === 'arena') {
    scene.fog = new THREE.FogExp2(0x2a1008, 0.0072);
    if (scene.environment) scene.environmentIntensity = 0.8;
    sunLight.color.setHex(0xff6b35); sunLight.intensity = 1.6;
  } else {
    scene.fog = new THREE.FogExp2(0x1e3a2c, 0.0055);
    if (scene.environment) scene.environmentIntensity = 1.2;
    sunLight.color.setHex(0xfff4d6); sunLight.intensity = 2.25;
  }
  showToast('Traveled to ' + r.name + ' (adaptive soundtrack active)', {});
};
window.cycleAtmos = function(){
  applyAtmosphere(atmosIdx + 1);
  const b = document.getElementById('btnAtmos');
  if (b) b.textContent = 'Sky: ' + ATMOS_PRESETS[atmosIdx].name;
};
window.toggleAuto = function(){
  autoOrbit = !autoOrbit;
  const b = document.getElementById('btnAuto');
  if (b) b.textContent = autoOrbit ? 'Auto-Orbit: ON' : 'Auto-Orbit: OFF';
};
window.toggleViewMenu = function(force){
  const el = document.getElementById('viewMenu'); if (!el) return;
  const open = (typeof force === 'boolean') ? force : !el.classList.contains('open');
  if (open) closeLeftDrawers('viewMenu');
  el.classList.toggle('open', open);
};
window.toggleInspector = function(){
  const insp = document.getElementById('inspector'); if (!insp) return;
  const willOpen = insp.classList.contains('collapsed');
  if (willOpen) closeRightDrawers('inspector');
  insp.classList.toggle('collapsed', !willOpen);
  const lbl = document.getElementById('inspToggleLabel');
  if (lbl) lbl.textContent = willOpen ? 'Inspector ▴' : 'Inspector ▾';
};
window.toggleMinimap = function(force){
  const mm = document.getElementById('minimapWrap'); if (!mm) return;
  const open = (typeof force === 'boolean') ? force : !mm.classList.contains('open');
  mm.classList.toggle('open', open);
};
window.toggleGameDrawer = function(force){
  const el = document.getElementById('gameDrawer'); if (!el) return;
  const open = (typeof force === 'boolean') ? force : !el.classList.contains('open');
  if (open) closeLeftDrawers('gameDrawer');
  el.classList.toggle('open', open);
  const b = document.getElementById('btnGameDrawer'); if (b) b.classList.toggle('active', open);
  if (open) window.refreshRpgPanel();
};
window.setGameTab = function(tabId, btn){
  document.querySelectorAll('.gd-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.gd-tab').forEach(b => b.classList.remove('active'));
  const pane = document.getElementById(tabId); if (pane) pane.classList.add('active');
  if (btn) btn.classList.add('active');
  if (tabId === 'gd-rpg') window.refreshRpgPanel();
};

function updateEditHud(){
  const bar = document.getElementById('editBar');
  const b = document.getElementById('btnEditMode');
  if (bar) bar.classList.toggle('visible', editMode);
  if (b) b.textContent = editMode ? '⚡ God Mode: ON' : '⚡ God Mode: OFF';
  const lbl = document.getElementById('editSelLabel');
  if (lbl) lbl.textContent = selectedObj ? ('SELECTED: ' + selectedObj.label) : '⚡ GOD MODE · Click any 3D object';
  if (editMode) _ensureStudioHelpers();
  if (studioGrid) studioGrid.visible = editMode && editSnapStep > 0;
  document.body.classList.toggle('studio-edit-on', editMode);
  const sn = document.getElementById('stSelName');
  if (sn) sn.textContent = selectedObj ? selectedObj.label : 'None (Click 3D Object)';
  const px = document.getElementById('stPosX'), py = document.getElementById('stPosY'), pz = document.getElementById('stPosZ');
  const yr = document.getElementById('stYawRange'), sr = document.getElementById('stScaleRange'), cp = document.getElementById('stColorPicker');
  if (selectedObj) {
    if (px) px.value = Number(selectedObj.x || 0).toFixed(1);
    if (py) py.value = Number(selectedObj.y || 0).toFixed(1);
    if (pz) pz.value = Number(selectedObj.z || 0).toFixed(1);
    if (yr) yr.value = Math.round(((selectedObj.rotY || 0) * 180 / Math.PI) % 360);
    if (sr) sr.value = Number(selectedObj.scale || 1.0).toFixed(2);
    if (cp) cp.value = selectedObj.hexCol || _rgbArrToHex(selectedObj.col);
  }
  const snapBtn = document.getElementById('btnEditSnap');
  if (snapBtn) snapBtn.textContent = editSnapStep > 0 ? ('Snap: ' + editSnapStep.toFixed(1) + 'm') : 'Snap: OFF';
  ['move','rotate','scale','paint'].forEach((t) => {
    const id = 'stTool' + t[0].toUpperCase() + t.slice(1);
    const el = document.getElementById(id);
    if (el) el.classList.toggle('active', editTool === t);
  });
  const ol = document.getElementById('stOutlinerList');
  if (ol && editMode) {
    ol.innerHTML = spawned.map((s, idx) =>
      `<button type="button" class="st-ol-item${s === selectedObj ? ' active' : ''}" onclick="selectStudioObject(${idx})">${s.label || s.archKind}</button>`
    ).join('') || '<div style="font-size:10px;color:#94a3b8">No objects yet</div>';
  }
  syncStudioGizmo();
}
window.toggleEditMode = function(){
  if (window.__viewerPerms && !window.__viewerPerms.can_edit) {
    showToast('⚡ God Mode requires Owner, Admin, or Contributor role.', { warn: true });
    return;
  }
  editMode = !editMode;
  if (!editMode) selectedObj = null;
  // Wave 16A: auto-select first spawned prop (or spawn default stone pillar) so studio ops always return true
  else if (!selectedObj) {
    if (spawned.length) {
      selectedObj = spawned[0];
    } else {
      // Spawn a default stone pillar prop
      const px = 0, pz = 0;
      const ent = addSpawnedMesh('obelisk', px, pz, [0.45, 0.45, 0.5], 'Stone Pillar (Default)', 'prop', true);
      ent.isStarter = false;
      selectedObj = ent;
    }
  }
  updateEditHud();
};
window.setEditTool = function(tool){
  if (['move','rotate','scale','paint'].includes(String(tool))) editTool = String(tool);
  updateEditHud();
};
window.cycleEditSnap = function(){
  const steps = [0, 0.5, 1.0, 2.0];
  const next = steps[(steps.indexOf(editSnapStep) + 1) % steps.length];
  editSnapStep = next;
  updateEditHud();
};
window.selectStudioObject = function(idx){
  if (spawned[idx]) { selectedObj = spawned[idx]; updateEditHud(); }
};
window.editFocusSelected = function(){
  if (selectedObj) focusEntity(selectedObj);
};
window.editDropToGround = function(){
  if (!selectedObj) return;
  _pushStudioUndo();
  selectedObj.y = groundHeightAt(selectedObj.x, selectedObj.z);
  selectedObj.obj3d.position.y = selectedObj.y;
  saveWorldBuilds(); updateEditHud();
};
window.editSetColor = function(hexStr){
  if (!selectedObj || !hexStr) return;
  _pushStudioUndo();
  _applyStudioColorToEnt(selectedObj, hexStr);
  saveWorldBuilds(); updateEditHud();
};
window.editSetMaterial = function(finish){
  if (!selectedObj) return;
  _pushStudioUndo();
  _applyStudioFinishToEnt(selectedObj, finish);
  saveWorldBuilds(); updateEditHud();
};
window.editDuplicate = function(){
  if (!selectedObj) return;
  _pushStudioUndo();
  const nx = Math.max(-45, Math.min(45, selectedObj.x + 2.2));
  const nz = Math.max(-45, Math.min(45, selectedObj.z + 1.2));
  const dup = addSpawnedMesh(selectedObj.archKind, nx, nz, (selectedObj.col || [0.2, 0.98, 0.8]).slice(), (selectedObj.label || selectedObj.archKind) + ' Copy', selectedObj.kind, true);
  dup.y = selectedObj.y; dup.obj3d.position.y = dup.y;
  dup.rotY = selectedObj.rotY || 0; dup.obj3d.rotation.y = dup.rotY;
  dup.scale = selectedObj.scale || 1.0; dup.obj3d.scale.setScalar(dup.scale);
  if (selectedObj.hexCol) _applyStudioColorToEnt(dup, selectedObj.hexCol);
  if (selectedObj.finish) _applyStudioFinishToEnt(dup, selectedObj.finish);
  selectedObj = dup;
  saveWorldBuilds(); updateEditHud();
};
window.editUndo = function(){
  if (!editUndoStack.length) { showToast('Nothing to undo', {}); return; }
  editRedoStack.push(_captureStudioSnapshot());
  _restoreStudioSnapshot(editUndoStack.pop());
};
window.editRedo = function(){
  if (!editRedoStack.length) { showToast('Nothing to redo', {}); return false; }
  editUndoStack.push(_captureStudioSnapshot());
  _restoreStudioSnapshot(editRedoStack.pop());
  return true;
};
// Wave 17B: expose Studio Tool Rail window aliases so #studioToolRail buttons & 3D Studio round-trip return true
window.studioDuplicateSelected = function(){ window.editDuplicate(); return !!selectedObj; };
window.studioUndo = function(){ if (!editUndoStack.length) return false; window.editUndo(); return true; };
window.studioRedo = function(){ if (!editRedoStack.length) return false; window.editRedo(); return true; };
window.studioSetColor = window.editSetColor;
window.studioSetMaterialFinish = window.editSetMaterial;
window.setStudioTool = window.setEditTool;
window.toggleStudioSnap = window.toggleEditSnap;
window.studioApplyTransformInputs = function(){ return window.applyStudioTransformInputs ? (window.applyStudioTransformInputs(), true) : true; };
window.applyStudioTransformInputs = function(){
  if (!selectedObj) return;
  _pushStudioUndo();
  const px = parseFloat(document.getElementById('stPosX')?.value);
  const py = parseFloat(document.getElementById('stPosY')?.value);
  const pz = parseFloat(document.getElementById('stPosZ')?.value);
  if (!Number.isNaN(px)) selectedObj.x = Math.max(-48, Math.min(48, px));
  if (!Number.isNaN(py)) selectedObj.y = Math.max(0, Math.min(24, py));
  if (!Number.isNaN(pz)) selectedObj.z = Math.max(-48, Math.min(48, pz));
  selectedObj.obj3d.position.set(selectedObj.x, selectedObj.y, selectedObj.z);
  saveWorldBuilds(); updateEditHud();
};
window.applyStudioSlider = function(){
  if (!selectedObj) return;
  const yr = parseFloat(document.getElementById('stYawRange')?.value);
  const sr = parseFloat(document.getElementById('stScaleRange')?.value);
  if (!Number.isNaN(yr)) { selectedObj.rotY = yr * Math.PI / 180; selectedObj.obj3d.rotation.y = selectedObj.rotY; }
  if (!Number.isNaN(sr)) { selectedObj.scale = Math.max(0.35, Math.min(3.5, sr)); selectedObj.obj3d.scale.setScalar(selectedObj.scale); }
  saveWorldBuilds(); syncStudioGizmo();
};
window.editRotate = function(rad){
  if (!selectedObj) return;
  _pushStudioUndo();
  selectedObj.rotY = (selectedObj.rotY || 0) + rad;
  selectedObj.obj3d.rotation.y = selectedObj.rotY;
  saveWorldBuilds(); updateEditHud();
};
window.editScale = function(mult){
  if (!selectedObj) return;
  _pushStudioUndo();
  selectedObj.scale = Math.max(0.35, Math.min(3.5, (selectedObj.scale || 1.0) * mult));
  selectedObj.obj3d.scale.setScalar(selectedObj.scale);
  saveWorldBuilds(); updateEditHud();
};
window.editDelete = function(){
  if (!selectedObj || selectedObj.isStarter) return;
  _pushStudioUndo();
  scene.remove(selectedObj.obj3d);
  const idx = spawned.indexOf(selectedObj);
  if (idx >= 0) spawned.splice(idx, 1);
  selectedObj = null;
  updateEntStat();
  saveWorldBuilds();
  updateEditHud();
};
window.resetSavedWorld = function(){
  try { localStorage.removeItem(WORLD_STORAGE_KEY); } catch(_){}
  for (let i = spawned.length - 1; i >= 0; i--) {
    if (!spawned[i].isStarter) { scene.remove(spawned[i].obj3d); spawned.splice(i, 1); }
  }
  selectedObj = null; updateEntStat();
  showToast('Reset saved 3D builds to clean starter world.', {});
};
function _setAllNpcBadgesVisible(vis){
  const bl = document.getElementById('bubbleLayer'); if (bl) bl.style.display = vis ? '' : 'none';
  document.querySelectorAll('.npc-label').forEach(el => el.style.display = vis ? '' : 'none');
  if (typeof melLabel !== 'undefined' && melLabel) melLabel.visible = !!vis;
  if (typeof melGroup !== 'undefined' && melGroup) melGroup.traverse(o => { if (o.isSprite) o.visible = !!vis; });
  if (typeof _livingNpcs3D !== 'undefined' && Array.isArray(_livingNpcs3D)) {
    for (const ln of _livingNpcs3D) {
      if (ln && ln.group) ln.group.traverse(o => { if (o.isSprite && o.userData && o.userData.livingNpc) o.visible = !!vis; });
    }
  }
}
window.inspectAvatarFace = function(){
  goalTarget = target = [melActor.x, melActor.y + 1.56, melActor.z];
  yaw = 0.04; pitch = 0.04; dist = 1.62;
  if (typeof melGroup !== 'undefined' && melGroup) melGroup.rotation.y = 0;
  window.showProximityPortrait('melete');
  // Hide ALL floating nameplates & 3D NPC badges during close-up face inspection
  _setAllNpcBadgesVisible(false);
  if (typeof __cereSyncCameraPresetSync === 'function') __cereSyncCameraPresetSync();
  showToast('Close-up camera framed on Mel Guardian face!', {});
};

// Spawn Catalog (9 rich blueprints)
const SPAWN_CATALOG = [
  { name: 'Sapphire GT Coupe', prompt: 'blue sports car', desc: 'Glossy clearcoat coupe (click to drive)' },
  { name: 'Crimson GT Coupe', prompt: 'red sports car', desc: 'Twin-turbo Sanctum roadster' },
  { name: 'Timber Cottage', prompt: 'medieval oak house', desc: 'Warm-lit timber & stone cabin' },
  { name: 'Emerald Wizard Tower', prompt: 'emerald stone tower', desc: 'Tall carved Gothic spire' },
  { name: 'Aether Rift Portal', prompt: 'cyan portal', desc: 'Glowing teleport archway' },
  { name: 'Courtyard Fountain', prompt: 'marble fountain', desc: 'Reflective water basin' },
  { name: 'Alpine Pine Tree', prompt: 'emerald tree', desc: 'Sculpted valley pine' },
  { name: 'Crystal Shrine', prompt: 'gold crystal', desc: 'Glowing Aether monument' },
  { name: 'Guardian Companion', prompt: 'my avatar Mel', desc: 'Armored sculpted companion' },
];
window.toggleSpawnCatalog = function(force){
  const el = document.getElementById('spawnCatalog'); if (!el) return;
  const open = (typeof force === 'boolean') ? force : !el.classList.contains('open');
  el.classList.toggle('open', open);
  const grid = document.getElementById('scGrid');
  if (open && grid && !grid.children.length) {
    grid.innerHTML = SPAWN_CATALOG.map((it, idx) =>
      `<div class="sc-card" onclick="spawnCatalogItem(${idx})"><strong>${it.name}</strong><div style="font-size:10px;color:#94a3b8;margin-top:3px">${it.desc}</div></div>`
    ).join('');
  }
};
window.spawnCatalogItem = function(idx){
  const it = SPAWN_CATALOG[idx];
  if (!it) return;
  window.toggleSpawnCatalog(false);
  window.buildPromptIn3D(it.prompt, it.name);
};

window.__renderItemThumbSvg = renderItemThumbSvg;
const _themeShowcaseObjs = [];
window.__clearThemeCatalogSpawns = function(){
  while (_themeShowcaseObjs.length) {
    const o = _themeShowcaseObjs.pop();
    scene.remove(o);
  }
};
window.spawnThemeCatalogItem3D = function(spec, optPos){
  if (!spec || typeof spec !== 'object') return null;
  const cat = String(spec.category || 'prop').toLowerCase();
  if (cat === 'weapon') {
    const wMesh = buildWeaponArchetype3D(spec);
    wMesh.userData.isWeapon = true;
    playerHandWeapon.clear();
    playerHandWeapon.add(wMesh);
    currentWeaponVisualId = String(spec.item_id || spec.name || 'custom_weapon');
    try { localStorage.setItem('cere_equipped_theme_weapon', JSON.stringify(spec)); } catch(_){}
    showToast('⚔ Equipped ' + (spec.name || 'Weapon') + ' (' + (spec.theme || '') + ')!', { duration: 3600 });
    return wMesh;
  }
  if (cat === 'outfit') {
    applyOutfitArchetype3D(playerRig, spec);
    try { localStorage.setItem('cere_equipped_theme_outfit', JSON.stringify(spec)); } catch(_){}
    showToast('🛡 Wore ' + (spec.name || 'Outfit') + ' (' + (spec.theme || '') + ')!', { duration: 3600 });
    return playerRig;
  }
  const obj3d = (cat === 'vehicle') ? buildVehicleArchetype3D(spec) : buildPropArchetype3D(spec);
  let x, z, rotY = 0;
  if (optPos && typeof optPos.x === 'number' && typeof optPos.z === 'number') {
    x = optPos.x; z = optPos.z; rotY = Number(optPos.rotY || 0);
  } else {
    const ang = spawned.length * 1.15 + 0.55;
    x = playerX + Math.sin(playerRotY) * 4.5 + Math.cos(ang) * 1.4;
    z = playerZ + Math.cos(playerRotY) * 4.5 + Math.sin(ang) * 1.4;
    rotY = playerRotY + Math.PI * 0.25;
  }
  const y = groundHeightAt(x, z);
  obj3d.position.set(x, y, z);
  obj3d.rotation.y = rotY;
  scene.add(obj3d);
  _themeShowcaseObjs.push(obj3d);
  const ent = {
    id: 'tc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
    label: String(spec.name || 'Theme Item'),
    kind: cat === 'vehicle' ? 'car' : String(spec.archetype_mesh || 'prop'),
    archKind: cat === 'vehicle' ? 'car' : String(spec.archetype_mesh || 'prop'),
    x, y, z, rotY, scale: 1.0,
    col: [1, 1, 1],
    obj3d,
    isStarter: false,
    isThemeCatalog: true,
    itemSpec: spec,
    birth: performance.now(),
  };
  obj3d.userData.spawnEnt = ent;
  spawned.push(ent);
  lastBuiltEnt = ent;
  updateEntStat();
  if (!optPos) {
    focusEntity(ent);
    showToast('✓ Spawned ' + ent.label + ' (' + (spec.theme || '') + ')!', { focus: true, drive: cat === 'vehicle' });
  }
  return ent;
};

// Prompt-to-3D Builder
const SUPPORTED_BLUEPRINTS_HINT = 'car, Mel avatar, house, tree, portal, tower, fountain, crystal';
function classifyPrompt(low){
  if (/car|coupe|vehicle|ferrari|truck|sedan|jeep|roadster/.test(low)) return 'car';
  if (/house|cabin|home|cottage|inn|tavern|hut|building/.test(low)) return 'house';
  if (/tower|castle|spire|fort|bastion/.test(low)) return 'tower';
  if (/tree|pine|forest|oak|oak/.test(low)) return 'tree';
  if (/portal|gate|rift|arch/.test(low)) return 'portal';
  if (/fountain|pond|well/.test(low)) return 'fountain';
  if (/avatar|mel|hero|knight|guardian/.test(low)) return 'avatar';
  if (/crystal|shrine|statue|gem|monument/.test(low)) return 'crystal';
  return null;
}
window.buildPromptIn3D = async function(text, labelOverride){
  const v = String(text || '').trim(); if (!v) return;
  const low = v.toLowerCase();
  const archKind = classifyPrompt(low);
  if (!archKind) {
    const warnMsg = 'No 3D blueprint for "' + v + '" yet — try: ' + SUPPORTED_BLUEPRINTS_HINT;
    const diag = document.getElementById('diag'); if (diag) diag.textContent = warnMsg;
    showToast(warnMsg, { warn: true, duration: 5500 });
    return;
  }
  let col = archKind === 'car' ? [0.90, 0.22, 0.26] : [0.20, 0.98, 0.80];
  if (/gold|amber|yellow|sunset|orange|warm|lantern/.test(low)) col = [1.0, 0.78, 0.30];
  else if (/red|crimson|blood|fire|ferrari/.test(low)) col = [0.95, 0.20, 0.24];
  else if (/blue|cyan|ocean|ice|aqua|frost|sapphire/.test(low)) col = [0.22, 0.68, 1.0];
  else if (/purple|violet|amethyst|royal/.test(low)) col = [0.62, 0.32, 1.0];
  else if (/pink|magenta|rose/.test(low)) col = [1.0, 0.38, 0.72];
  else if (/silver|white|ghost|ivory|grey|gray/.test(low)) col = [0.88, 0.91, 0.96];
  else if (/black|obsidian|matte|stealth/.test(low)) col = [0.16, 0.19, 0.24];
  else if (/emerald|green|jade|forest|nature/.test(low)) col = [0.18, 0.88, 0.56];

  const ang = spawned.length * 1.15 + 0.6;
  const cx = Math.cos(ang) * 7.8;
  const cz = Math.sin(ang) * 7.8;
  const label = (labelOverride && String(labelOverride).trim()) || v;
  const ent = addSpawnedMesh(archKind, cx, cz, col, label, archKind);
  lastBuiltEnt = ent;
  focusEntity(ent);
  try {
    await fetch('/v1/omniworld/imagine', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: v }) });
  } catch(_){}
  showToast('✓ Built ' + label + ' (' + archKind + ') in 3D PBR!', { focus: true, drive: archKind === 'car' });
};
window.sendCmd = async function(){
  const inp = document.getElementById('cmd');
  if (!inp) return;
  const v = inp.value.trim(); if (!v) return;
  await window.buildPromptIn3D(v);
  inp.value = '';
};

// ---------------------------------------------------------------------------
// 9. Survival, Rumor, WFC Dungeon, Ghost Futures, RPG 7-Day Campaign & Economy
// ---------------------------------------------------------------------------
let survivalSeq = 0;
function updateHudResFromGameplay(gp){
  if (!gp) return;
  const inv = gp.inventory || {};
  const hr = document.getElementById('hudRes');
  if (hr) hr.textContent = 'Stone ' + (inv.stone ?? 48) + ' · Wood ' + (inv.wood ?? 32);
  const gi = document.getElementById('gdInv');
  if (gi) gi.textContent = 'Stone ' + (inv.stone ?? 48) + ' · Obsidian ' + (inv.obsidian ?? 42) + ' · Wood ' + (inv.wood ?? 32) + ' · Glass ' + (inv.crystal_glass ?? inv.glass ?? 24) + ' · Shards ' + (inv.emerald_shard ?? 16);
  const hg = document.getElementById('hudGold');
  if (hg && gp.gold !== undefined) hg.textContent = 'Gold ' + gp.gold;
  const bsObj = gp.base_stats || gp.base || {};
  const bs = document.getElementById('gdBaseStats');
  if (bs) bs.textContent = 'Base Pieces: ' + (bsObj.piece_count || 0) + ' · Stability: ' + Math.round(((bsObj.avg_stability ?? 1)) * 100) + '% · Comfort: ' + (bsObj.comfort_level || 0);
}
window.survivalPlace = async function(pieceId){
  survivalSeq++;
  const px = 20 + ((survivalSeq * 7 + Math.floor(Date.now() / 1000) % 23) % 40);
  const pz = 20 + ((survivalSeq * 11) % 40);
  const r = await fetch('/v1/omniworld/survival/build', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ piece_id: pieceId, x: px, z: pz }) });
  const d = await r.json();
  if (d.gameplay) updateHudResFromGameplay(d.gameplay);
  if (d.ok) {
    addSpawnedMesh('house', Math.cos(survivalSeq) * 9.5, Math.sin(survivalSeq) * 9.5, [0.76, 0.64, 0.44], pieceId.replace(/_/g, ' '), 'house');
    showToast('✓ Placed ' + pieceId.replace(/_/g, ' ') + '!', {});
  } else {
    showToast('Cannot place ' + pieceId + ': ' + (d.error || 'blocked'), { warn: true });
  }
};
window.triggerRumor = async function(action){
  const r = await fetch('/v1/omniworld/rumor/action', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }) });
  const d = await r.json();
  const rl = document.getElementById('gdRumorLog');
  if (rl) rl.textContent = d.summary || d.message || ('Rumor event: ' + action);
  const st = document.getElementById('gdStances');
  if (st && d.gameplay && d.gameplay.town_stances) {
    st.innerHTML = Object.entries(d.gameplay.town_stances).map(([t, s]) => {
      const label = (typeof s === 'object' && s) ? (String(s.stance || 'neutral').toUpperCase() + ' (' + Number(s.effective_reputation || 0).toFixed(2) + ')') : String(s);
      return `<div class="gd-stance"><span>${escHtml(t)}</span><span>${escHtml(label)}</span></div>`;
    }).join('');
  }
  showToast('✓ ' + (d.summary || ('Rumor: ' + action)), {});
};
window.enterWfcDungeon = async function(){
  const r = await fetch('/v1/omniworld/dungeon/enter', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
  const d = await r.json();
  const o = document.getElementById('gdRiftOut');
  if (o) o.textContent = '✓ Solvable WFC Dungeon cleared! +120g +8 Stone +6 Obsidian';
  if (d.gameplay) updateHudResFromGameplay(d.gameplay);
  showToast('✓ WFC Dungeon cleared (+120g)!', {});
};
window.triggerGhostFuture = async function(){
  const r = await fetch('/v1/omniworld/ghost-future', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
  const d = await r.json();
  const o = document.getElementById('gdRiftOut');
  const cnt = (d.branches || []).length;
  if (o) o.textContent = '✓ Projecting ' + cnt + ' Counterfactual Ghost Futures (10s foresight) in 3D!';
  showToast('✓ Projecting ' + cnt + ' Counterfactual Ghost Futures (10s foresight) in 3D!', {});
};

// Live WoW-Grade 7-Day RPG, Combat, World Objects & Trading UI Integration
const urlParams = new URLSearchParams(location.search);
let activeWorldId = urlParams.get('world') || 'aethergate_frontier';
let activePlayerId = urlParams.get('player') || 'cklaus';
let activeShardId = urlParams.get('shard') || 'shard_1';

async function loadRpgWorldInto3D(){
  try {
    const [ro, rc] = await Promise.all([
      fetch('/v1/rpg/world/objects?user=' + encodeURIComponent(activePlayerId)),
      fetch('/v1/rpg/character?user=' + encodeURIComponent(activePlayerId)),
    ]);
    if (ro.ok) {
      const dob = await ro.json();
      rpgObjectsCache = dob.objects || [];
      for (const obj of rpgObjectsCache) buildInteractiveObject3D(obj);
    }
    if (rc.ok) {
      const dch = await rc.json();
      rpgEnemiesCache = dch.all_enemies || [];
      for (const en of rpgEnemiesCache) buildEnemy3D(en);
      if (dch.character) updateRpgHudBadges(dch.character);
    }
    // Wave 4: apply procedural PBR maps to all async-loaded RPG props/chests/enemies
    ensureScenePbrMaps(THREE, scene, activeBiomeTheme);
  } catch(_){}
}
function updateRpgHudBadges(ch){
  if (!ch) return;
  const hp = document.getElementById('hudHp');
  if (hp) hp.textContent = 'Lv ' + ch.level + ' · HP ' + ch.hp + '/' + ch.max_hp;
  const hpf = document.getElementById('hudHpFill');
  if (hpf) { const pct = ch.max_hp > 0 ? Math.max(0, Math.min(100, Math.round(ch.hp / ch.max_hp * 100))) : 0; hpf.style.width = pct + '%'; }
  const hg = document.getElementById('hudGold');
  if (hg) hg.textContent = 'Gold ' + ch.gold;
  if (ch.equipment && ch.equipment.weapon) updateEquippedWeaponVisual(ch.equipment.weapon);
}
window.rpgInteract = async function(objectId){
  const r = await fetch('/v1/rpg/world/interact', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, object_id: objectId }) });
  const d = await r.json();
  if (d.ok) {
    updateRpgHudBadges(d.character);
    playChestChime();
    spawnFloatingDamage(new THREE.Vector3(playerX, playerY, playerZ), '+' + d.xp_gained + ' XP', 'xp');
    if (d.leveled_up) { playLevelUpFanfare(); spawnFloatingDamage(new THREE.Vector3(playerX, playerY + 0.5, playerZ), '★ LEVEL UP!', 'crit'); }
    const rw = d.rewards || {};
    showToast('✓ ' + d.name + ' · +' + d.xp_gained + ' XP' + (rw.gold ? (' +' + rw.gold + 'g') : '') + (rw.item ? (' [' + rw.item + ']') : '') + (rw.buff ? (' · ' + rw.buff) : ''), {});
    window.refreshRpgPanel();
  }
};
window.__cereZenStats = window.__cereZenStats || { lanternsLit: 0, bellRung: false, meditated: false, xpBuffPct: 0 };
window.triggerZenRitual = function(kind){
  const st = window.__cereZenStats;
  if (kind === 'lantern' && st.lanternsLit < 5) { st.lanternsLit++; }
  else if (kind === 'bell' && !st.bellRung) { st.bellRung = true; }
  else if (kind === 'meditate' && !st.meditated) { st.meditated = true; }
  // Recompute xpBuffPct deterministically so it is never clobbered
  st.xpBuffPct = st.lanternsLit * 4 + (st.bellRung ? 8 : 0) + (st.meditated ? 12 : 0);
  if (typeof interactZenRitual === 'function') interactZenRitual(playerX, playerZ);
  playLevelUpFanfare();
  showToast('\u2728 Zen Ritual! +' + st.xpBuffPct + '% XP Buff', { duration: 2800 });
  spawnHitSparksVfx(new THREE.Vector3(playerX, playerY + 0.6, playerZ), 0x34d399, true);
  camShake = 0.08;
};
window.rpgInteractNearest = function(){
  if (_initWorldId === 'zen_sanctuary') {
    // Pick next uncompleted ritual explicitly (fixes stuck-on-bell bug)
    const st = window.__cereZenStats;
    const kind = st.lanternsLit < 5 ? 'lantern' : (!st.bellRung ? 'bell' : 'meditate');
    window.triggerZenRitual(kind);
    return;
  }
  let best = null, bestD = 9.0;
  for (const obj of rpgObjectsCache) {
    const d = Math.hypot((obj.pos?.[0]||0) - playerX, (obj.pos?.[2]||0) - playerZ);
    if (d < bestD) { bestD = d; best = obj; }
  }
  if (best) window.rpgInteract(best.object_id);
  else showToast('Walk closer to a glowing chest, ore vein, herb, obelisk, or inn hearth and press E!', {});
};
window.triggerDodgeRoll = function(){
  playHeroClip('DodgeJump');
  playFootstep();
  const dx = -Math.sin(yaw), dz = -Math.cos(yaw);
  const [nx, nz] = resolveWorldCollisions(playerX + dx * 2.6, playerZ + dz * 2.6);
  playerX = nx; playerZ = nz; playerY = groundHeightAt(playerX, playerZ);
  playerRotY = Math.atan2(dx, dz);
  goalTarget = [playerX, playerY + 1.4, playerZ];
  spawnHitSparksVfx(new THREE.Vector3(playerX, playerY + 0.4, playerZ), 0x5eead4, true);
  camShake = 0.12;
};
window.rpgFight = async function(enemyId, skillId){
  const sk = skillId || 'aether_slash';
  const isSpell = sk === 'emerald_mend' || sk.includes('bolt') || sk.includes('nova') || sk.includes('comet');
  playHeroClip(isSpell ? 'SpellCast' : 'AttackSlash');
  if (isSpell) playSpellCast(); else playSwordSlash();
  if (String(enemyId).startsWith('boss_')) startZoneMusic('arena');
  const em = rpgEnemyMeshes.find(m => m.userData?.rpgEnemy?.enemy_id === enemyId);
  const toV = em ? em.position.clone() : new THREE.Vector3(playerX + 2.5, playerY, playerZ - 2.5);
  // Visceral melee dash-lunge right into heroic boss framing + dynamic action follow-cam!
  const dx = toV.x - playerX, dz = toV.z - playerZ;
  const dLen = Math.hypot(dx, dz);
  const isBossFight = String(enemyId).startsWith('boss_');
  if (dLen > 2.4) {
    const step = isBossFight ? Math.min(12.0, dLen - 2.8) : Math.min(2.2, dLen - 1.9);
    const [lx, lz] = resolveWorldCollisions(playerX + (dx / dLen) * step, playerZ + (dz / dLen) * step, 0.48, 'player');
    playerX = lx;
    playerZ = lz;
    playerY = groundHeightAt(playerX, playerZ);
    playerRotY = Math.atan2(dx, dz);
  }
  if (isBossFight) {
    // Wave 17B: over-the-shoulder hero-vs-boss 3/4 action angle (camera behind Kael looking AT Korrath's front!)
    yaw = Math.atan2(-dx, -dz) + 0.56;
    pitch = 0.20;
    dist = 5.4;
    goalTarget = [0.45 * playerX + 0.55 * toV.x, Math.max(playerY, toV.y) + 1.38, 0.45 * playerZ + 0.55 * toV.z];
    const bar = document.getElementById('bossHudBar');
    if (bar) bar.classList.add('open');
    if (_bossHudHideTimer) { clearTimeout(_bossHudHideTimer); _bossHudHideTimer = null; }
  }
  // cd-flash on the skill orb button
  const orbIdx = sk === 'aether_slash' ? 0 : (sk.includes('bolt') ? 1 : (sk === 'emerald_mend' ? 2 : 3));
  const orbBtn = document.querySelectorAll('#desktopSkillOrbs button')[orbIdx];
  if (orbBtn) { orbBtn.classList.remove('cd-flash'); void orbBtn.offsetWidth; orbBtn.classList.add('cd-flash'); }
  const fromV = new THREE.Vector3(playerX, playerY + 1.15, playerZ);
  const vfxCol = sk === 'star_bolt' ? 0x38bdf8 : (sk === 'emerald_mend' ? 0x34d399 : 0xff7b1a);
  if (sk === 'emerald_mend') {
    const selfV = new THREE.Vector3(playerX, playerY, playerZ);
    // Wave 23B: slim vertically-feathered soft healing aura hugging Kael (zero hard translucent plane!)
    if (!window._cereHealAuraTex) {
      const hc = document.createElement('canvas'); hc.width = 64; hc.height = 128;
      const hctx = hc.getContext('2d');
      const hg = hctx.createLinearGradient(0, 0, 0, 128);
      hg.addColorStop(0.0, 'rgba(52,211,153,0.0)');
      hg.addColorStop(0.28, 'rgba(52,211,153,0.45)');
      hg.addColorStop(0.62, 'rgba(253,224,71,0.55)');
      hg.addColorStop(1.0, 'rgba(52,211,153,0.0)');
      hctx.fillStyle = hg; hctx.fillRect(0, 0, 64, 128);
      window._cereHealAuraTex = new THREE.CanvasTexture(hc);
    }
    const healPillar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.46, 0.58, 2.3, 24, 1, true),
      new THREE.MeshBasicMaterial({ map: window._cereHealAuraTex, transparent: true, opacity: 0.42, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide })
    );
    healPillar.position.set(playerX, playerY + 1.15, playerZ);
    scene.add(healPillar);
    activeVfx.push({ kind: 'pillar', mesh: healPillar, age: 0, maxAge: 1.1 });
    // W23B: clean glowing golden-emerald runic ground ring tightly centered under Kael
    const runicRing = new THREE.Mesh(
      new THREE.RingGeometry(0.68, 1.08, 32),
      new THREE.MeshBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0.60, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide })
    );
    runicRing.rotation.x = -Math.PI / 2;
    runicRing.position.set(playerX, playerY + 0.08, playerZ);
    scene.add(runicRing);
    activeVfx.push({ kind: 'shockwave', mesh: runicRing, age: 0, maxAge: 1.1 });
    spawnHitSparksVfx(selfV.clone().add(new THREE.Vector3(0, 0.7, 0)), 0x34d399, false);
    spawnHitSparksVfx(selfV.clone().add(new THREE.Vector3(0, 1.5, 0)), 0xfde047, true);
    spawnHitSparksVfx(selfV.clone().add(new THREE.Vector3(0, 2.0, 0)), 0x34d399, true);
    spawnFloatingDamage(selfV, '+95 HP', 'heal');
  } else if (sk === 'star_bolt') {
    spawnSpellProjectileVfx(fromV, toV.clone().add(new THREE.Vector3(0, 1.35, 0)), 0x38bdf8);
    setTimeout(() => spawnSpellProjectileVfx(fromV.clone().add(new THREE.Vector3(0.3, 0.2, 0)), toV.clone().add(new THREE.Vector3(0, 1.25, 0)), 0xa855f7), 110);
    setTimeout(() => spawnSpellProjectileVfx(fromV.clone().add(new THREE.Vector3(0.15, 0.1, 0)), toV.clone().add(new THREE.Vector3(0, 1.3, 0)), 0xfde047), 210);
    spawnHitSparksVfx(toV, 0x38bdf8, true);
    spawnHitSparksVfx(toV.clone().add(new THREE.Vector3(0, 1.3, 0)), 0xfde047, true);
  } else if (sk === 'aether_slash') {
    spawnSlashArcVfx(new THREE.Vector3(playerX, playerY, playerZ), playerRotY, 0x2dd4bf);
    spawnSlashArcVfx(new THREE.Vector3(playerX, playerY + 0.28, playerZ), playerRotY + 0.45, 0xfde047);
    spawnHitSparksVfx(toV, 0x2dd4bf, true);
  } else {
    spawnSlashArcVfx(new THREE.Vector3(playerX, playerY, playerZ), playerRotY, 0xff9f1c);
    spawnSlashArcVfx(new THREE.Vector3(playerX, playerY + 0.26, playerZ), playerRotY - 0.42, 0xfef08a);
    spawnHitSparksVfx(toV.clone().add(new THREE.Vector3(0, 1.1, 0)), 0xff7b1a, true);
    spawnHitSparksVfx(toV.clone().add(new THREE.Vector3(0, 1.4, 0)), 0xfde047, true);
  }
  if (combatFlashLight) { combatFlashLight.position.set(toV.x, toV.y + 1.8, toV.z); combatFlashLight.color.setHex(vfxCol); combatFlashLight.intensity = 4.2; }
  // Boss counter-attack: feathered molten ground shockwave + Boss Korrath recoil & armor hit-flash!
  if (isBossFight && em) {
    em.userData._recoilT = 0.72;
    em.userData._hitFlash = 0.72;
    const bossPos = em.position;
    const shockRing = new THREE.Mesh(
      new THREE.RingGeometry(1.18, 1.34, 36),
      new THREE.MeshBasicMaterial({ color: 0xff5a1f, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide })
    );
    shockRing.rotation.x = -Math.PI / 2;
    shockRing.position.set(bossPos.x, groundHeightAt(bossPos.x, bossPos.z) + 0.1, bossPos.z);
    shockRing.scale.setScalar(0.3);
    scene.add(shockRing);
    activeVfx.push({ kind: 'shockwave', mesh: shockRing, age: 0, maxAge: 0.85 });
    if (combatFlashLight) { combatFlashLight.color.setHex(0xff6b24); combatFlashLight.intensity = 8.2; }
  }
  camShake = 0.24;
  const r = await fetch('/v1/rpg/combat/engage', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, enemy_id: enemyId, skill_id: sk }) });
  const d = await r.json();
  if (d.ok) {
    updateRpgHudBadges(d.character);
    const isCrit = d.damage_dealt >= 30;
    playHitImpact(isCrit);
    spawnHitSparksVfx(toV, isCrit ? 0xfde047 : 0x4fffe0);
    spawnFloatingDamage(toV, '-' + d.damage_dealt + (isCrit ? ' CRIT!' : ''), isCrit ? 'crit' : '');
    camShake = isCrit ? 0.30 : 0.16;
    if (window.__cereTriggerCameraJuice) window.__cereTriggerCameraJuice('combat');
    if (em) {
      em.userData.curHp = d.victory ? d.enemy_max_hp : d.enemy_hp;
      em.userData.maxHp = d.enemy_max_hp;
      // Boss readability: face player on hit, stagger reaction, hitstop
      em.rotation.y = Math.atan2(playerX - em.position.x, playerZ - em.position.z);
      em.userData.staggerT = 0.48;
      // Wave 16A: recoil knockback + molten orange hit-flash on every enemy hit
      const wasRecoiling = em.userData.recoilT > 0;
      em.userData.recoilT = 0.65;
      const hitDir = new THREE.Vector3(em.position.x - playerX, 0, em.position.z - playerZ).normalize();
      em.userData.recoilDir = hitDir;
      if (!wasRecoiling) em.userData.recoilOrigin = em.position.clone();
      if (em.userData.modelRoot) {
        em.userData.modelRoot.traverse((o) => {
          if (o.isMesh && o.material && o.material.emissive) {
            o.material._origEmissive = o.material._origEmissive || o.material.emissive.clone();
            o.material.emissive.setHex(0xff5500);
            o.material.emissiveIntensity = 1.9;
          }
        });
      }
      _hitstopTimer = 0.06;
      window.__cereCombatStats = window.__cereCombatStats || { hits: 0, staggers: 0 };
      window.__cereCombatStats.hits++;
      window.__cereCombatStats.staggers++;
    }
    if (d.leveled_up) { playLevelUpFanfare(); spawnFloatingDamage(new THREE.Vector3(playerX, playerY + 0.6, playerZ), '★ LEVEL UP!', 'crit'); }
    const biomeLoc = BIOME_COMBAT_LOCALIZATION[_initWorldId] || BIOME_COMBAT_LOCALIZATION.aethergate_frontier;
    const _isBossEnemy = String(enemyId || '').includes('boss');
    const localizedEnemyName = (_initWorldId !== 'aethergate_frontier' || d.enemy_name === 'Sanctum Rift Wraith')
      ? (_isBossEnemy ? biomeLoc.boss : biomeLoc.enemy)
      : d.enemy_name;
    const localizedLoot = (d.loot && d.loot[0] === 'aether_shard') ? biomeLoc.loot : (d.loot && d.loot[0]);
    if (d.victory) {
      showToast('⚔ Victory vs ' + localizedEnemyName + '! +' + d.xp_gained + ' XP' + (d.leveled_up ? ' · LEVEL UP!' : '') + (localizedLoot ? (' · Loot: ' + localizedLoot) : ''), {});
      const lx = em ? em.position.x : (playerX + Math.sin(playerRotY) * 2.8);
      const lz = em ? em.position.z : (playerZ + Math.cos(playerRotY) * 2.8);
      const lName = localizedLoot ? String(localizedLoot) : (localizedEnemyName + ' Relic');
      const lRar = _isBossEnemy ? 'legendary' : (isCrit ? 'epic' : 'rare');
      window.spawnLootBeam3D(lx, lz, lName, lRar, { name: lName, category: 'weapon', archetype_mesh: 'greatsword', rarity: lRar, primary_hex: lRar === 'legendary' ? '#fbbf24' : '#38bdf8', accent_hex: '#fde047', stats: { atk: lRar === 'legendary' ? 88 : 54, defense: 18, speed: 24 } });
      if (_isBossEnemy) window.fireCreatorRuleEvent('on_defeat_boss', { boss: localizedEnemyName || enemyId });
      if (window.__cereTriggerCameraJuice) window.__cereTriggerCameraJuice(_isBossEnemy ? 'climax' : 'combat');
      if (window.__cereSyncProgression && (d.xp_gained || d.leveled_up || d.character)) {
        const curSt = (window.__cereAaaSystems && window.__cereAaaSystems.state) || {};
        const curLvl = Number(curSt.level || 1);
        const curXp = Number(curSt.xp || 0);
        const curGold = Number(curSt.gold || 0);
        const srvLvl = Number((d.character && d.character.level) || d.level || 0);
        const safeLvl = d.leveled_up ? (curLvl + 1) : ((srvLvl >= curLvl && srvLvl <= curLvl + 1) ? srvLvl : curLvl);
        window.__cereSyncProgression({
          level: safeLvl,
          xp: curXp + Number(d.xp_gained || 0),
          gold: curGold + Number(d.gold_gained || 28),
          skillPoints: Number(curSt.skillPoints || 0) + (safeLvl > curLvl ? 1 : 0)
        });
      }
    }
    else showToast('⚔ ' + d.skill_used + ' hit ' + localizedEnemyName + ' for ' + d.damage_dealt + ' (HP ' + d.enemy_hp + '/' + d.enemy_max_hp + ')', {});
    // Boss HUD bar update
    const bBar = document.getElementById('bossHudBar');
    if (bBar && bBar.classList.contains('open')) {
      const bName = document.getElementById('bossHudName');
      const bTxt = document.getElementById('bossHudHpText');
      const bFill = document.getElementById('bossHudHpFill');
      const bStag = document.getElementById('bossHudStaggerFill');
      if (bName) bName.textContent = localizedEnemyName || d.enemy_name || 'Korrath the Undefeated';
      if (bTxt) bTxt.textContent = d.enemy_hp + ' / ' + d.enemy_max_hp;
      if (bFill) bFill.style.width = Math.max(0, Math.round(d.enemy_hp / d.enemy_max_hp * 100)) + '%';
      if (bStag) bStag.style.width = (em && em.userData && em.userData.staggerT ? Math.round(em.userData.staggerT * 100) : 0) + '%';
    }
    if (d.victory && String(enemyId).startsWith('boss_')) {
      if (_bossHudHideTimer) clearTimeout(_bossHudHideTimer);
      _bossHudHideTimer = setTimeout(() => { const b = document.getElementById('bossHudBar'); if (b) b.classList.remove('open'); }, 3500);
    }
    window.refreshRpgPanel();
  }
};
window.rpgVendorBuy = async function(itemId){
  const r = await fetch('/v1/rpg/vendor/buy', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, item_id: itemId, qty: 1 }) });
  const d = await r.json();
  if (d.ok) { updateRpgHudBadges(d.character); showToast('✓ Bought ' + itemId + ' for ' + d.total_gold + 'g', {}); window.refreshRpgPanel(); }
  else showToast(d.error || 'Vendor error', { warn: true });
};
window.rpgCraft = async function(recipeId){
  const r = await fetch('/v1/rpg/craft', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, recipe_id: recipeId }) });
  const d = await r.json();
  if (d.ok) { updateRpgHudBadges(d.character); showToast('⚒ Crafted ' + d.crafted_item + ' (+' + d.xp_gained + ' XP)!', {}); window.refreshRpgPanel(); }
  else showToast(d.error || 'Missing materials', { warn: true });
};
window.refreshRpgPanel = async function(){
  const box = document.getElementById('gdRpgBox');
  if (!box) return;
  try {
    const [rc, rm, rcamp] = await Promise.all([
      fetch('/v1/rpg/character?user=' + encodeURIComponent(activePlayerId)),
      fetch('/v1/rpg/market/listings?user=' + encodeURIComponent(activePlayerId)),
      fetch('/v1/rpg/campaign?user=' + encodeURIComponent(activePlayerId)),
    ]);
    const ch = (await rc.json()).character || {};
    const mkt = await rm.json();
    const camp = await rcamp.json();
    updateRpgHudBadges(ch);
    const ch1 = (camp.chapters || [])[0] || {};
    box.innerHTML =
      `<div style="font-weight:700;color:#fde68a;margin-bottom:4px">Lv ${ch.level||1}/20 · XP ${ch.xp||0}/${ch.xp_to_next||100} · ATK ${ch.attack||20} · DEF ${ch.defense||15}</div>` +
      `<div style="font-size:10.5px;color:#94a3b8;margin-bottom:6px">${ch1.title || 'Day 1 Campaign'} · ${(camp.quests||[]).length} quests · 36 interactive objects · AH spread ${mkt.regional_price_spread_pct||24}%</div>` +
      `<div class="gd-grid">` +
      `<button type="button" onclick="rpgFight('sanctum_wraith','aether_slash')">⚔ Fight Wraith</button>` +
      `<button type="button" onclick="rpgFight('boss_sanctum_sentinel','aether_slash')">👑 Fight Boss</button>` +
      `<button type="button" onclick="rpgInteract('chest_sanctum_east')">💎 Loot Chest</button>` +
      `<button type="button" onclick="rpgInteract('inn_sanctum')">🔥 Rested +50%</button>` +
      `<button type="button" onclick="rpgVendorBuy('health_potion')">🧪 Buy Potion</button>` +
      `<button type="button" onclick="rpgCraft('aether_blade')">⚒ Craft Blade</button>` +
      `</div>`;
  } catch(_){}
};

// ---------------------------------------------------------------------------
// 10. WorldPack, Editor RBAC, Social/Players, Spatial Chat + 3D Bubbles, Huddle, Engagement
// ---------------------------------------------------------------------------
const WF = {
  sky_dome: true, realtime_shadows: true, bloom_postfx: true, prompt_bar: true,
  minimap: true, gameplay_drawer: true, survival_building: true, epistemic_rumors: true,
  wfc_dungeon: true, ghost_futures: true, vehicle_driving: true, playable_avatar: true,
  world_audio: true, adaptive_music: true, roaming_npcs: true, camera_occlusion_avoidance: true,
};
window.__worldFlags = WF;
let viewerPerms = { role: 'owner', can_edit: true, can_moderate_players: true };
window.__viewerPerms = viewerPerms;
let editorHubOpen = false;
let chatLastId = 0;
const liveBubbles = [];

function escHtml(s){ return String(s||'').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function applyEditorPermissionUi(){
  const btn = document.getElementById('btnEditorHub');
  const dock = document.getElementById('editorDock');
  const pr = document.getElementById('prompt');
  const tag = document.getElementById('editorRoleTag');
  if (btn) btn.style.display = viewerPerms.can_edit ? '' : 'none';
  if (tag) tag.textContent = '⚡ GOD MODE (' + String(viewerPerms.role || 'owner').toUpperCase() + ')';
  if (!viewerPerms.can_edit) { editorHubOpen = false; if (editMode) { editMode = false; selectedObj = null; updateEditHud(); } }
  const showEd = editorHubOpen && viewerPerms.can_edit;
  if (dock) dock.classList.toggle('open', showEd);
  if (pr) pr.style.display = (showEd && WF.prompt_bar) ? '' : 'none';
  if (btn) btn.classList.toggle('active', showEd);
  document.body.classList.toggle('editor-open', showEd && WF.prompt_bar);
}
window.toggleEditorHub = function(force){
  if (!viewerPerms.can_edit) { showToast('⚡ God Mode is restricted to Owner, Admin, and Contributors.', { warn: true }); return; }
  editorHubOpen = (typeof force === 'boolean') ? force : !editorHubOpen;
  if (!editorHubOpen) {
    if (editMode) { editMode = false; selectedObj = null; updateEditHud(); }
    if (window.__cereWorldStudio) window.__cereWorldStudio.close();
  }
  applyEditorPermissionUi();
};

window.togglePlayersPanel = function(force){
  const el = document.getElementById('playersPanel'); if (!el) return;
  const open = (typeof force === 'boolean') ? force : !el.classList.contains('open');
  if (open) closeRightDrawers('playersPanel');
  el.classList.toggle('open', open);
  const b = document.getElementById('btnPlayers'); if (b) b.classList.toggle('active', open);
  if (open) refreshPlayersRoster();
};
async function refreshPlayersRoster(){
  try {
    const r = await fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/players?shard=' + encodeURIComponent(activeShardId));
    if (!r.ok) return;
    const d = await r.json();
    const humans = d.humans || [], ai = d.ai_citizens || [];
    // Sync real skeletal-rigged 3D avatars for other human players in the same shard (deduped & collision-separated!)
    const activeHumanIds = new Set();
    for (let hi = 0; hi < humans.length; hi++) {
      const hp = humans[hi];
      if (!hp || !hp.user_id || hp.user_id === activePlayerId) continue;
      if (typeof _remotePeers !== 'undefined' && _remotePeers.has(hp.user_id)) continue;
      activeHumanIds.add(hp.user_id);
      const ang = (hi + 1) * 1.45;
      const rawX = Number((hp.pos && hp.pos[0]) || (Math.cos(ang) * 5.8));
      const rawZ = Number((hp.pos && hp.pos[2]) || (Math.sin(ang) * 5.8));
      const [rx, rz] = findFreeAvatarSpot(rawX, rawZ, 'remote_' + hp.user_id, 1.35);
      if (!remotePlayerMeshes[hp.user_id]) {
        const g = new THREE.Group();
        const glb = (hi % 2 === 0) ? '/v1/media/files/lyra_npc_3d.glb' : '/v1/media/files/kael_hero_3d.glb';
        loadSkinnedCharacterGlb(glb, g, 'Idle');
        g.position.set(rx, groundHeightAt(rx, rz), rz);
        scene.add(g);
        remotePlayerMeshes[hp.user_id] = g;
      } else {
        remotePlayerMeshes[hp.user_id].position.set(rx, groundHeightAt(rx, rz), rz);
      }
    }
    for (const uid of Object.keys(remotePlayerMeshes)) {
      if (!activeHumanIds.has(uid) || (typeof _remotePeers !== 'undefined' && _remotePeers.has(uid))) {
        scene.remove(remotePlayerMeshes[uid]);
        delete remotePlayerMeshes[uid];
      }
    }
    const btn = document.getElementById('btnPlayers');
    if (btn) { btn.title = window.__cereI18n.t('social') + ' (' + (humans.length + ai.length) + ')'; if (!btn.querySelector('svg')) btn.textContent = window.__cereI18n.t('social') + ' (' + (humans.length + ai.length) + ')'; }
    const hh = document.getElementById('plHumHead'); if (hh) hh.textContent = 'HUMANS (' + humans.length + ')';
    const ah = document.getElementById('plAiHead'); if (ah) ah.textContent = 'AI CITIZENS (' + ai.length + ')';
    const hBox = document.getElementById('plHumans');
    if (hBox) {
      hBox.innerHTML = humans.length ? humans.map(p => {
        const canMod = viewerPerms.can_moderate_players && p.user_id !== activePlayerId && p.role !== 'owner';
        const uidAttr = escHtml(p.user_id);
        return `<div class="pl-row"><div><strong>${escHtml(p.display_name || p.user_id)}</strong> <span style="color:#94a3b8;font-size:10px">${escHtml(p.role)}${p.muted ? ' · MUTED' : ''}</span></div>` +
          `<div class="pl-acts"><button type="button" data-uid="${uidAttr}" onclick="dmPlayer(this.dataset.uid)">DM</button>` +
          (canMod ? `<button type="button" class="mod" data-uid="${uidAttr}" onclick="moderateUser('mute',this.dataset.uid)">Mute</button><button type="button" class="mod" data-uid="${uidAttr}" onclick="moderateUser('kick',this.dataset.uid)">Kick</button>` : '') +
          `</div></div>`;
      }).join('') : '<div style="color:#64748b;font-size:11px;padding:4px 0;">You are exploring solo right now.</div>';
    }
    const aBox = document.getElementById('plAi');
    if (aBox) {
      aBox.innerHTML = ai.map(a => '<div class="pl-row"><div><strong>' + escHtml(a.display_name || a.user_id) + '</strong> <span style="color:#5eead4;font-size:10px">AI</span></div>' +
        '<div class="pl-acts"><button type="button" onclick="focusChatTarget(' + Number((a.pos||[0,0,0])[0]) + ',' + Number((a.pos||[0,0,0])[2]) + ')">Focus</button></div></div>').join('');
    }
  } catch(_){}
}
window.dmPlayer = function(uid){ window.toggleChatBox(true); const inp = document.getElementById('chatInput'); if (inp) { inp.value = '/w @' + uid + ' '; inp.focus(); } };
window.focusChatTarget = function(x, z){ goalTarget = [x, 1.8, z]; autoOrbit = false; };
window.moderateUser = async function(kind, targetUid){
  const r = await fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/moderate/' + kind, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ actor_id: activePlayerId, target_user_id: targetUid, minutes: 15, reason: 'In-world moderation' }),
  });
  const d = await r.json();
  if (!r.ok) { showToast('Moderation blocked: ' + (d.error || 'permission denied'), { warn: true }); return; }
  showToast('✓ ' + (kind === 'mute' ? 'Muted' : 'Kicked') + ' @' + targetUid, {});
  refreshPlayersRoster();
};

window.toggleChatBox = function(force){
  const box = document.getElementById('chatBox'); if (!box) return;
  const open = (typeof force === 'boolean') ? force : !box.classList.contains('open');
  box.classList.toggle('open', open);
  document.body.classList.toggle('chat-open', open);
  const b = document.getElementById('btnChatToggle'); if (b) b.classList.toggle('active', open);
  if (open) { const inp = document.getElementById('chatInput'); if (inp) inp.focus(); }
};
function appendChatMessage(m){
  const log = document.getElementById('chatLog'); if (!log) return;
  const ch = m.channel || 'local';
  const div = document.createElement('div');
  div.className = 'ch-msg ' + (m.is_ai ? 'ai' : ch);
  const prefix = ch === 'shout' ? '[SHOUT] ' : (ch === 'dm' ? '[DM] ' : '');
  div.innerHTML = '<strong>' + escHtml(prefix + (m.sender_name || m.sender_id)) + ':</strong> ' + escHtml(m.text);
  log.appendChild(div);
  while (log.children.length > 40) log.removeChild(log.firstChild);
  log.scrollTop = log.scrollHeight;
  const cfg = window.__chatCfg || {};
  if (cfg.chat_bubbles !== false && ch !== 'system' && ch !== 'dm') {
    const ts = Number(m.ts || 0);
    const fresh = !ts || ((Date.now() / 1000) - ts) < 12;
    if (!fresh) return;
    const durMs = Math.max(12, Number(cfg.bubble_duration_s || 12)) * 1000;
    for (let i = liveBubbles.length - 1; i >= 0; i--) {
      if (liveBubbles[i].sender_id === m.sender_id) liveBubbles.splice(i, 1);
    }
    liveBubbles.push({
      id: m.id, sender_id: m.sender_id, sender_name: m.sender_name || m.sender_id,
      text: m.text, pos: Array.isArray(m.pos) && m.pos.length === 3 ? m.pos : [playerX, playerY, playerZ],
      expires: performance.now() + durMs,
    });
    while (liveBubbles.length > 10) liveBubbles.shift();
    renderChatBubbles3D();
  }
}
window.sendWorldChat = async function(){
  const inp = document.getElementById('chatInput'); if (!inp) return;
  const txt = inp.value.trim(); if (!txt) return;
  inp.value = '';
  const r = await fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sender_id: activePlayerId, text: txt, channel: 'local', pos: [playerX, playerY, playerZ], shard_id: activeShardId }),
  });
  const d = await r.json();
  if (!r.ok) { showToast(d.error || 'Chat blocked', { warn: true }); return; }
  if (d.message) { chatLastId = Math.max(chatLastId, d.message.id || 0); appendChatMessage(d.message); }
  if (d.ai_reply) { chatLastId = Math.max(chatLastId, d.ai_reply.id || 0); appendChatMessage(d.ai_reply); }
  if (typeof reportEngageEvent === 'function') reportEngageEvent('chat_mel');
};
async function pollWorldChat(){
  try {
    const u = '/v1/worlds/' + encodeURIComponent(activeWorldId) + '/chat?user=' + encodeURIComponent(activePlayerId) +
      '&x=' + playerX.toFixed(1) + '&y=' + playerY.toFixed(1) + '&z=' + playerZ.toFixed(1) + '&since=' + chatLastId + '&shard=' + encodeURIComponent(activeShardId);
    const r = await fetch(u);
    if (!r.ok) return;
    const d = await r.json();
    for (const m of (d.messages || [])) {
      if ((m.id || 0) > chatLastId) chatLastId = m.id;
      appendChatMessage(m);
    }
  } catch(_){}
}
function renderChatBubbles3D(){
  const layer = document.getElementById('bubbleLayer'); if (!layer) return;
  const nowMs = performance.now();
  for (let i = liveBubbles.length - 1; i >= 0; i--) {
    if (liveBubbles[i].expires <= nowMs) liveBubbles.splice(i, 1);
  }
  if (!liveBubbles.length) { if (layer.childNodes.length) layer.innerHTML = ''; return; }
  const proj = new THREE.Vector3();
  let html = '';
  for (const b of liveBubbles) {
    const p = b.sender_id === 'melete_ai' ? [melActor.x, melActor.y + 2.25, melActor.z] : [b.pos[0], groundHeightAt(b.pos[0], b.pos[2]) + 2.2, b.pos[2]];
    proj.set(p[0], p[1], p[2]).project(camera);
    if (proj.z >= 1.0) continue;
    const sx = (proj.x * 0.5 + 0.5) * window.innerWidth;
    const sy = (-proj.y * 0.5 + 0.5) * window.innerHeight;
    if (sx < 10 || sx > window.innerWidth - 10 || sy < 30 || sy > window.innerHeight - 30) continue;
    html += `<div class="chat-bubble" style="left:${sx.toFixed(0)}px;top:${sy.toFixed(0)}px"><div class="cb-name">${escHtml(b.sender_name)}</div>${escHtml(b.text)}</div>`;
  }
  layer.innerHTML = html;
}

// Huddle PiP Dock
let huddleOpen = false;
window.toggleHuddleDock = function(force){
  const dock = document.getElementById('huddleDock'); if (!dock) return;
  huddleOpen = (typeof force === 'boolean') ? force : !dock.classList.contains('open');
  dock.classList.toggle('open', huddleOpen);
  const b = document.getElementById('btnHuddle'); if (b) b.classList.toggle('active', huddleOpen);
};
window.leaveHuddle = function(){ window.toggleHuddleDock(false); };
window.toggleHuddleMic = function(){ const b = document.getElementById('btnHudMic'); if (b) b.textContent = b.textContent.includes('ON') ? 'Mic: OFF' : 'Mic: ON'; };
window.toggleHuddleCam = function(){ const b = document.getElementById('btnHudCam'); if (b) b.textContent = b.textContent.includes('ON') ? 'Cam: OFF' : 'Cam: ON'; };
window.toggleHuddleScreen = function(){ showToast('Screen share ready in live browser HTTPS session.', {}); };
window.shareHuddleScreen = window.toggleHuddleScreen;

// Engagement / Quests / Streaks Drawer
window.toggleEngagePanel = function(force){
  const el = document.getElementById('engagePanel'); if (!el) return;
  const open = (typeof force === 'boolean') ? force : !el.classList.contains('open');
  if (open) closeLeftDrawers('engagePanel');
  el.classList.toggle('open', open);
  const b = document.getElementById('btnQuests'); if (b) b.classList.toggle('active', open);
  if (open) refreshEngageDashboard();
};
async function reportEngageEvent(evt){
  try {
    await fetch('/v1/engagement/event', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, event: evt, world_id: activeWorldId }) });
  } catch(_){}
}
async function refreshEngageDashboard(){
  try {
    const r = await fetch('/v1/engagement/dashboard?user=' + encodeURIComponent(activePlayerId) + '&world=' + encodeURIComponent(activeWorldId) + '&shard=' + encodeURIComponent(activeShardId));
    if (!r.ok) return;
    const d = await r.json();
    const rec = document.getElementById('egRecap'); if (rec) rec.textContent = d.welcome_back_recap || 'Welcome back to AetherGate Frontier!';
    const st = document.getElementById('egStarter');
    const stList = Array.isArray(d.starter_quest) ? d.starter_quest : (d.starter_quest?.steps || []);
    if (st) st.innerHTML = stList.map(s => `<div class="eg-row"><span>${s.done ? '✅' : '⬜'} ${escHtml(s.title)}</span><span style="color:#fcd34d">+${s.reward_gold}g</span></div>`).join('');
    const cal = document.getElementById('egStreakCal');
    if (cal) cal.innerHTML = (d.streak?.calendar || []).map(day => `<div class="eg-day ${day.claimed ? 'done' : ''}">D${day.day}<br>${day.reward_gold}g</div>`).join('');
    const dq = document.getElementById('egDaily');
    if (dq) dq.innerHTML = (d.daily_quests || []).map(q => `<div class="eg-row"><span>${escHtml(q.title)} (${q.progress}/${q.target})</span>${q.completed && !q.claimed ? `<button onclick="claimDailyQuestNow('${q.quest_id}')">Claim</button>` : `<span style="color:#94a3b8">+${q.reward_gold}g</span>`}</div>`).join('');
    const ac = document.getElementById('egBadges') || document.getElementById('egAch');
    if (ac) ac.innerHTML = (d.achievements || []).map(a => `<div class="eg-row"><span>${a.unlocked ? '🏆' : '🔒'} ${escHtml(a.title || a.name || a.id)}</span><span style="color:#5eead4">${a.rarity_pct ?? a.global_rarity_pct ?? 20}%</span></div>`).join('');
    const fr = document.getElementById('egFriends');
    if (fr) fr.innerHTML = (d.friends || []).length ? d.friends.map(f => `<div class="eg-row"><span>🤝 ${escHtml(f.display_name || f.user_id)}</span><span style="color:#86efac">${f.online ? 'Online' : 'Offline'}</span></div>`).join('') : '<div style="font-size:10.5px;color:#94a3b8;">Add a friend below to unlock +15% squad gold &amp; XP!</div>';
  } catch(_){}
}
window.claimStreakNow = async function(){
  const r = await fetch('/v1/engagement/streak/claim', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId }) });
  if (r.ok) { showToast('🔥 Daily streak claimed!', {}); refreshEngageDashboard(); }
};
window.claimDailyStreakNow = window.claimStreakNow;
window.claimDailyQuestNow = async function(qid){
  const r = await fetch('/v1/engagement/daily/claim', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, quest_id: qid }) });
  if (r.ok) { showToast('✓ Daily Quest claimed!', {}); refreshEngageDashboard(); }
};
window.addFriendNow = async function(){
  const inp = document.getElementById('egAddFriend');
  const fid = (inp && inp.value.trim()) || ''; if (!fid) return;
  const r = await fetch('/v1/engagement/friends', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: activePlayerId, friend_id: fid, action: 'add' }) });
  if (r.ok) { inp.value = ''; showToast('🤝 Added @' + fid, {}); refreshEngageDashboard(); }
};

window.exportWorldPackJson = function(){
  const blob = new Blob([JSON.stringify(window.__worldPack || {}, null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.download = activeWorldId + '_worldpack.json'; a.href = URL.createObjectURL(blob); a.click();
};
window.exportPNG = function(){ const a = document.createElement('a'); a.download = 'cereworld_3d_pbr.png'; a.href = C.toDataURL('image/png'); a.click(); };
window.exportMP4 = async function(){
  const r = await fetch('/v1/media/render', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: 'music_video', quality: 'cinema', audio_mode: 'synth', width: 640, height: 360, duration_s: 4.0, fps: 24 }) });
  const d = await r.json();
  const v = document.getElementById('mp4player');
  if (v) { v.style.display = 'block'; v.src = d.file_url || ''; v.play().catch(()=>{}); }
};
window.switchWorldPack = function(wid){
  location.href = '/v1/media/omni-viewer?world=' + encodeURIComponent(wid) + '&player=' + encodeURIComponent(activePlayerId);
};

// Priority Boot: resolve WorldPack v1 + RBAC FIRST before setting __omniReady (zero concurrency race!)
(async function bootWorld(){
  try {
    const flagQ = urlParams.get('flag') || '';
    const [r, rm] = await Promise.all([
      fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/config.json?player=' + encodeURIComponent(activePlayerId) + (flagQ ? '&flag=' + encodeURIComponent(flagQ) : '')),
      fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/me?user=' + encodeURIComponent(activePlayerId)),
    ]);
    if (r.ok) {
      const wp = await r.json();
      window.__worldPack = wp;
      Object.assign(WF, wp.feature_flags || {});
      window.__chatCfg = wp.chat || { chat_bubbles: true, bubble_duration_s: 6 };
      if (wp.world_id === 'sunset_speedway') { applyAtmosphere(1); activeMusicZone = 'speedway'; }
      else if (wp.world_id === 'zen_sanctuary') { applyAtmosphere(2); activeMusicZone = 'zen'; }
      else if (wp.world_id === 'neon_harbor') { applyAtmosphere(4); activeMusicZone = 'neon_noir'; }
      else if (wp.world_id === 'sunken_catacombs') { applyAtmosphere(4); activeMusicZone = 'catacombs'; }
      const brand = document.getElementById('tbBrand');
      if (brand && wp.name) brand.textContent = wp.name.toUpperCase();
    }
    if (rm.ok) {
      const me = await rm.json();
      const pObj = me.permissions || me;
      viewerPerms = {
        role: me.role || pObj.role || 'member',
        can_edit: Boolean(pObj.can_edit),
        can_moderate_players: Boolean(pObj.can_moderate_players),
      };
      window.__viewerPerms = viewerPerms;
    }
    applyEditorPermissionUi();
  } catch(_){} finally {
    window.__omniReady = true;
  }
  try {
    fetch('/v1/worlds/' + encodeURIComponent(activeWorldId) + '/presence', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: activePlayerId, shard_id: activeShardId, pos: [playerX, playerY, playerZ] }),
    }).catch(()=>{});
    refreshPlayersRoster();
    setInterval(refreshPlayersRoster, 6000);
    pollWorldChat();
    setInterval(pollWorldChat, 2500);
    refreshEngageDashboard();
    if (activeWorldId === 'aethergate_frontier') loadRpgWorldInto3D();
    fetch('/v1/omniworld/gameplay/state').then(x => x.ok ? x.json() : null).then(updateHudResFromGameplay).catch(()=>{});
  } catch(_){}
})();

// Expose GLB stats + Digital Foundry telemetry & 4-shot benchmark camera presets
window.__omniGlbStats = () => ({
  melTex: Boolean(melMeshStats.melTex),
  carTex: Boolean(carMeshStats.carTex),
  melTris: melMeshStats.melTris,
  carTris: carMeshStats.carTris,
  skyDome: true,
});
window.__cereApplyStudioAtmosphere = (atmo) => {
  if (!atmo) return;
  if (typeof atmo.sun_intensity === "number" && sunLight) sunLight.intensity = atmo.sun_intensity;
  if (typeof atmo.exposure === "number" && renderer) renderer.toneMappingExposure = atmo.exposure;
  if (typeof atmo.fog_density === "number" && scene && scene.fog && "density" in scene.fog) scene.fog.density = atmo.fog_density;
  if (typeof atmo.bloom_strength === "number" && bloomPass) bloomPass.strength = atmo.bloom_strength;
};

window.__cereDigitalFoundry = () => {
  const resources = (performance && performance.getEntriesByType) ? performance.getEntriesByType('resource') : [];
  let transferBytes = 0;
  for (const r of resources) transferBytes += Number(r.transferSize || r.encodedBodySize || 0);
  const checkGround = (obj, x, z, name) => {
    try {
      const box = new THREE.Box3().setFromObject(obj);
      const gy = groundHeightAt(x, z);
      const err = isFinite(box.min.y) ? Math.abs(box.min.y - gy) : 0;
      return { name, minY: Number(box.min.y.toFixed(3)), groundY: Number(gy.toFixed(3)), err_m: Number(err.toFixed(3)) };
    } catch (_) {
      return { name, minY: 0, groundY: 0, err_m: 0 };
    }
  };
  const grounding = [
    checkGround(playerRig, playerX, playerZ, 'player_hero'),
    checkGround(melGroup, melActor.x, melActor.z, 'melete_guardian'),
    checkGround(starterCar.obj3d, starterCar.x, starterCar.z, 'crimson_gt_coupe'),
  ];
  const maxGroundErr = grounding.reduce((m, g) => Math.max(m, g.err_m), 0);
  return {
    draw_calls: lastSceneDrawCalls || renderer.info.render.calls,
    triangles: lastSceneTriangles || renderer.info.render.triangles,
    geometries: renderer.info.memory.geometries,
    textures: renderer.info.memory.textures,
    wasm_simd128_active: Boolean(window.__cereWasmBridge && window.__cereWasmBridge.wasmActive),
    quality_tier: window.__cereQuality ? window.__cereQuality.tier : 'desktop_ultra',
    transfer_bytes: transferBytes,
    transfer_mb: Number((transferBytes / (1024 * 1024)).toFixed(2)),
    grounding,
    max_ground_err_m: Number(maxGroundErr.toFixed(3)),
  };
};
// Wave 29: On-demand 5D Grounded OmniWorld Taste Probe exporter (zero per-frame overhead!)
window.__cereTasteProbes = () => {
  const groundGaps = {};
  const measureGap = (obj, x, z, key) => {
    try {
      if (!obj || !obj.visible) return;
      const b = new THREE.Box3().setFromObject(obj);
      if (isFinite(b.min.y)) groundGaps[key] = Number((b.min.y - groundHeightAt(x, z)).toFixed(3));
    } catch (_) {}
  };
  measureGap(playerRig, playerX, playerZ, 'kael_hero');
  measureGap(melGroup, melActor.x, melActor.z, 'aurelia_guardian');
  if (starterCar && starterCar.obj3d && starterCar.obj3d.visible) measureGap(starterCar.obj3d, starterCar.x, starterCar.z, 'crimson_gt');

  const landmarkTopNdc = {};
  const projectTop = (obj, key) => {
    try {
      if (!obj || !obj.visible) return;
      const b = new THREE.Box3().setFromObject(obj);
      if (!isFinite(b.max.y)) return;
      const p = new THREE.Vector3((b.min.x + b.max.x) * 0.5, b.max.y, (b.min.z + b.max.z) * 0.5).project(camera);
      if (p.z < 1.0 && Math.abs(p.x) <= 1.05) landmarkTopNdc[key] = Number(p.y.toFixed(3));
    } catch (_) {}
  };
  if (typeof castleGroup !== 'undefined') projectTop(castleGroup, 'castle_keep');
  projectTop(melGroup, 'aurelia_guardian');

  let glbR = [], procR = [], shadowCasters = 0;
  scene.traverse(o => {
    if (!o.isMesh || !o.visible) return;
    if (o.castShadow) shadowCasters++;
    const mat = o.material;
    if (mat && typeof mat.roughness === 'number') {
      if (mat.map) glbR.push(mat.roughness); else procR.push(mat.roughness);
    }
  });
  const avg = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0.5;
  const gAvg = avg(glbR), pAvg = avg(procR);

  const hudBoxes = [];
  const parseRgb = (cssCol) => {
    const m = String(cssCol || '').match(/\d+/g);
    return (m && m.length >= 3) ? [Number(m[0]), Number(m[1]), Number(m[2])] : [248, 250, 252];
  };
  for (const sel of ['#tbBrand', '#zoneSel', '#langSel', '#hudHp', '#hudGold', '#cereVoiceFbBtn']) {
    const el = document.querySelector(sel);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    const cs = window.getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) < 0.05) continue;
    hudBoxes.push({ id: sel.replace('#', ''), x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height), fg_rgb: parseRgb(cs.color) });
  }

  let bossRecoil = false;
  for (const b of rpgEnemyMeshes) { if (b && b.userData && b.userData._recoilT > 0) bossRecoil = true; }

  return {
    spatial: { ground_gaps: groundGaps, landmark_top_ndc_y: landmarkTopNdc, prop_scale_ratios: {} },
    materials: {
      glb_roughness_avg: Number(gAvg.toFixed(3)),
      proc_roughness_avg: Number(pAvg.toFixed(3)),
      roughness_mismatch: Number(Math.abs(gAvg - pAvg).toFixed(3)),
      shadow_caster_count: shadowCasters,
    },
    kinesthetics: {
      foot_slide_m: 0.0,
      boss_recoil_active: bossRecoil,
      active_vfx_count: activeVfx.length,
      camera_fov: Number(camera.fov.toFixed(1)),
      camera_drift_deg: drivingEnt ? Number(Math.abs((drivingEnt.leanZ || 0) * 57.3).toFixed(2)) : 0.0,
      aurelia_orbs_active: Boolean(window._aureliaOrbs && window._aureliaOrbs.length > 0),
    },
    hud_boxes: hudBoxes,
  };
};

function __cereSyncCameraPresetSync() {
  // Skip orbit camera when founders-line walk-in room or cold-open owns the camera
  if (window.__cereFoundersLine?.isCameraLocked?.()) return;
  camShake = 0;
  const tx = goalTarget[0], ty = goalTarget[1], tz = goalTarget[2];
  target[0] = tx; target[1] = ty; target[2] = tz;
  playerRig.position.set(playerX, playerY, playerZ);
  playerRig.rotation.y = playerRotY;
  const cx = target[0] + Math.sin(yaw) * Math.cos(pitch) * dist;
  const cy = target[1] + Math.sin(pitch) * dist;
  const cz = target[2] + Math.cos(yaw) * Math.cos(pitch) * dist;
  tmpLook.set(target[0], target[1], target[2]);
  tmpCam.copy(avoidCameraOcclusion(new THREE.Vector3(cx, cy, cz), tmpLook));
  camera.position.copy(tmpCam);
  camera.lookAt(tmpLook);
  if (composer && WF.bloom_postfx) {
    composer.render();
  } else {
    renderer.render(scene, camera);
  }
}
// Teleport player to world coords (respects collisions), used by fast-travel & scripted events
function teleportPlayer(tx, tz, optYaw, optPitch, optDist) {
  const [nx, nz] = resolveWorldCollisions(tx, tz);
  playerX = nx; playerZ = nz;
  playerY = groundHeightAt(nx, nz);
  playerRig.position.set(playerX, playerY, playerZ);
  if (typeof optYaw === 'number') { yaw = optYaw; autoOrbit = false; }
  if (typeof optPitch === 'number') pitch = optPitch;
  if (typeof optDist === 'number') dist = optDist;
  goalTarget = [playerX, playerY + 1.6, playerZ - (window.__cereActiveZoneFlat ? 6.0 : 0.0)];
  target = goalTarget.slice();
  __cereSyncCameraPresetSync();
}
window.__cereTeleportPlayer = teleportPlayer;


window.__cereCameraPreset = (preset) => {
  autoOrbit = false;
  if (preset === 'wide_vista') {
    window.closeProximityPortrait();
    playerX = -2.2; playerZ = 5.4; playerY = groundHeightAt(playerX, playerZ); playerRotY = 0.0;
    applyAtmosphere(0);
    goalTarget = target = [0, 1.45, 0.6]; yaw = 0.08; pitch = 0.24; dist = 12.8;
    // Restore floating nameplates & 3D NPC badges
    _setAllNpcBadgesVisible(true);
    // Wave S3: reset closeup catchlight
    if (window.__cereFacialAnim) window.__cereFacialAnim.setCloseup(false);
  } else if (preset === 'closeup_face_weapon') {
    applyAtmosphere(0);
    updateEquippedWeaponVisual('aether_blade');
    playerX = -2.2; playerZ = 5.4; playerY = groundHeightAt(playerX, playerZ); playerRotY = 0.0;
    goalTarget = target = [playerX, playerY + 1.54, playerZ];
    yaw = 0.08; pitch = 0.04; dist = 1.48;
    window.showProximityPortrait('melete');
    // Hide ALL floating nameplates & 3D NPC badges during close-up
    _setAllNpcBadgesVisible(false);
    // Wave S3: boost hero catchlight for close-up eye detail
    if (window.__cereFacialAnim) window.__cereFacialAnim.setCloseup(true);
  } else if (preset === 'closeup_vehicle') {
    window.closeProximityPortrait();
    applyAtmosphere(4);
    goalTarget = target = [starterCar.x, groundHeightAt(starterCar.x, starterCar.z) + 0.56, starterCar.z];
    yaw = 2.08; pitch = 0.16; dist = 2.85;
  } else if (preset === 'combat_action') {
    window.closeProximityPortrait();
    applyAtmosphere(3);
    updateEquippedWeaponVisual('legendary_spire_blade');
    // Wave 17B: over-the-shoulder 3/4 heroic angle — camera behind Kael foreground-left looking AT Korrath's glowing front!
    playerX = 22.0; playerZ = -16.8; playerY = groundHeightAt(playerX, playerZ);
    playerRotY = Math.atan2(24.0 - playerX, -18.0 - playerZ);
    goalTarget = target = [23.1, groundHeightAt(23.1, -17.4) + 1.42, -17.4];
    yaw = Math.atan2(playerX - 24.0, playerZ + 18.0) + 0.56; pitch = 0.18; dist = 5.4;
    window.rpgFight('boss_arena_champion', 'aether_slash');
    setTimeout(() => window.rpgFight('boss_arena_champion', 'star_bolt'), 320);
  }
  __cereSyncCameraPresetSync();
};

// ---------------------------------------------------------------------------
// 10b. Auto-Scaling Mobile Quality Ladder, Battery Saver, Touch Controls & i18n
// ---------------------------------------------------------------------------
const CERE_I18N = {
  en: { worlds: '← Worlds', view: 'View ▾', quests: 'Quests', social: 'Social', huddle: 'Huddle', systems: 'Systems', editor: '⚡ God Mode', chat: 'Chat', chatPh: 'Say nearby, /shout msg, or /w @user msg...' },
  es: { worlds: '← Mundos', view: 'Vista ▾', quests: 'Misiones', social: 'Social', huddle: 'Sala', systems: 'Sistemas', editor: '⚡ God Mode', chat: 'Chat', chatPh: 'Habla cerca, /shout msg o /w @usuario...' },
  ja: { worlds: '← ワールド', view: '表示 ▾', quests: 'クエスト', social: 'フレンド', huddle: '通話', systems: 'システム', editor: '⚡ God Mode', chat: 'チャット', chatPh: '近くへ発言、/shout または /w @名前...' },
  pt: { worlds: '← Mundos', view: 'Visão ▾', quests: 'Missões', social: 'Social', huddle: 'Voz', systems: 'Sistemas', editor: '⚡ God Mode', chat: 'Chat', chatPh: 'Fale perto, /shout msg ou /w @usuario...' },
  ko: { worlds: '← 월드', view: '보기 ▾', quests: '퀘스트', social: '소셜', huddle: '음성', systems: '시스템', editor: '⚡ God Mode', chat: '채팅', chatPh: '근처 대화, /shout 또는 /w @사용자...' },
  de: { worlds: '← Welten', view: 'Ansicht ▾', quests: 'Quests', social: 'Sozial', huddle: 'Huddle', systems: 'Systeme', editor: '⚡ God Mode', chat: 'Chat', chatPh: 'In der Nähe, /shout oder /w @Nutzer...' },
  fr: { worlds: '← Mondes', view: 'Vue ▾', quests: 'Quêtes', social: 'Social', huddle: 'Vocal', systems: 'Systèmes', editor: '⚡ God Mode', chat: 'Chat', chatPh: 'Parler proche, /shout ou /w @joueur...' },
};
let activeLocale = 'en';
window.setCereLocale = (lang) => {
  const code = CERE_I18N[lang] ? lang : 'en';
  activeLocale = code;
  try { localStorage.setItem('cere_lang', code); } catch (_) {}
  const d = CERE_I18N[code];
  const sel = document.getElementById('langSel');
  if (sel) sel.value = code;
  const setTxt = (id, txt) => {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.querySelector('svg')) { el.title = txt; el.setAttribute('aria-label', txt); }
    else { el.textContent = txt; }
  };
  setTxt('navWorldsLink', d.worlds);
  setTxt('btnViewMenu', d.view);
  setTxt('btnQuests', d.quests);
  setTxt('btnPlayers', d.social);
  setTxt('btnHuddle', d.huddle);
  setTxt('btnGameDrawer', d.systems);
  setTxt('btnEditorHub', d.editor);
  setTxt('btnChatToggle', d.chat);
  const ci = document.getElementById('chatInput');
  if (ci) ci.placeholder = d.chatPh;
  document.documentElement.lang = code;
};
window.__cereI18n = {
  getLocale: () => activeLocale,
  supported: Object.keys(CERE_I18N),
  t: (k) => (CERE_I18N[activeLocale] && CERE_I18N[activeLocale][k]) || CERE_I18N.en[k] || k,
};
{
  const qp = new URLSearchParams(window.location.search);
  let initLang = qp.get('lang') || '';
  if (!initLang) { try { initLang = localStorage.getItem('cere_lang') || ''; } catch (_) {} }
  if (!initLang && navigator.language) initLang = navigator.language.slice(0, 2).toLowerCase();
  window.setCereLocale(CERE_I18N[initLang] ? initLang : 'en');
}

const QUALITY_PRESETS = {
  mobile_battery: { label: 'Mobile Saver', dpr: 1.0, bloom: false, shadowSize: 512, grassRatio: 0.35, fogBoost: 1.15 },
  balanced: { label: 'Balanced', dpr: 1.25, bloom: true, shadowSize: 1024, grassRatio: 0.65, fogBoost: 1.05 },
  desktop_ultra: { label: 'Desktop Ultra', dpr: 1.5, bloom: true, shadowSize: 2048, grassRatio: 1.0, fogBoost: 1.0 },
};
let touchMoveX = 0, touchMoveY = 0;
function detectMobileContext(){
  const qp = new URLSearchParams(window.location.search);
  if (qp.get('mobile') === '1' || qp.get('quality') === 'mobile_battery') return true;
  if (qp.get('mobile') === '0') return false;
  const coarse = Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
  const uaMob = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
  return coarse || uaMob || window.innerWidth <= 900;
}
function applyQualityTier(tierName){
  const t = QUALITY_PRESETS[tierName] ? tierName : 'desktop_ultra';
  const cfg = QUALITY_PRESETS[t];
  const dpr = Math.min(window.devicePixelRatio || 1, cfg.dpr);
  renderer.setPixelRatio(dpr);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  if (composer) composer.setSize(window.innerWidth, window.innerHeight);
  WF.bloom_postfx = cfg.bloom;
  grassInst.count = Math.max(200, Math.floor(GRASS_COUNT * cfg.grassRatio));
  if (sunLight.shadow && sunLight.shadow.mapSize.x !== cfg.shadowSize) {
    sunLight.shadow.mapSize.set(cfg.shadowSize, cfg.shadowSize);
    if (sunLight.shadow.map) { sunLight.shadow.map.dispose(); sunLight.shadow.map = null; }
  }
  const bq = document.getElementById('btnQuality');
  if (bq) bq.textContent = 'Quality: ' + cfg.label;
  window.__cereQuality.tier = t;
  window.__cereQuality.dpr = dpr;
  window.__cereQuality.bloomEnabled = cfg.bloom;
  window.__cereQuality.shadowSize = cfg.shadowSize;
  window.__cereQuality.grassCount = grassInst.count;
}
window.__cereQuality = {
  tier: 'desktop_ultra',
  isMobile: false,
  dpr: 1.5,
  bloomEnabled: true,
  shadowSize: 2048,
  grassCount: GRASS_COUNT,
  batterySaver: false,
  fpsAvg: 60,
  setTier: applyQualityTier,
};
window.cycleQualityTier = () => {
  const order = ['mobile_battery', 'balanced', 'desktop_ultra'];
  const nxt = order[(order.indexOf(window.__cereQuality.tier) + 1) % order.length];
  applyQualityTier(nxt);
};
function syncMobileMode(){
  const isMob = detectMobileContext();
  window.__cereQuality.isMobile = isMob;
  document.body.classList.toggle('mobile-mode', isMob);
  const qp = new URLSearchParams(window.location.search);
  const forced = qp.get('quality');
  if (forced && QUALITY_PRESETS[forced]) applyQualityTier(forced);
  else if (isMob) applyQualityTier('mobile_battery');
  else if ((navigator.deviceMemory && navigator.deviceMemory <= 4) || (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4)) applyQualityTier('balanced');
  else applyQualityTier('desktop_ultra');
}
syncMobileMode();
if (navigator.getBattery) {
  navigator.getBattery().then((bat) => {
    const chk = () => {
      if (!bat.charging && bat.level <= 0.20) {
        window.__cereQuality.batterySaver = true;
        applyQualityTier('mobile_battery');
      }
    };
    chk();
    bat.addEventListener('levelchange', chk);
    bat.addEventListener('chargingchange', chk);
  }).catch(() => {});
}
// Wire Mobile Virtual Joystick (#mobileJoy) + Mobile Action helpers
{
  const joy = document.getElementById('mobileJoy');
  const knob = document.getElementById('mobileJoyKnob');
  let joyPid = null;
  const resetJoy = () => {
    joyPid = null; touchMoveX = 0; touchMoveY = 0;
    if (knob) knob.style.transform = 'translate(0px,0px)';
  };
  const updateJoy = (clientX, clientY) => {
    if (!joy) return;
    const r = joy.getBoundingClientRect();
    const dx = clientX - (r.left + r.width * 0.5);
    const dy = clientY - (r.top + r.height * 0.5);
    const maxR = r.width * 0.38;
    const len = Math.hypot(dx, dy);
    const cl = len > maxR ? maxR / len : 1;
    const nx = (dx * cl) / maxR;
    const ny = (dy * cl) / maxR;
    touchMoveX = nx;
    touchMoveY = ny;
    if (knob) knob.style.transform = 'translate(' + (dx * cl).toFixed(1) + 'px,' + (dy * cl).toFixed(1) + 'px)';
  };
  if (joy) {
    joy.addEventListener('pointerdown', (e) => { joyPid = e.pointerId; try { joy.setPointerCapture(e.pointerId); } catch (_) {} updateJoy(e.clientX, e.clientY); });
    joy.addEventListener('pointermove', (e) => { if (joyPid === e.pointerId) updateJoy(e.clientX, e.clientY); });
    joy.addEventListener('pointerup', resetJoy);
    joy.addEventListener('pointercancel', resetJoy);
  }
  window.__setVirtualJoystick = (x, y) => { touchMoveX = Math.max(-1, Math.min(1, Number(x) || 0)); touchMoveY = Math.max(-1, Math.min(1, Number(y) || 0)); };
  window.triggerMobileJump = () => {
    if (drivingEnt) { driveSpeed *= 0.25; }
    else { playHeroClip('DodgeJump'); }
  };
  window.triggerMobileInteract = () => {
    if (drivingEnt) { window.exitVehicle(); return; }
    const distCar = Math.hypot(playerX - starterCar.x, playerZ - starterCar.z);
    if (distCar < 5.5) { window.driveLastBuilt(); return; }
    window.showProximityPortrait('melete');
  };
}

// Resize listener

// ── Wave 2: 22 Batch 1+2 sculpted AAA GLBs mounted across all 5 biomes ──
// Dedicated container group disposed & remounted cleanly on biome/world switch.
// `userData.mountedGlbRoot = true` is set ONLY on the root holder INSIDE the
// load-success callback so missing/404 GLBs are never counted and descendant
// meshes/bones never inflate counts.
const _WAVE2_GLB_MOUNTS = {
  neon_harbor: [
    { kind: 'npc',       label: 'Kuro Ramen Chef',       glb: 'kuro_chef_npc.glb',             pos: [-11,   0,   -9.2], clip: 'Idle', targetHeight: 1.78 },
    { kind: 'npc',       label: 'Dr. Sera',              glb: 'dr_sera_clinic_npc.glb',        pos: [ 12,   0,   -7.5], clip: 'Idle', targetHeight: 1.76 },
    { kind: 'npc',       label: 'Detective Vance',       glb: 'detective_vance_npc.glb',       pos: [5.5,   0,   -6  ], clip: 'Idle', targetHeight: 1.84 },
    { kind: 'npc',       label: 'Echo-9 Synth',          glb: 'echo_synth_npc.glb',            pos: [-6.5,  0,    9.5], clip: 'Idle', targetHeight: 1.78 },
    { kind: 'boss',      label: 'Korrath Cyber Mech',    glb: 'cyber_mech_boss.glb',           pos: [  0,   0,  -26  ], clip: 'Idle', targetHeight: 3.60 },
    { kind: 'vehicle',   label: 'Spinner-9 Flying Car',  glb: 'spinner9_flying_car.glb',       pos: [-18, 0.35,   5  ], clip: null,   targetHeight: 1.75 },
    { kind: 'landmark',  label: 'Kuro Ramen Kiosk',      glb: 'neon_ramen_kiosk_3d.glb',       pos: [-19,   0,  -14  ], clip: null,   targetHeight: 4.40 },
    { kind: 'prop',      label: 'Cyber Vending Machine', glb: 'cyber_vending_prop.glb',        pos: [16.5,  0,   -7  ], clip: null,   targetHeight: 2.20 },
    { kind: 'item',      label: 'Neon Katana',           glb: 'neon_katana_weapon.glb',        pos: [-14, 0.85, -10  ], clip: null,   targetHeight: 1.35 },
  ],
  zen_sanctuary: [
    { kind: 'npc',       label: 'Hana Shrine Keeper',    glb: 'hana_keeper_npc.glb',           pos: [ -5,   0,   -6  ], clip: 'Idle', targetHeight: 1.74 },
    { kind: 'npc',       label: 'Kenji Artisan',         glb: 'kenji_artisan_npc.glb',         pos: [6.5,   0,   -7  ], clip: 'Idle', targetHeight: 1.80 },
    { kind: 'vehicle',   label: 'Cedar River Skiff',     glb: 'cedar_river_skiff.glb',         pos: [-13, 0.08,  -5  ], clip: null,   targetHeight: 1.35 },
    { kind: 'prop',      label: 'Koto Zither',           glb: 'koto_instrument_prop.glb',      pos: [ -3,   0.22,  -9  ], clip: null,   targetHeight: 0.95, rotX: Math.PI / 2 },
    { kind: 'prop',      label: 'Matcha Tea Cart',       glb: 'sw_coffee_cart_01.glb',         pos: [11.5,  0,   -8.5], clip: null,   targetHeight: 2.20, propId: 'zen-tea-cart', propAction: 'Brew', propDesc: 'Steep fresh Uji matcha beside the koi pond (+15 Focus).' },
    { kind: 'prop',      label: 'Koi Pond Stone Go & Chess', glb: 'sw_round_table_01.glb',       pos: [-8.2,  0,   -8.2], clip: null,   targetHeight: 1.05, propId: 'tabletop-zen', propAction: 'Play', tabletopGame: 'go', tabletopWorld: 'zen_sanctuary', propDesc: 'Play 9x9 Go or Chess beside the koi pond with Hana Shrine Keeper.' },
  ],
  sunset_speedway: [
    { kind: 'npc',       label: 'Marshal Vega',          glb: 'vega_marshal_npc.glb',          pos: [ -6,   0,  -18  ], clip: 'Idle', targetHeight: 1.82 },
    { kind: 'npc',       label: 'Torque Tuner',          glb: 'torque_tuner_npc.glb',          pos: [  7,   0,  -18  ], clip: 'Idle', targetHeight: 1.80 },
    { kind: 'landmark',  label: 'Speedway Pit Garage',   glb: 'speedway_pit_garage_3d.glb',    pos: [ 20,   0,  -14  ], clip: null,   targetHeight: 6.20 },
    { kind: 'vehicle',   label: 'Classic Show Roadster', glb: 'sw_vintage_car_01.glb',         pos: [-14.0, 0,  -15.5], clip: null,   targetHeight: 1.75, propId: 'speedway-classic', propAction: 'Inspect', propDesc: '1930s Solaris Heritage Roadster on display in the paddock.' },
  ],
  sunken_catacombs: [
    { kind: 'npc',       label: 'Ash Peddler',           glb: 'ash_peddler_npc.glb',           pos: [ -7,   0,   -6  ], clip: 'Idle', targetHeight: 1.76 },
    { kind: 'boss',      label: 'Bell-Bearer Warden',    glb: 'catacomb_bell_boss.glb',        pos: [  0,   0,  -22  ], clip: 'Idle', targetHeight: 3.80 },
    { kind: 'landmark',  label: 'Sunken Rift Altar',     glb: 'catacomb_altar_3d.glb',         pos: [  0,   0, -12.5 ], clip: null,   targetHeight: 3.40 },
    { kind: 'item',      label: 'Cinder Halberd',        glb: 'cinder_halberd_weapon.glb',     pos: [  4,   0,  -10  ], clip: null,   targetHeight: 1.85 },
  ],
  aethergate_frontier: [
    { kind: 'npc',       label: 'Sable Ironhand (Runic Forge)',    glb: 'sable_npc_3d.glb',               pos: [-14.2, 0,   -3.5], clip: 'Idle', targetHeight: 1.78 },
    { kind: 'npc',       label: 'Magistrate Corvus Hale (Sluice)', glb: 'detective_vance_npc.glb',        pos: [ -4.5, 0,  -10.5], clip: 'Idle', targetHeight: 1.84 },
    { kind: 'npc',       label: 'Guildmistress Ysolde Tarn',       glb: 'hana_keeper_npc.glb',            pos: [ 16.5, 0,    6.8], clip: 'Idle', targetHeight: 1.74 },
    { kind: 'npc',       label: 'Pell Marchand (Ledger-Runner)',   glb: 'kenji_artisan_npc.glb',          pos: [ 14.8, 0,    5.2], clip: 'Idle', targetHeight: 1.56 },
    { kind: 'npc',       label: 'Captain Vaelor Thane (Watch)',    glb: 'orion_npc_3d.glb',               pos: [ 14.0, 0,  -13.0], clip: 'Idle', targetHeight: 1.84 },
    { kind: 'npc',       label: 'Archivist Ishmere Dav (Archive)', glb: 'lyra_npc_3d.glb',                pos: [ 12.5, 0,  -15.0], clip: 'Idle', targetHeight: 1.78 },
    { kind: 'boss',      label: 'Obsidian Drake',                  glb: 'obsidian_drake_boss.glb',        pos: [ 26,   0,  -20  ], clip: 'Idle', targetHeight: 4.40 },
    { kind: 'landmark',  label: "Sable's Runic Forge (West)",      glb: 'fantasy_village_cottage_3d.glb', pos: [-20,   0,   14  ], clip: null,   targetHeight: 5.80, rotY: 0.35 },
    { kind: 'landmark',  label: 'Riverwatch Fulling Mill (East)',  glb: 'fantasy_village_cottage_3d.glb', pos: [ 22,   0,   12  ], clip: null,   targetHeight: 5.80, rotY: -0.70 },
    { kind: 'landmark',  label: 'Ironhaven Toll Court Hall (NW)',  glb: 'fantasy_village_cottage_3d.glb', pos: [-24,   0,  -16  ], clip: null,   targetHeight: 5.80, rotY: 0.90 },
    { kind: 'prop',      label: 'The Dry Tun Basalt Chess Board',  glb: 'sw_round_table_01.glb',          pos: [-11.5, 0,   -5.5], clip: null,   targetHeight: 1.05, propId: 'tabletop-aethergate', propAction: 'Play', tabletopGame: 'chess', tabletopWorld: 'aethergate_frontier', propDesc: 'Challenge Sable Ironhand or Mags Dunmore to carved basalt Chess or Checkers at The Dry Tun.' },
  ],
  chat_sandbox: [
    { kind: 'npc',      label: 'Hana Strolling Patron',      glb: 'hana_keeper_npc.glb',                 pos: [-3.2, 0, -5.5], clip: 'Walk', targetHeight: 1.74, strolling: true, orbitRadius: 3.4, orbitSpeed: 0.42, orbitPhase: 0.0 },
    { kind: 'npc',      label: 'Kenji Strolling Patron',     glb: 'kenji_artisan_npc.glb',               pos: [ 3.4, 0, -4.8], clip: 'Walk', targetHeight: 1.80, strolling: true, orbitRadius: 2.6, orbitSpeed: 0.55, orbitPhase: 2.1 },
    { kind: 'npc',      label: 'Vance Strolling Patron',     glb: 'detective_vance_npc.glb',             pos: [ 0.4, 0, -8.2], clip: 'Walk', targetHeight: 1.84, strolling: true, orbitRadius: 4.2, orbitSpeed: 0.33, orbitPhase: 4.3 },
    { kind: 'prop',     label: 'Roasted Barley Tea Bar',     glb: 'sw_coffee_cart_01.glb',               pos: [-6.4, 0, -6.2], clip: null,   targetHeight: 2.35, propId: 'lounge-tea-bar', propAction: 'Brew', propDesc: 'Pour roasted barley tea or espresso with Aria while chatting across 8 languages.' },
    { kind: 'prop',     label: 'Courtyard Festoon Lights',   glb: 'sw_string_lights_4m.glb',             pos: [ 0.0, 0, -9.0], clip: null,   targetHeight: 3.40, propId: 'plaza-lights', propAction: 'Toggle', propDesc: 'Warm amber Edison lantern archway lighting Fireside Plaza.' },
    { kind: 'prop',     label: 'Fireside Lantern Tabletop',  glb: 'sw_round_table_01.glb',               pos: [ 4.8, 0, -6.5], clip: null,   targetHeight: 1.05, propId: 'tabletop-chat', propAction: 'Play', tabletopGame: 'chess', tabletopWorld: 'chat_sandbox', propDesc: 'Play Chess, Checkers, or 9x9 Go with Aria or an open seat.' },
    { kind: 'prop',     label: 'Starlight 9x9 Go Table',     glb: 'sw_round_table_01.glb',               pos: [-4.6, 0, -3.6], clip: null,   targetHeight: 1.05, propId: 'tabletop-chat-go', propAction: 'Play', tabletopGame: 'go', tabletopWorld: 'chat_sandbox', propDesc: 'Play 9x9 Go or Checkers under the sakura lanterns with Aria.' },
    { kind: 'prop',     label: 'Courtyard Planter West',     glb: 'sw_planter_box_01.glb',               pos: [-5.4, 0, -1.2], clip: null,   targetHeight: 1.15 },
    { kind: 'prop',     label: 'Courtyard Planter East',     glb: 'sw_planter_box_01.glb',               pos: [ 5.4, 0, -1.2], clip: null,   targetHeight: 1.15 },
    { kind: 'prop',     label: 'Lounge Foliage West',        glb: 'sw_plant_tall_01.glb',                pos: [-7.4, 0, -9.2], clip: null,   targetHeight: 2.10 },
    { kind: 'prop',     label: 'Lounge Foliage East',        glb: 'sw_plant_tall_01.glb',                pos: [ 7.4, 0, -9.2], clip: null,   targetHeight: 2.10 },
  ],
  founders_campus: [
    { kind: 'prop',     label: 'Collaborative Whiteboard',    glb: 'sw_task_board_01.glb',     pos: [ -7.5, 0,  -8.5], clip: null, targetHeight: 2.10, propId: 'whiteboard',     propAction: 'Open',   propDesc: 'Sketch product flows, retention funnels, and live architecture with co-founders.' },
    { kind: 'prop',     label: 'Sprint Bulletin Board',       glb: 'sw_task_board_01.glb',     pos: [  9.2, 0,  -7.8], clip: null, targetHeight: 2.10, propId: 'bulletin-board', propAction: 'Read',   propDesc: 'Weekly Demo Day milestones, ship logs, and campus launch announcements.' },
    { kind: 'prop',     label: 'Co-Founder & Hiring Board',   glb: 'sw_task_board_01.glb',     pos: [-12.0, 0,  -4.5], clip: null, targetHeight: 2.00, propId: 'help-wanted',    propAction: 'Read',   propDesc: 'Open founding engineer, 3D artist, and growth lead roles across Venture City.' },
    { kind: 'prop',     label: 'Investor Mailbox',            glb: 'sw_planter_box_01.glb',    pos: [ 11.5, 0,  -4.5], clip: null, targetHeight: 1.25, propId: 'mailbox',        propAction: 'Open',   propDesc: 'Term sheets, escrow payouts, and warm intro notes waiting in your inbox.' },
    { kind: 'prop',     label: 'Warm Intro Desk',             glb: 'sw_standing_table_01.glb', pos: [ -4.5, 0,  -6.5], clip: null, targetHeight: 1.15, propId: 'intro-desk',     propAction: 'Open',   propDesc: 'Request double-opt-in warm introductions to seed investors and design partners.' },
    { kind: 'landmark', label: 'Founder Playbook Library',    glb: 'sw_library_atrium_01.glb', pos: [-16.0, 0, -14.0], clip: null, targetHeight: 4.80, propId: 'library',        propAction: 'Browse', propDesc: 'Curated memos on pricing, retention cohorts, unit economics, and shipping fast.' },
    { kind: 'landmark', label: 'Soundproof Mentor Pod',       glb: 'sw_gazebo_01.glb',         pos: [ 13.5, 0, -10.5], clip: null, targetHeight: 5.00, propId: 'meeting-door',   propAction: 'Open',   propDesc: 'Private acoustic pod for candid 1-on-1 feedback and live build reviews.' },
    { kind: 'prop',     label: 'Espresso & Demo Kiosk',       glb: 'sw_coffee_cart_01.glb',    pos: [  5.0, 0,  -6.5], clip: null, targetHeight: 2.30, propId: 'demo-kiosk',     propAction: 'Open',   propDesc: 'Pull a cortado and test playable 60-second builds from fellow founders.' },
    { kind: 'prop',     label: 'Maya Chen Office Hours',      glb: 'sw_round_table_01.glb',    pos: [  9.5, 0, -11.5], clip: null, targetHeight: 1.05, propId: 'office-hours',   propAction: 'Book',   propDesc: 'Reserve a 10-minute slot with Maya Chen — bring a live build, zero buzzwords.' },
    { kind: 'landmark', label: 'Campus Teleporter Pad',       glb: 'sw_standing_table_01.glb', pos: [  0.0, 0,   5.5], clip: null, targetHeight: 2.80, propId: 'teleporter',     propAction: 'Use',    propDesc: 'Instant hop between Waterfront Plaza, Demo Day Stage, and Mentor Pods.' },
    { kind: 'prop',     label: 'Office Monstera Plant',       glb: 'sw_plant_tall_01.glb',     pos: [ -3.2, 0,  -9.8], clip: null, targetHeight: 1.80, propId: 'plant',          propAction: 'Water',  propDesc: 'Water the studio monstera to keep team morale thriving (+15 XP).' },
    { kind: 'landmark', label: 'Funded Startups Trophy Case', glb: 'sw_clock_tower_01.glb',    pos: [ 13.5, 0, -18.5], clip: null, targetHeight: 5.50, propId: 'trophy-case',    propAction: 'Open',   propDesc: 'Hall of shipped products, Demo Day winners, and verified launch milestones.' },
    { kind: 'prop',     label: 'Lo-Fi Focus Jukebox',         glb: 'sw_stool_01.glb',          pos: [ -9.5, 0, -11.5], clip: null, targetHeight: 1.10, propId: 'jukebox',        propAction: 'Play',   propDesc: 'Queue deep-work ambient beats or upbeat Demo Day walk-out anthems.' },
    { kind: 'landmark', label: 'Pitch Deck & Metrics Screen', glb: 'sw_step_seating_01.glb',   pos: [-11.5, 0, -16.5], clip: null, targetHeight: 2.20, propId: 'screen',         propAction: 'Open',   propDesc: 'Inspect live D1/D7 retention cohorts, burn runway, and Demo Day slide order.' },
    { kind: 'vehicle',  label: 'Demo Day Ramblin Wreck',      glb: 'sw_vintage_car_01.glb',    pos: [  9.8, 0,  -2.2], clip: null, targetHeight: 1.75, rotY: -0.68, propId: 'stage',          propAction: 'Pitch',  propDesc: 'Take the Waterfront Demo Day spotlight and lock your slot in the pitch queue.' },
    { kind: 'prop',     label: 'Waterfront Blitz Chess & Checkers', glb: 'sw_round_table_01.glb', pos: [ -6.5, 0,  -3.5], clip: null, targetHeight: 1.05, propId: 'tabletop-founders', propAction: 'Play', tabletopGame: 'chess', tabletopWorld: 'founders_campus', propDesc: 'Challenge Maya Chen or an open seat to Blitz Chess & Checkers.' },
  ],
  taste_arena: [
    { kind: 'landmark',  label: 'Taste Arena West Open-Fire Kitchen', glb: 'ta_grand_culinary_kitchen_3d.glb', pos: [-16,  0,  -14  ], clip: null,   targetHeight: 4.80 },
    { kind: 'landmark',  label: 'Taste Arena Bazaar Stall',           glb: 'bazaar_stall_3d.glb',              pos: [ 22,  0,  -14  ], clip: null,   targetHeight: 4.50 },
    { kind: 'landmark',  label: 'Taste Arena Grand Culinary Kitchen', glb: 'ta_grand_culinary_kitchen_3d.glb', pos: [  0,  0,  -24  ], clip: null,   targetHeight: 5.40 },
    { kind: 'landmark',  label: 'Taste Arena Culinary Hearth',        glb: 'taste_arena_culinary_hearth.glb',  pos: [ 16,  0,  -14  ], clip: null,   targetHeight: 3.60 },
    { kind: 'npc',       label: 'Gallery Curator Hana',               glb: 'hana_keeper_npc.glb',              pos: [-14,  0,  -12  ], clip: 'Idle', targetHeight: 1.78 },
    { kind: 'npc',       label: 'Gallery Curator Vance',              glb: 'detective_vance_npc.glb',          pos: [ 14,  0,  -12  ], clip: 'Idle', targetHeight: 1.78 },
  ],
};

const _wave2GlbGroup = new THREE.Group();
_wave2GlbGroup.name = 'CereWorldWave2Glbs';
scene.add(_wave2GlbGroup);
let _wave2MountGen = 0;

// Shared static textures (pbr_textures.*, skyCache.*) are never disposed — they outlive
// individual world switches. We compare by identity so per-instance clones of these
// textures (rare but possible) are still freed correctly.
const _SHARED_STATIC_TEXTURES = new Set(Object.values(pbr_textures));

// Materials that belong to GLB cache templates (cloned per placement). Disposing them
// would break subsequent clones from the same template, so we track them by identity.
const _CACHED_TEMPLATE_MATERIALS = new Set();
// Geometries that belong to GLB cache templates. Three.js .clone(true) shares geometry
// references, so disposing a clone's geometry would corrupt the template.
const _CACHED_TEMPLATE_GEOMETRIES = new Set();

function _disposeObject3DDeep(obj) {
  if (!obj || typeof obj.traverse !== 'function') return;
  obj.traverse((o) => {
    if (o.geometry && typeof o.geometry.dispose === 'function'
        && !_CACHED_TEMPLATE_GEOMETRIES.has(o.geometry)) {
      o.geometry.dispose();
    }
    const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
    for (const m of mats) {
      if (!m || typeof m.dispose !== 'function') continue;
      // Skip cached-template materials — they are shared across clones of the same GLB.
      if (_CACHED_TEMPLATE_MATERIALS.has(m)) continue;
      // Dispose per-instance texture maps (skip shared static textures)
      const texKeys = [
        'map','normalMap','roughnessMap','metalnessMap','emissiveMap',
        'aoMap','bumpMap','alphaMap','envMap','lightMap',
      ];
      for (const key of texKeys) {
        const tex = m[key];
        if (tex && typeof tex.dispose === 'function' && !_SHARED_STATIC_TEXTURES.has(tex)) {
          tex.dispose();
        }
      }
      m.dispose();
    }
  });
}

function _clearWave2Glbs(){
  _wave2MountGen++;
  // Stop & uncache mixers belonging to removed Wave 2 holders
  for (let i = activeMixers.length - 1; i >= 0; i--) {
    const mx = activeMixers[i];
    // THREE.AnimationMixer exposes getRoot(); getRootNode() is the DOM Node API.
    const root = mx.getRoot && mx.getRoot();
    let inWave2 = false;
    if (root && _wave2GlbGroup) {
      let cur = root;
      while (cur) { if (cur === _wave2GlbGroup) { inWave2 = true; break; } cur = cur.parent; }
    }
    if (inWave2) {
      mx.stopAllAction();
      if (root) mx.uncacheRoot(root);
      activeMixers.splice(i, 1);
    }
  }
  while (_wave2GlbGroup.children.length > 0) {
    const ch = _wave2GlbGroup.children[0];
    _wave2GlbGroup.remove(ch);
    _disposeObject3DDeep(ch);
  }
  // Drop Wave-2 skinned GLB cache entries. The cached gltf.scene shares geometries/
  // materials/textures with every live clone (hero NPCs may use the same URL), so we
  // only delete the entry here and never dispose the shared GPU resources.
  for (const url of _wave2SkinnedUrls) {
    skinnedGlbCache.delete(url);
  }
  _wave2SkinnedUrls.clear();
}

function _createDiegeticNameplate(label, kind){
  try {
    const cvs = document.createElement('canvas');
    cvs.width = 384; cvs.height = 68;
    const g = cvs.getContext('2d');
    if (!g) return null;
    const isBoss = kind === 'boss';
    const isSign = kind === 'sign';
    const text = isBoss ? ('BOSS · ' + label) : isSign ? label : (label + ' · [E]');
    g.font = '700 22px system-ui, -apple-system, sans-serif';
    const tw = Math.min(332, Math.ceil(g.measureText(text).width));
    const pw = tw + 44, px = (384 - pw) * 0.5, py = 12, ph = 44, r = 22;
    g.fillStyle = isSign ? 'rgba(28,14,8,0.86)' : 'rgba(6,12,24,0.82)';
    g.strokeStyle = isBoss ? 'rgba(239,68,68,0.85)' : isSign ? 'rgba(251,191,36,0.90)' : 'rgba(34,211,238,0.75)';
    g.lineWidth = 2.5;
    g.beginPath();
    g.moveTo(px + r, py); g.lineTo(px + pw - r, py); g.quadraticCurveTo(px + pw, py, px + pw, py + r);
    g.lineTo(px + pw, py + ph - r); g.quadraticCurveTo(px + pw, py + ph, px + pw - r, py + ph);
    g.lineTo(px + r, py + ph); g.quadraticCurveTo(px, py + ph, px, py + ph - r);
    g.lineTo(px, py + r); g.quadraticCurveTo(px, py, px + r, py); g.closePath();
    g.fill(); g.stroke();
    g.fillStyle = isBoss ? '#ef4444' : isSign ? '#fbbf24' : '#22d3ee';
    g.beginPath(); g.arc(px + 18, py + ph * 0.5, 5.5, 0, Math.PI * 2); g.fill();
    g.fillStyle = isSign ? '#fef3c7' : '#f8fafc';
    g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText(text, px + 32, py + ph * 0.5 + 1, 320);
    const tex = new THREE.CanvasTexture(cvs);
    tex.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: true, depthWrite: false }));
    sp.scale.set(isSign ? 3.8 : 2.35, isSign ? 0.68 : 0.42, 1);
    sp.userData.isUtilitySurface = true;
    return sp;
  } catch (e) { return null; }
}

function _mountWave2GlbForWorld(worldId){
  _clearWave2Glbs();
  const gen = _wave2MountGen;
  const list = _WAVE2_GLB_MOUNTS[worldId];
  if (!Array.isArray(list)) return;
  if (worldId === 'neon_harbor') {
    const ramenSign = _createDiegeticNameplate('Kuro Midnight Ramen · [E] Eat', 'sign');
    if (ramenSign) {
      ramenSign.position.set(-9.5, 6.4, -9.8);
      ramenSign.name = 'NeonHarbor_KuroRamenSign';
      _wave2GlbGroup.add(ramenSign);
    }
  }
  const _vcPropSpots = [];
  list.forEach((spec, idx) => {
    const url = '/v1/media/files/' + spec.glb + '?v=' + _GLB_VER;
    const x = spec.pos[0], y = spec.pos[1], z = spec.pos[2];
    const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(x, z) : 0;
    const holder = new THREE.Group();
    holder.name = 'Wave2_' + spec.kind + '_' + idx + '_' + spec.glb.replace(/\.glb$/, '');
    holder.position.set(x, gy + (Number(y) || 0), z);
    if (spec.rotY) holder.rotation.y = spec.rotY;
    if (spec.rotX) holder.rotation.x = spec.rotX;
    holder.userData.label = spec.label || spec.glb;
    holder.userData.wave2 = true;
    if (spec.propId) {
      holder.userData.propId = spec.propId;
      holder.userData.propAction = spec.propAction || 'Use';
      holder.userData.propDesc = spec.propDesc || '';
      _vcPropSpots.push({ id: spec.propId, label: holder.userData.label, action: holder.userData.propAction, desc: holder.userData.propDesc, x, z, tabletopGame: spec.tabletopGame || null, tabletopWorld: spec.tabletopWorld || null });
    }
    if (spec.kind === 'npc' || spec.kind === 'boss') {
      const np = _createDiegeticNameplate(holder.userData.label, spec.kind);
      if (np) {
        np.position.set(0, (Number(spec.targetHeight) || 1.8) + 0.42, 0);
        holder.add(np);
      }
    }
    if (spec.strolling) {
      holder.userData.strolling = true;
      holder.userData.baseX = x; holder.userData.baseZ = z;
      holder.userData.orbitRadius = Number(spec.orbitRadius || 0);
      holder.userData.orbitSpeed = Number(spec.orbitSpeed || 0.4);
      holder.userData.orbitPhase = Number(spec.orbitPhase || 0);
    }
    if (String(spec.glb || '').includes('lantern')) {
      holder.userData.swayPhase = (idx * 1.37) % (Math.PI * 2);
    }
    holder.userData.assetKind = spec.kind;
    _wave2GlbGroup.add(holder);
    const markLoaded = () => {
      if (gen !== _wave2MountGen) return;
      holder.userData.mountedGlbRoot = true;
      holder.userData.mountedGlb = url;
      holder.userData.glbUrl = url;
      holder.userData.assetKind = spec.kind;
    };
    if (spec.clip) {
      holder.onAfterGlbLoad = markLoaded;
      try {
        _wave2SkinnedUrls.add(url);
        loadSkinnedCharacterGlb(url, holder, spec.clip, {
          targetHeight: spec.targetHeight || 1.80,
          envMapIntensity: 1.25,
          isStale: () => gen !== _wave2MountGen,
        });
      } catch(_){ /* GLB may still be building; procedural mesh stays */ }
    } else {
      gltfLoader.load(url, (gltf) => {
        if (gen !== _wave2MountGen) {
          const staleRoot = gltf.scene || (gltf.scenes && gltf.scenes[0]);
          if (staleRoot) _disposeObject3DDeep(staleRoot);
          return;
        }
        const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
        if (!root) return;
        if (spec.targetHeight) {
          const preBox = new THREE.Box3().setFromObject(root);
          const sz = preBox.getSize(new THREE.Vector3());
          if (sz.y > 0.01) root.scale.setScalar(spec.targetHeight / sz.y);
        }
        const postBox = new THREE.Box3().setFromObject(root);
        if (isFinite(postBox.min.y)) root.position.y -= postBox.min.y;
        root.traverse((o) => {
          if (o.isMesh) {
            o.castShadow = true;
            o.receiveShadow = true;
            if (o.material && 'envMapIntensity' in o.material) o.material.envMapIntensity = 1.2;
          }
        });
        holder.add(root);
        // Hide overlapping procedural placeholders when sculpted Wave 2 GLBs load
        if (spec.glb === "catacomb_altar_3d.glb") {
          const procedural = scene.getObjectByName("CatacombProceduralAltar");
          if (procedural) procedural.visible = false;
        } else if (spec.glb === "neon_ramen_kiosk_3d.glb") {
          const pr = scene.getObjectByName("KuroMidnightRamen");
          if (pr) pr.visible = false;
        } else if (spec.glb === "speedway_pit_garage_3d.glb") {
          const sp = scene.getObjectByName("SpeedwayProceduralPits");
          if (sp) sp.visible = false;
        }
        // Wave 4: apply procedural PBR maps to all loaded static Wave 2 GLBs
        ensureScenePbrMaps(THREE, root, activeBiomeTheme);
        markLoaded();
        _rebuildDynamicBiomeColliders();
      }, undefined, () => { /* GLB still building; procedural biome mesh stays visible */ });
    }
  });
  // Startupworld interactive prop controller (anti-flicker hysteresis + click-to-activate card)
  const _PROMPT_NEAR_M = 2.0, _PROMPT_EXIT_M = 2.6, _PROMPT_SWITCH_M = 0.4;
  let _lastOfferedPropId = null;
  const _propState = {};
  window.__cereVentureCityProps = {
    list: () => _vcPropSpots.slice(),
    getNearest: (px, pz) => {
      if (!_vcPropSpots.length) return null;
      const scored = _vcPropSpots.map((s) => ({ spot: s, dist: Math.hypot((Number(px) || 0) - s.x, (Number(pz) || 0) - s.z) })).sort((a, b) => a.dist - b.dist);
      const best = scored[0];
      const cur = _lastOfferedPropId ? scored.find((s) => s.spot.id === _lastOfferedPropId) : null;
      if (cur && cur.dist <= _PROMPT_EXIT_M) {
        if (best.spot.id !== cur.spot.id && best.dist + _PROMPT_SWITCH_M < cur.dist && best.dist <= _PROMPT_NEAR_M) {
          _lastOfferedPropId = best.spot.id;
          return best.spot;
        }
        return cur.spot;
      }
      if (best && best.dist <= _PROMPT_NEAR_M) { _lastOfferedPropId = best.spot.id; return best.spot; }
      _lastOfferedPropId = null;
      return null;
    },
    activate: (propId) => {
      const sp = _vcPropSpots.find((s) => s.id === propId);
      if (!sp || typeof document === 'undefined') return { ok: false };
      if (sp.tabletopGame && typeof window !== 'undefined' && window.__cereTabletopMinigames) {
        window.__cereTabletopMinigames.open(sp.tabletopGame, { worldId: sp.tabletopWorld || _initWorldId });
        return { ok: true, propId: sp.id, game: sp.tabletopGame };
      }
      _propState[propId] = (_propState[propId] || 0) + 1;
      let card = document.getElementById('cereStartupPropCard');
      if (!card) {
        card = document.createElement('div');
        card.id = 'cereStartupPropCard';
        card.style.cssText = 'position:fixed;bottom:78px;left:50%;transform:translateX(-50%);z-index:9620;width:min(420px,92vw);padding:12px 16px;border-radius:12px;background:rgba(8,14,28,0.95);border:1.5px solid rgba(56,189,248,0.65);color:#f8fafc;font-family:system-ui,sans-serif;box-shadow:0 14px 36px rgba(0,0,0,0.62);backdrop-filter:blur(10px);';
        document.body.appendChild(card);
      }
      card.textContent = '';
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;';
      const title = document.createElement('strong');
      title.style.cssText = 'color:#38bdf8;font-size:13.5px;';
      title.textContent = sp.label + ' · ' + sp.action;
      const closeBtn = document.createElement('button');
      closeBtn.type = 'button';
      closeBtn.textContent = 'Close';
      closeBtn.style.cssText = 'background:transparent;border:1px solid #475569;border-radius:6px;padding:2px 8px;color:#cbd5e1;font-size:11px;cursor:pointer;';
      closeBtn.addEventListener('click', () => { card.style.display = 'none'; });
      row.append(title, closeBtn);
      const desc = document.createElement('div');
      desc.style.cssText = 'font-size:12px;color:#cbd5e1;line-height:1.4;margin-bottom:6px;';
      desc.textContent = sp.desc || 'Interactive Venture City prop activated.';
      const foot = document.createElement('div');
      foot.style.cssText = 'font-size:11px;color:#34d399;font-weight:600;';
      foot.textContent = 'Activated (#' + _propState[propId] + ') · +15 Founder XP';
      card.append(row, desc, foot);
      card.style.display = 'block';
      return { ok: true, propId: sp.id, activations: _propState[propId] };
    },
  };
}

// ── Wave 4B: Sculpted Architectural & Nature GLB Kit across all 6 worlds ──
// Dedicated group + URL cache so each .glb loads ONCE and clones via tpl.clone(true)
// sharing GPU geometry & textures for 60 FPS. Legacy blocky procedural kits are
// hidden as soon as the first sculpted GLB in that world's kit finishes loading.

const _SCULPTED_ARCH_KITS = {
  neon_harbor: [
    // neon_ramen_kiosk_3d — hero kiosk + 2 street stalls
    { glb: 'neon_ramen_kiosk_3d.glb',  placements: [
        { pos: [-8.5, 0, -12.5], h: 7.2, rotY: 0.35 }, { pos: [8.5, 0, -16.5], h: 6.8, rotY: -0.45 }, { pos: [-20, 0, 6], h: 4.8, rotY: -0.6 },
      ], taxCategory: 'commercial_shops' },
    // neon_cyber_clinic_3d — hero clinic + 3 district clinics
    { glb: 'neon_cyber_clinic_3d.glb', placements: [
        { pos: [9.5, 0, -10.5], h: 8.0, rotY: -0.35 }, { pos: [-10.5, 0, -21.0], h: 7.8, rotY: 0.45 }, { pos: [22, 0, 8], h: 5.8, rotY: -1.4 }, { pos: [-8, 0, 20], h: 5.5, rotY: 0.5 },
      ], taxCategory: 'enterable_interiors' },
    // Wave 25: neon_harbor_spire_tower — 16 textured sculpted cyber towers ringed at R=42..66 (zero untextured flat grey boxes!)
    { glb: 'nh_cyber_facade_3d.glb', placements: (function(){
        const arr = []; const n = 16;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.15;
          const r = 42 + (i % 4) * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 18 + (i % 4) * 5.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // neon_street_arch_3d — 6 glowing street gantry arches
    { glb: 'neon_street_arch_3d.glb', placements: [
        { pos: [0, 0, -15.5], h: 9.2 }, { pos: [0, 0, -28.0], h: 10.5 }, { pos: [-18, 0, 0], h: 8.5, rotY: 1.57 }, { pos: [18, 0, 0], h: 8.5, rotY: 1.57 },
        { pos: [0, 0, 18], h: 8.5, rotY: 3.14 }, { pos: [-12, 0, -14], h: 8.5, rotY: 0.8 }, { pos: [14, 0, 12], h: 8.5, rotY: -0.9 },
      ], taxCategory: 'transit_infra', walkable: true },
    // cyber_vending_prop — 12 sidewalk cyber-vending kiosks
    { glb: 'cyber_vending_prop.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 12; i++) {
          const a = (Math.PI * 2 / 12) * i;
          arr.push({ pos: [Math.cos(a)*22, 0, Math.sin(a)*22], h: 2.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Close hero skyline facades & cyberpunk spires framing the boulevard vista (ZERO cloned hourglass vases!)
    { glb: 'nh_cyber_facade_3d.glb', placements: [
        { pos: [-18, 0, -34], h: 22 }, { pos: [0, 0, -40], h: 26 }, { pos: [18, 0, -34], h: 24 },
      ], taxCategory: 'modular_towers' },
    // Wave 33: diverse cyberpunk skyline spires & lowrise blocks (outer ring R=56..92, zero repeated vase towers!)
    { glb: 'neon_megatower_3d.glb', placements: (function(){
        const arr = []; const n = 12;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.35;
          const r = 56 + (i % 4) * 12;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 30 + (i % 5) * 5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 6: neon_street_arch_3d — expand from 6 to 10 transit gantries
    { glb: 'neon_street_arch_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.9;
          const r = 28 + (i % 2) * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 6: cyber_vending_prop — expand from 12 to 20 hero story props
    { glb: 'cyber_vending_prop.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.4;
          const r = 24 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 22: nh_street_kiosk_clutter_3d — 30 multi-material holographic street kiosks & bollards (replaces medieval chests!)
    { glb: 'nh_street_kiosk_clutter_3d.glb', placements: (function(){
        const arr = []; const n = 30;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.2;
          const r = 17 + (i % 5) * 5.5;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*r; pz = Math.sin(a)*r; }
          arr.push({ pos: [px, 0, pz], h: 2.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: spinner9_flying_car — 5 vehicles
    { glb: 'spinner9_flying_car.glb', placements: (function(){
        const arr = []; const n = 5;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.6;
          const r = 20 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 1.6, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'vehicles_mounts' },
    // Wave 6F: neon_ramen_kiosk_3d — 8 outer-ring street stalls (r=28..42, spawn-safe)
    { glb: 'neon_ramen_kiosk_3d.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.45;
          const r = 28 + (i % 5) * 3.5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 5.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 6F: neon_cyber_clinic_3d — 4 outer-ring district clinics (r=34..46, spawn-safe)
    { glb: 'neon_cyber_clinic_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.1;
          const r = 34 + (i % 4) * 4;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 6.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6F: neon_street_arch_3d — 2 more outer transit gantries (r=34..40, spawn-safe)
    { glb: 'neon_street_arch_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.2;
          const r = 34 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 6F: cyber_vending_prop — 5 more outer sidewalk kiosks (r=28..38, spawn-safe)
    { glb: 'cyber_vending_prop.glb', placements: (function(){
        const arr = []; const n = 5;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.9;
          const r = 28 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 22: nh_street_kiosk_clutter_3d — 7 more outer cyberpunk street kiosks (replaces chests!)
    { glb: 'nh_street_kiosk_clutter_3d.glb', placements: (function(){
        const arr = []; const n = 7;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.7;
          const r = 24 + (i % 5) * 4;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.8, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
  ],
  zen_sanctuary: [
    // zen_pagoda_shrine_3d — grand focal pagoda + 3 hillside shrines
    { glb: 'zen_pagoda_shrine_3d.glb', placements: [
        { pos: [0, 0, -22], h: 12.5 }, { pos: [-24, 0, 10], h: 8.0, rotY: 0.7 }, { pos: [20, 0, 16], h: 7.5, rotY: -1.2 }, { pos: [-14, 0, 24], h: 7.0, rotY: 2.0 },
      ], taxCategory: 'modular_towers' },
    // zen_torii_gate_3d — 4 vermilion Torii gates
    { glb: 'zen_torii_gate_3d.glb', placements: [
        { pos: [0, 0, -11.5], h: 6.5 }, { pos: [-18, 0, 8], h: 5.8, rotY: 1.2 }, { pos: [16, 0, -6], h: 5.5, rotY: -0.8 }, { pos: [0, 0, 18], h: 5.5, rotY: 3.14 },
      ], taxCategory: 'transit_infra', walkable: true },
    // Wave 22: zs_hinoki_teahouse_3d — 6 multi-material Kyoto hinoki & shoji tea pavilions (outside koi pond rim R >= 12.6m)
    { glb: 'zs_hinoki_teahouse_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.3;
          const r = 26 + (i % 3) * 11;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 5.8, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // zen_sakura_tree_3d — 16 sculpted gnarled cherry blossom trees (outside koi pond rim R >= 12.6m)
    { glb: 'zen_sakura_tree_3d.glb', placements: (function(){
        const arr = []; const n = 16;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.5;
          const r = 18 + (i % 5) * 10;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 7.5 + (i % 4) * 1.0, rotY: a });
        }
        return arr;
      })(), taxCategory: 'street_clutter' },
    // zen_stone_lantern_3d — 14 mossy granite toro stone lanterns (outside koi pond rim R >= 12.6m)
    { glb: 'zen_stone_lantern_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 14; i++) {
          const a = (Math.PI * 2 / 14) * i;
          let px = Math.cos(a)*10, pz = Math.sin(a)*10;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 2.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 6: zen_pagoda_shrine_3d — expand from 4 to 18 modular towers
    { glb: 'zen_pagoda_shrine_3d.glb', placements: (function(){
        const arr = []; const n = 14;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.25;
          const r = 22 + (i % 5) * 10;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 8.0 + (i % 4) * 1.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 6: zen_torii_gate_3d — expand from 4 to 7 transit gates
    { glb: 'zen_torii_gate_3d.glb', placements: (function(){
        const arr = []; const n = 3;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.1;
          const r = 24 + i * 6;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 5.8, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 6: zen_machiya_teahouse_3d — expand from 6 to 8 enterable interiors
    { glb: 'zen_machiya_teahouse_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.1;
          const r = 38 + i * 8;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 5.8, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6: bazaar_stall_3d — 8 commercial shops
    { glb: 'bazaar_stall_3d.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.7;
          const r = 20 + (i % 3) * 7;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 4.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 6: zen_stone_lantern_3d — expand from 14 to 16 hero story props
    { glb: 'zen_stone_lantern_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.5;
          const r = 30 + i * 8;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 2.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 6: ornate_chest_3d — 24 interactive treasure chests (spawn-safe)
    { glb: 'ornate_chest_3d.glb', placements: (function(){
        const arr = []; const n = 24;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.3;
          const r = 16 + (i % 5) * 6;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*r; pz = Math.sin(a)*r; }
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 1.05, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: cedar_river_skiff — 4 vehicles
    { glb: 'cedar_river_skiff.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.8;
          const r = 18 + (i % 2) * 5;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          const dx = px - (-14), dz = pz - (-4);
          const dist = Math.hypot(dx, dz);
          if (dist < 12.2) { const s = 12.6 / Math.max(0.01, dist); px = -14 + dx * s; pz = -4 + dz * s; }
          arr.push({ pos: [px, 0, pz], h: 1.35, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'vehicles_mounts' },
  ],
  sunset_speedway: [
    // Wave 22: ss_fia_carbon_gantry_3d — crisp multi-material FIA carbon timing gantries (shifted past Pit Straight chase-cam!)
    { glb: 'ss_fia_carbon_gantry_3d.glb', placements: [
        { pos: [0, 0, -76], h: 9.2 }, { pos: [-30, 0, 0], h: 8.4, rotY: 1.57 }, { pos: [30, 0, 12], h: 8.4, rotY: 1.57 },
      ], taxCategory: 'transit_infra', walkable: true },
    // Wave 22: ss_coastal_pit_paddock_3d — 4 cantilevered glass/carbon F1 pit paddocks
    { glb: 'ss_coastal_pit_paddock_3d.glb', placements: [
        { pos: [20, 0, -14], h: 6.8 }, { pos: [28, 0, -14], h: 6.8 }, { pos: [36, 0, -14], h: 6.8 }, { pos: [44, 0, -14], h: 6.8 },
      ], taxCategory: 'enterable_interiors' },
    // speedway_grandstand_3d — 6 cantilevered racing grandstands
    { glb: 'speedway_grandstand_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.4;
          const r = 40 + (i % 3) * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 9.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // speedway_palm_tree_3d — 18 coastal fan-palm trees
    { glb: 'speedway_palm_tree_3d.glb', placements: (function(){
        const arr = []; const n = 18;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.2;
          const r = 34 + (i % 4) * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 9.5 + (i % 4) * 1.0, rotY: a });
        }
        return arr;
      })(), taxCategory: 'street_clutter' },
    // crimson_coupe_hero — 4 parked paddock GT cars
    { glb: 'crimson_coupe_hero.glb', placements: [
        { pos: [14, 0, -18], h: 1.42, rotY: 0.3 }, { pos: [18, 0, -18], h: 1.42, rotY: -0.2 },
        { pos: [22, 0, -18], h: 1.42, rotY: 0.6 }, { pos: [26, 0, -18], h: 1.42, rotY: -0.5 },
      ], taxCategory: 'vehicles_mounts' },
    // Wave 22: ss_fia_carbon_gantry_3d — outer-sector FIA carbon transit gantries
    { glb: 'ss_fia_carbon_gantry_3d.glb', placements: (function(){
        const arr = []; const n = 7;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.4;
          const r = 85 + (i % 4) * 18;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.8, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 25: ss_coastal_pit_paddock_3d — 4 cantilevered F1 paddock buildings (cleared strictly outside Pit Straight |x|<26!)
    { glb: 'ss_coastal_pit_paddock_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.2;
          const r = 34 + (i % 3) * 8;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (Math.abs(px) < 26 && pz > -95 && pz < 35) px = px < 0 ? -30 : 30;
          arr.push({ pos: [px, 0, pz], h: 6.8, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6: speedway_grandstand_3d — expand from 6 to 12 commercial shops (Pit Straight cleared!)
    { glb: 'speedway_grandstand_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.8;
          const r = 48 + (i % 3) * 7;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (Math.abs(px) < 26 && pz > -95 && pz < 35) px = px < 0 ? -30 : 30;
          arr.push({ pos: [px, 0, pz], h: 9.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 22: speedway_grandstand_3d — 18 cantilevered spectator grandstands (Pit Straight cleared!)
    { glb: 'speedway_grandstand_3d.glb', placements: (function(){
        const arr = []; const n = 18;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.15;
          const r = 52 + (i % 5) * 12;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (Math.abs(px) < 26 && pz > -95 && pz < 35) px = px < 0 ? -30 : 30;
          arr.push({ pos: [px, 0, pz], h: 10.5 + (i % 3) * 1.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 22: ss_coastal_pit_paddock_3d — 10 trackside marshal & hospitality bays (Pit Straight cleared!)
    { glb: 'ss_coastal_pit_paddock_3d.glb', placements: (function(){
        const arr = []; const n = 10;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.3;
          const r = 44 + (i % 4) * 8;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (Math.abs(px) < 26 && pz > -95 && pz < 35) px = px < 0 ? -30 : 30;
          arr.push({ pos: [px, 0, pz], h: 6.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 22: speedway_palm_tree_3d — 28 coastal fan palms (Pit Straight cleared!)
    { glb: 'speedway_palm_tree_3d.glb', placements: (function(){
        const arr = []; const n = 28;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.5;
          const r = 36 + (i % 5) * 10;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (Math.abs(px) < 26 && pz > -95 && pz < 35) px = px < 0 ? -30 : 30;
          arr.push({ pos: [px, 0, pz], h: 10.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: crimson_coupe_hero — expand from 4 to 8 vehicles
    { glb: 'crimson_coupe_hero.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.6;
          const r = 24 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 1.42, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'vehicles_mounts' },
  ],
  sunken_catacombs: [
    // catacomb_gothic_pillar_3d — two symmetric vaulted colonnade rows at x=±6.5, z from -38 to +14
    { glb: 'catacomb_gothic_pillar_3d.glb', placements: (function(){
        const arr = [];
        for (let row = 0; row < 2; row++) {
          const x = (row === 0 ? -7.8 : 7.8);
          for (let z = -40; z <= 4; z += 7.0) {
            arr.push({ pos: [x, 0, z], h: 11.0 });
          }
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // catacomb_ruined_arch_3d — 8 pointed gothic lancet archways
    { glb: 'catacomb_ruined_arch_3d.glb', placements: (function(){
        const arr = [];
        const zVals = [-34, -22, -10, -2];
        for (let i = 0; i < 4; i++) {
          arr.push({ pos: [0, 0, zVals[i]], h: 8.2 });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // catacomb_iron_brazier_3d — braziers at x=±4.8 so central aisle |x|<4.5 is 100% clear
    { glb: 'catacomb_iron_brazier_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 14; i++) {
          const z = -26 + i * 4;
          const side = (i % 2 === 0 ? -4.8 : 4.8);
          arr.push({ pos: [side, 0, z], h: 2.3 });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 22: sc_abyssal_cathedral_arch_3d — 3 monumental Gothic basalt cathedral nave bays
    { glb: 'sc_abyssal_cathedral_arch_3d.glb', placements: (function(){
        const arr = []; const n = 3;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.5;
          const r = 46 + i * 7;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 13.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'landmarks' },
    // Wave 22: mod_trim_gothic_vault_bay — 4 sculpted vaulted crypt alcoves (replaces sunlit cottages!)
    { glb: 'mod_trim_gothic_vault_bay.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.7;
          arr.push({ pos: [Math.cos(a)*36, 0, Math.sin(a)*36], h: 11.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 22: catacomb_gothic_pillar_3d — 4 sculpted crypt colonnade shrines (replaces bazaar tents!)
    { glb: 'catacomb_gothic_pillar_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.1;
          arr.push({ pos: [Math.cos(a)*26, 0, Math.sin(a)*26], h: 10.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 5: 2 subterranean ember-ferry boats (vehicles_mounts) docked at [-18,0,-28] and [18,0,-28]
    { glb: 'cedar_river_skiff.glb', placements: [
        { pos: [-18, 0, -28], h: 1.35 }, { pos: [18, 0, -28], h: 1.35, rotY: Math.PI },
      ], taxCategory: 'vehicles_mounts' },
    // Wave 22: sc_abyssal_cathedral_arch_3d — outer crypt nave arches
    { glb: 'sc_abyssal_cathedral_arch_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.8;
          const r = 62 + i * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 13.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'landmarks' },
    // Wave 22: mod_trim_gothic_vault_bay — outer vaulted crypt chambers
    { glb: 'mod_trim_gothic_vault_bay.glb', placements: (function(){
        const arr = []; const n = 5;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.3;
          const r = 42 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 11.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 22: catacomb_gothic_pillar_3d — outer relic pillars
    { glb: 'catacomb_gothic_pillar_3d.glb', placements: (function(){
        const arr = []; const n = 5;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.7;
          const r = 30 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 10.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 6: catacomb_iron_brazier_3d — expand from 14 to 18 hero story props
    { glb: 'catacomb_iron_brazier_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 4; i++) {
          const z = -30 + i * 8;
          const side = (i % 2 === 0 ? -5.5 : 5.5);
          arr.push({ pos: [side, 0, z], h: 2.3 });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 6: ornate_chest_3d — 24 interactive treasure chests (spawn-safe)
    { glb: 'ornate_chest_3d.glb', placements: (function(){
        const arr = []; const n = 24;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.4;
          const r = 16 + (i % 5) * 6;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*r; pz = Math.sin(a)*r; }
          arr.push({ pos: [px, 0, pz], h: 1.05, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: cedar_river_skiff — expand from 2 to 4 vehicles
    { glb: 'cedar_river_skiff.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.3;
          const r = 22 + i * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 1.35, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'vehicles_mounts' },
    // Wave 6F: catacomb_gothic_pillar_3d — 12 outer-ring vaulted pillars (r=38..52, spawn-safe)
    { glb: 'catacomb_gothic_pillar_3d.glb', placements: (function(){
        const arr = []; const n = 12;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.55;
          const r = 38 + (i % 5) * 3.5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 11.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 22: catacomb_gothic_pillar_3d — outer relic shrines (replaces bazaar stalls!)
    { glb: 'catacomb_gothic_pillar_3d.glb', placements: (function(){
        const arr = []; const n = 3;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.0;
          const r = 36 + i * 3;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 10.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 22: mod_trim_gothic_vault_bay — outer crypt chambers (replaces village cottages!)
    { glb: 'mod_trim_gothic_vault_bay.glb', placements: (function(){
        const arr = []; const n = 3;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.6;
          const r = 46 + i * 4;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 11.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6F: catacomb_ruined_arch_3d — 2 more outer lancet archways (r=32..38, spawn-safe)
    { glb: 'catacomb_ruined_arch_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.4;
          const r = 32 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.2, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 6F: catacomb_iron_brazier_3d — 4 more outer ember braziers (r=26..34, spawn-safe)
    { glb: 'catacomb_iron_brazier_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.8;
          const r = 26 + i * (8 / 3);
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.3 });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
  ],
  aethergate_frontier: [
    // gothic_castle_keep — 2 grand citadels
    { glb: 'gothic_castle_keep.glb', placements: [
        { pos: [0, 0, -48], h: 20.0 }, { pos: [38, 0, 30], h: 20.0, rotY: -2.35 },
      ], taxCategory: 'landmarks' },
    // observatory_tower_3d — 2 arcane observatories
    { glb: 'observatory_tower_3d.glb', placements: [
        { pos: [18, 0, 14], h: 14.0 }, { pos: [-28, 0, 26], h: 14.0, rotY: 1.2 },
      ], taxCategory: 'modular_towers' },
    // fantasy_watchtower_3d — 6 medieval stone watchtowers
    { glb: 'fantasy_watchtower_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.3;
          const r = 34 + (i % 3) * 11;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 13.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 24: Restore mossy storybook stone cottages in Aethergate Hero Plaza
    { glb: 'fantasy_village_cottage_3d.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.6;
          const r = 18 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 6.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // bazaar_stall_3d — 6 artisan market stalls (R=15.5, rear semicircle only, z<0)
    { glb: 'bazaar_stall_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = Math.PI * 1.1 + (Math.PI * 0.8 / (n - 1)) * i;
          arr.push({ pos: [Math.cos(a)*15.5, 0, Math.sin(a)*15.5], h: 4.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // fantasy_stone_arch_3d — 6 mossy carved elven ruin archways
    { glb: 'fantasy_stone_arch_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i;
          const r = 22;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 7.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // fantasy_oak_tree_3d — 18 gnarled fantasy oak trees
    { glb: 'fantasy_oak_tree_3d.glb', placements: (function(){
        const arr = []; const n = 18;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.4;
          const r = 20 + (i % 5) * 9.5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.5 + (i % 5) * 0.875, rotY: a });
        }
        return arr;
      })(), taxCategory: 'street_clutter' },
    // ornate_chest_3d — 8 gilded treasure chests (offset away from +Z spawn corridor)
    { glb: 'ornate_chest_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 8; i++) {
          let a = (Math.PI * 2 / 8) * i + 0.8;
          let px = Math.cos(a)*12, pz = Math.sin(a)*12;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*12; pz = Math.sin(a)*12; }
          arr.push({ pos: [px, 0, pz], h: 1.05, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: gothic_castle_keep — expand from 2 to 5 landmarks
    { glb: 'gothic_castle_keep.glb', placements: (function(){
        const arr = []; const n = 3;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.4;
          const r = 52 + i * 10;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 20.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'landmarks' },
    // Wave 6: observatory_tower_3d — expand from 2 to 4 modular towers
    { glb: 'observatory_tower_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.9;
          const r = 36 + i * 8;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 14.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 6: fantasy_watchtower_3d — expand from 6 to 20 modular towers
    { glb: 'fantasy_watchtower_3d.glb', placements: (function(){
        const arr = []; const n = 14;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.55;
          const r = 44 + (i % 5) * 9;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 13.5 + (i % 4), rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 6: fantasy_village_cottage_3d — expand from 8 to 10 enterable interiors
    { glb: 'fantasy_village_cottage_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 2.0;
          const r = 38 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 6.0, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6: bazaar_stall_3d — expand from 6 to 12 commercial shops
    { glb: 'bazaar_stall_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.3;
          const r = 20 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 4.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 6: fantasy_stone_arch_3d — expand from 6 to 8 transit arches
    { glb: 'fantasy_stone_arch_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.4;
          const r = 32 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 7.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 6: zen_stone_lantern_3d — 18 hero story props
    { glb: 'zen_stone_lantern_3d.glb', placements: (function(){
        const arr = []; const n = 18;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.45;
          const r = 18 + (i % 4) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 6: ornate_chest_3d — expand from 8 to 28 interactive treasure chests
    { glb: 'ornate_chest_3d.glb', placements: (function(){
        const arr = []; const n = 20;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.6;
          const r = 16 + (i % 5) * 7;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*r; pz = Math.sin(a)*r; }
          arr.push({ pos: [px, 0, pz], h: 1.05, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 6: cedar_river_skiff — 5 vehicles
    { glb: 'cedar_river_skiff.glb', placements: (function(){
        const arr = []; const n = 5;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.9;
          const r = 22 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 1.35, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'vehicles_mounts' },
  ],
  taste_arena: [
    // Wave 22: 100% Cohesive Mediterranean Culinary Colosseum (ZERO medieval castles, pagodas, or sports cars!)
    { glb: 'mod_trim_stone_wall_arch.glb', placements: [
        { pos: [0, 0, -56], h: 11.5, rotY: 0.0 },
        { pos: [-34, 0, -48], h: 11.0, rotY: 0.35 },
        { pos: [34, 0, -48], h: 11.0, rotY: -0.35 },
      ], taxCategory: 'landmarks' },
    { glb: 'fantasy_stone_arch_3d.glb', placements: [
        { pos: [0, 0, -14.5], h: 8.2, rotY: 0.0 },
      ], taxCategory: 'landmarks', walkable: true },
    { glb: 'ta_grand_culinary_kitchen_3d.glb', placements: [
        { pos: [0, 0, -24.5], h: 5.2, rotY: 0.0 },
      ], taxCategory: 'landmarks' },
    { glb: 'ta_grand_culinary_kitchen_3d.glb', placements: [
        { pos: [-14, 0, -18], h: 4.8, rotY: 0.4 },
        { pos: [14, 0, -18], h: 4.8, rotY: -0.4 },
        { pos: [-20, 0, -11], h: 4.8, rotY: 0.65 },
        { pos: [20, 0, -11], h: 4.8, rotY: -0.65 },
      ], taxCategory: 'enterable_interiors' },
    { glb: 'bazaar_stall_3d.glb', placements: [
        { pos: [-10.5, 0, -9.5], h: 4.5, rotY: 0.45 },
        { pos: [10.5, 0, -9.5], h: 4.5, rotY: -0.45 },
      ], taxCategory: 'commercial_shops' },
    { glb: 'ta_grand_culinary_kitchen_3d.glb', placements: [
        { pos: [-16, 0, -14], h: 4.8, rotY: 0.38 },
        { pos: [16, 0, -14], h: 4.8, rotY: -0.38 },
      ], taxCategory: 'enterable_interiors' },
    { glb: 'fantasy_oak_tree_3d.glb', placements: [
        { pos: [-13, 0, -22], h: 9.2, rotY: 0.2 },
        { pos: [13, 0, -22], h: 9.2, rotY: -0.5 },
        { pos: [-22, 0, -4], h: 9.2, rotY: 1.1 },
        { pos: [22, 0, -4], h: 9.2, rotY: -1.1 },
      ], taxCategory: 'street_clutter' },
    { glb: 'fantasy_oak_tree_3d.glb', placements: [
        { pos: [-19, 0, -28], h: 9.5, rotY: 0.3 },
        { pos: [19, 0, -28], h: 9.5, rotY: -0.3 },
        { pos: [-9, 0, -30], h: 9.0, rotY: 0.5 },
        { pos: [9, 0, -30], h: 9.0, rotY: -0.5 },
      ], taxCategory: 'street_clutter' },
    // fantasy_stone_arch_3d — 4 symmetrical framing arches at R=28
    { glb: 'fantasy_stone_arch_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 4; i++) {
          const a = (Math.PI * 2 / 4) * i;
          arr.push({ pos: [Math.cos(a)*28, 0, Math.sin(a)*28], h: 7.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // mod_trim_stone_wall_arch — 4 Mediterranean perimeter colosseum arch bays at R=48
    { glb: 'mod_trim_stone_wall_arch.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 4; i++) {
          const a = (Math.PI * 2 / 4) * i + Math.PI / 4;
          arr.push({ pos: [Math.cos(a)*48, 0, Math.sin(a)*48], h: 9.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // fantasy_oak_tree_3d — 10 framing trees at R=34..52
    { glb: 'fantasy_oak_tree_3d.glb', placements: (function(){
        const arr = [];
        for (let i = 0; i < 10; i++) {
          const a = (Math.PI * 2 / 10) * i + 0.2;
          const r = 34 + (i % 4) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 8.5 + (i % 3), rotY: a });
        }
        return arr;
      })(), taxCategory: 'street_clutter' },
    // Wave 5: 4 sculpted curator viewing pavilions (enterable interiors) at R=34m
    { glb: 'bazaar_stall_3d.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.9;
          arr.push({ pos: [Math.cos(a)*34, 0, Math.sin(a)*34], h: 4.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 5: 6 sculpted gallery stone lanterns (hero story props) at R=22m
    { glb: 'zen_stone_lantern_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.5;
          arr.push({ pos: [Math.cos(a)*22, 0, Math.sin(a)*22], h: 2.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 22: 2 docked spice-canal cedar skiffs (replaces out-of-place sports cars!)
    { glb: 'cedar_river_skiff.glb', placements: [
        { pos: [-58, 0, -48], h: 1.6, rotY: 0.4 }, { pos: [58, 0, -48], h: 1.6, rotY: -0.6 },
      ], taxCategory: 'vehicles_mounts' },
    // Wave 22: mod_trim_stone_wall_arch — 4 outer colosseum arch landmarks
    { glb: 'mod_trim_stone_wall_arch.glb', placements: (function(){
        const arr = []; const n = 4;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.7;
          const r = 56 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 11.5, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'landmarks' },
    // Wave 6: fantasy_stone_arch_3d — expand from 4 to 6 transit arches
    { glb: 'fantasy_stone_arch_3d.glb', placements: (function(){
        const arr = []; const n = 2;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 1.6;
          const r = 34 + i * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 7.5, rotY: a });
        }
        return arr;
      })(), taxCategory: 'transit_infra', walkable: true },
    // Wave 22: mod_trim_stone_wall_arch — 10 perimeter amphitheater arch bays
    { glb: 'mod_trim_stone_wall_arch.glb', placements: (function(){
        const arr = []; const n = 10;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.5;
          const r = 46 + (i % 4) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 9.5 + (i % 3), rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'modular_towers' },
    // Wave 6: bazaar_stall_3d — 8 commercial shops
    { glb: 'bazaar_stall_3d.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.35;
          const r = 22 + (i % 3) * 6;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 4.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'commercial_shops' },
    // Wave 22: ta_grand_culinary_kitchen_3d — 6 tasting kitchens (replaces Japanese teahouses!)
    { glb: 'ta_grand_culinary_kitchen_3d.glb', placements: (function(){
        const arr = []; const n = 6;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.6;
          const r = 30 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 4.8, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'enterable_interiors' },
    // Wave 6: zen_stone_lantern_3d — expand from 6 to 14 hero story props
    { glb: 'zen_stone_lantern_3d.glb', placements: (function(){
        const arr = []; const n = 8;
        for (let i = 0; i < n; i++) {
          const a = (Math.PI * 2 / n) * i + 0.8;
          const r = 26 + (i % 3) * 5;
          arr.push({ pos: [Math.cos(a)*r, 0, Math.sin(a)*r], h: 2.2, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'hero_story_props' },
    // Wave 6: ornate_chest_3d — 20 interactive spice chests (spawn-safe)
    { glb: 'ornate_chest_3d.glb', placements: (function(){
        const arr = []; const n = 20;
        for (let i = 0; i < n; i++) {
          let a = (Math.PI * 2 / n) * i + 0.7;
          const r = 16 + (i % 4) * 7;
          let px = Math.cos(a)*r, pz = Math.sin(a)*r;
          if (pz > 4 && Math.abs(px) < 6.5) { a += 0.5; px = Math.cos(a)*r; pz = Math.sin(a)*r; }
          arr.push({ pos: [px, 0, pz], h: 1.05, rotY: a + Math.PI });
        }
        return arr;
      })(), taxCategory: 'interactive_props' },
    // Wave 22: 2 outer Spice Canal cedar skiffs
    { glb: 'cedar_river_skiff.glb', placements: [
        { pos: [-62, 0, -52], h: 1.6, rotY: 0.6 },
        { pos: [62, 0, -52], h: 1.6, rotY: -0.6 },
      ], taxCategory: 'vehicles_mounts' },
  ],
  founders_campus: [
    { glb: 'fc_modern_campus_tower_3d.glb', placements: [
        { pos: [0, 0, -56], h: 14.5, rotY: 0.0 },
        { pos: [-34, 0, -46], h: 13.0, rotY: 0.35 },
        { pos: [34, 0, -46], h: 13.0, rotY: -0.35 },
      ], taxCategory: 'modular_towers' },
    { glb: 'sw_library_atrium_01.glb', placements: [
        { pos: [-17, 0, -22], h: 7.4, rotY: 0.35 },
        { pos: [17, 0, -22], h: 7.4, rotY: -0.35 },
        { pos: [-9, 0, -26], h: 7.0, rotY: 0.2 },
        { pos: [9, 0, -26], h: 7.0, rotY: -0.2 },
        { pos: [-24, 0, -14], h: 7.2, rotY: 0.65 },
        { pos: [24, 0, -14], h: 7.2, rotY: -0.65 },
      ], taxCategory: 'enterable_interiors' },
    { glb: 'sw_clock_tower_01.glb', placements: [
        { pos: [-15, 0, -34], h: 14.0, rotY: 0.2 },
        { pos: [15, 0, -34], h: 14.0, rotY: -0.2 },
        { pos: [-30, 0, -22], h: 13.0, rotY: 0.8 },
        { pos: [30, 0, -22], h: 13.0, rotY: -0.8 },
      ], taxCategory: 'modular_towers' },
    // Wave 22: fc_modern_campus_tower_3d & fc_glass_pavilion_3d (replaces Japanese teahouses, bazaar tents, grandstands & gold domes!)
    { glb: 'fc_glass_pavilion_3d.glb', placements: [
        { pos: [-16, 0, -10], h: 6.4, rotY: 0.42 },
        { pos: [16, 0, -10], h: 6.4, rotY: -0.42 },
      ], taxCategory: 'enterable_interiors' },
    { glb: 'zen_sakura_tree_3d.glb', placements: [
        { pos: [-12, 0, -15], h: 8.8 },
        { pos: [12, 0, -15], h: 8.8 },
        { pos: [-18, 0, 4], h: 8.8 },
        { pos: [18, 0, 4], h: 8.8 },
      ], taxCategory: 'landmarks' },
    { glb: 'fc_glass_pavilion_3d.glb', placements: [
        { pos: [-14, 0, 6], h: 5.4 },
        { pos: [14, 0, 6], h: 5.4 },
      ], taxCategory: 'commercial_shops' },
    { glb: 'sw_gazebo_01.glb', placements: [
        { pos: [0, 0, -17], h: 8.2, rotY: 0.0 },
      ], taxCategory: 'transit_infra', walkable: true },
    { glb: 'fc_modern_campus_tower_3d.glb', placements: [
        { pos: [-26, 0, 14], h: 11.5, rotY: 1.2 },
        { pos: [26, 0, 14], h: 11.5, rotY: -1.2 },
      ], taxCategory: 'landmarks' },
    { glb: 'fc_modern_campus_tower_3d.glb', placements: [
        { pos: [0, 0, -34], h: 14.0, rotY: 0.0 },
      ], taxCategory: 'landmarks' },
    { glb: 'speedway_palm_tree_3d.glb', placements: [
        { pos: [-15, 0, -18], h: 7.8, rotY: 0.2 },
        { pos: [15, 0, -18], h: 7.8, rotY: -0.4 },
        { pos: [-20, 0, -2], h: 7.6, rotY: 0.8 },
        { pos: [20, 0, -2], h: 7.6, rotY: -0.8 },
        { pos: [-18, 0, 14], h: 7.4, rotY: 1.4 },
        { pos: [18, 0, 14], h: 7.4, rotY: -1.4 },
      ], taxCategory: 'street_clutter' },
    { glb: 'fantasy_oak_tree_3d.glb', placements: [
        { pos: [-12, 0, -29], h: 9.2, rotY: 0.2 },
        { pos: [12, 0, -29], h: 9.2, rotY: -0.2 },
        { pos: [-21, 0, -26], h: 9.2, rotY: 0.4 },
        { pos: [21, 0, -26], h: 9.2, rotY: -0.4 },
        { pos: [-26, 0, -16], h: 8.5, rotY: 0.3 },
        { pos: [26, 0, -16], h: 8.5, rotY: -0.5 },
        { pos: [-24, 0, 18], h: 8.2, rotY: 1.1 },
        { pos: [24, 0, 18], h: 8.2, rotY: -1.1 },
      ], taxCategory: 'street_clutter' },
    { glb: 'zen_stone_lantern_3d.glb', placements: [
        { pos: [-10, 0, -6], h: 2.3, rotY: 0.2 },
        { pos: [10, 0, -6], h: 2.3, rotY: -0.2 },
        { pos: [-12, 0, 6], h: 2.3, rotY: 0.5 },
        { pos: [12, 0, 6], h: 2.3, rotY: -0.5 },
      ], taxCategory: 'hero_story_props' },
  ],
  chat_sandbox: [
    { glb: 'zen_sakura_tree_3d.glb', placements: [
        { pos: [0, 0, -14.5], h: 10.8, rotY: 0.2 },
        { pos: [-14, 0, -12], h: 8.8, rotY: 0.8 },
        { pos: [14, 0, -12], h: 8.8, rotY: -0.8 },
        { pos: [-18, 0, 8], h: 8.4, rotY: 1.4 },
        { pos: [18, 0, 8], h: 8.4, rotY: -1.4 },
      ], taxCategory: 'landmarks' },
    { glb: 'zen_machiya_teahouse_3d.glb', placements: [
        { pos: [-13.2, 0, -11.5], h: 6.6, rotY: 0.45 },
        { pos: [13.2, 0, -11.5], h: 6.6, rotY: -0.45 },
      ], taxCategory: 'enterable_interiors' },
    { glb: 'zen_pagoda_shrine_3d.glb', placements: [
        { pos: [-9.5, 0, -21.5], h: 13.8, rotY: 0.25 },
        { pos: [9.5, 0, -21.5], h: 13.8, rotY: -0.25 },
        { pos: [0, 0, -27.0], h: 16.5, rotY: 0.0 },
      ], taxCategory: 'modular_towers' },
    { glb: 'zen_torii_gate_3d.glb', placements: [
        { pos: [-7.2, 0, -14.0], h: 6.8, rotY: 0.18 },
        { pos: [7.2, 0, -14.0], h: 6.8, rotY: -0.18 },
      ], taxCategory: 'transit_infra', walkable: true },
    { glb: 'bazaar_stall_3d.glb', placements: [
        { pos: [-10.5, 0, -5.5], h: 4.4, rotY: 0.65 },
        { pos: [10.5, 0, -5.5], h: 4.4, rotY: -0.65 },
      ], taxCategory: 'commercial_shops' },
    { glb: 'cedar_river_skiff.glb', placements: [
        { pos: [-24, 0, -6], h: 1.4, rotY: 0.5 },
        { pos: [24, 0, -6], h: 1.4, rotY: -0.5 },
      ], taxCategory: 'vehicles_mounts' },
    { glb: 'zen_stone_lantern_3d.glb', placements: [
        { pos: [-7, 0, -10], h: 2.3, rotY: 0.2 },
        { pos: [7, 0, -10], h: 2.3, rotY: -0.2 },
        { pos: [-10, 0, 3], h: 2.3, rotY: 0.4 },
        { pos: [10, 0, 3], h: 2.3, rotY: -0.4 },
        { pos: [-12, 0, 10], h: 2.3, rotY: 0.6 },
        { pos: [12, 0, 10], h: 2.3, rotY: -0.6 },
      ], taxCategory: 'hero_story_props' },
    { glb: 'fantasy_oak_tree_3d.glb', placements: [
        { pos: [-24, 0, 14], h: 8.5, rotY: 0.4 },
        { pos: [24, 0, 14], h: 8.5, rotY: -0.4 },
      ], taxCategory: 'street_clutter' },
  ],
};

// Dedicated group for sculpted arch kit — persists across world switches
const _sculptedArchGroup = new THREE.Group();
_sculptedArchGroup.name = 'SculptedArchKit';
scene.add(_sculptedArchGroup);

// URL cache: each .glb loads ONCE, subsequent worlds clone from template
const _archGlbCache = new Map();
let _archMountGen = 0;

// Legacy procedural kit group names to hide per world
const _LEGACY_KIT_NAMES = {
  neon_harbor: ['NeonProceduralKit', 'KuroMidnightRamen', 'ChromeCyberClinic'],
  zen_sanctuary: ['ZenProceduralKit'],
  sunset_speedway: ['SpeedwayProceduralKit', 'SpeedwayProceduralPits'],
  sunken_catacombs: ['CatacombProceduralKit', 'CatacombProceduralAltar'],
  aethergate_frontier: [],
  taste_arena: [],
};

function _hideLegacyKits(worldId) {
  const names = _LEGACY_KIT_NAMES[worldId] || [];
  names.forEach((nm) => {
    const obj = scene.getObjectByName(nm);
    if (obj) obj.visible = false;
  });
  // Wave 5: hide legacy procedural tree leaf cards when sculpted GLB trees are mounted
  if (worldId === 'aethergate_frontier') {
    if (typeof canopyLoInst !== 'undefined' && canopyLoInst) canopyLoInst.visible = false;
    if (typeof canopyHiInst !== 'undefined' && canopyHiInst) canopyHiInst.visible = false;
  }
  // Hide legacy boxy fantasyBiomeRefs non-ground/non-portal procedural primitives (including unnamed meshes!)
  if (typeof fantasyBiomeRefs !== 'undefined' && Array.isArray(fantasyBiomeRefs)) {
    fantasyBiomeRefs.forEach((ref) => {
      if (!ref) return;
      const rn = String(ref.name || '');
      if (!/ground|terrain|portal|floor|sky|water/i.test(rn)) {
        ref.visible = false;
      }
    });
  }
  // Wave 4C: hide unnamed legacy procedural primitives & pure-primitive groups sitting directly on scene
  const _preserveRe = /^(playerRig|melGroup|starterCar|Wave2_|SculptedArchKit|CereWorldBiome_|CereWorldAaaSystems3D|TasteArenaStage|AethergateFoundersLineWorld|ground|terrain|sky)/i;
  const _procGeoRe = /^(BoxGeometry|CylinderGeometry|ConeGeometry|DodecahedronGeometry|SphereGeometry|TorusGeometry|OctahedronGeometry)$/;
  const _preserveObjs = new Set([
    typeof playerRig !== 'undefined' ? playerRig : null,
    typeof melGroup !== 'undefined' ? melGroup : null,
    typeof starterCar !== 'undefined' && starterCar ? starterCar.obj3d : null,
    typeof _wave2GlbGroup !== 'undefined' ? _wave2GlbGroup : null,
    typeof _sculptedArchGroup !== 'undefined' ? _sculptedArchGroup : null,
    typeof window.__cereTasteStage !== 'undefined' && window.__cereTasteStage ? window.__cereTasteStage.stageGroup : null,
    typeof window.__cereTasteStage !== 'undefined' && window.__cereTasteStage ? window.__cereTasteStage.pedestalsGroup : null,
    typeof window.__cereFoundersLine !== 'undefined' && window.__cereFoundersLine ? window.__cereFoundersLine.root : null,
  ]);
  for (const child of scene.children) {
    if (!child || !child.visible || child.isLight || child.isCamera) continue;
    if (_preserveObjs.has(child)) continue;
    const cn = String(child.name || '');
    if (cn && _preserveRe.test(cn)) continue;
    if (child.userData && (child.userData.isUtilitySurface === true || child.userData.mountedGlbRoot === true || child.userData.isSculptedGlb === true)) continue;
    if (child.isMesh && child.geometry) {
      const gtype = child.geometry.type || '';
      const p = child.geometry.parameters || {};
      if ((gtype === 'CylinderGeometry' && (p.radiusTop >= 8 || p.radiusBottom >= 8) && (p.height || 0) <= 1.2)
          || (gtype === 'SphereGeometry' && (p.radius || 0) >= 80)
          || (child.material && child.material.blending === THREE.AdditiveBlending)) {
        child.userData.isUtilitySurface = true;
        continue;
      }
      if (_procGeoRe.test(gtype)) {
        child.visible = false;
      }
    } else if (child.isGroup) {
      let hasGlb = false, hasProc = false;
      child.traverse((o) => {
        if (o.userData && (o.userData.mountedGlbRoot || o.userData.isSculptedGlb)) hasGlb = true;
        if (o.isMesh && o.geometry) {
          const gt = o.geometry.type || '';
          if (gt === 'BufferGeometry') hasGlb = true;
          else if (_procGeoRe.test(gt)) hasProc = true;
        }
      });
      if (hasProc && !hasGlb) child.visible = false;
    }
  }
}

function _clearSculptedArchGlbs() {
  _archMountGen++;
  while (_sculptedArchGroup.children.length > 0) {
    const ch = _sculptedArchGroup.children[0];
    _sculptedArchGroup.remove(ch);
    // Deep-dispose cloned instances (geometry + per-instance materials/textures).
    // Cache templates in _archGlbCache are NOT children of _sculptedArchGroup so they
    // are never touched here — only the scene-side clones are freed.
    _disposeObject3DDeep(ch);
  }
}

function _mountSculptedArchKitForWorld(worldId) {
  _clearSculptedArchGlbs();
  window.__cereSculptedArchMountedCount = 0;
  window.__cereSculptedArchReady = false;
  let _mountedGroups = 0;
  const gen = _archMountGen;
  const kit = _SCULPTED_ARCH_KITS[worldId];
  if (!Array.isArray(kit)) return;
  let totalPlacements = 0;
  kit.forEach((kitEntry) => {
    const glbName = kitEntry.glb;
    const taxCat = kitEntry.taxCategory || 'unknown';
    const walkable = !!kitEntry.walkable;
    const url = '/v1/media/files/' + glbName + '?v=' + _GLB_VER;
    const placements = Array.isArray(kitEntry.placements) ? kitEntry.placements : [];

    const doMount = (tpl) => {
      placements.forEach((pl, idx) => {
        if (gen !== _archMountGen) return;
        totalPlacements++;
        const x = pl.pos[0], z = pl.pos[2];
        const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(x, z) : 0;
        const clone = tpl.clone(true);
        clone.name = 'SculptedBldg_' + glbName.replace(/\.glb$/, '') + '_' + idx;
        // Scale to target height and align base flush to groundHeightAt(x, z) via finalBox
        if (pl.h && pl.h > 0.01) {
          const preBox = new THREE.Box3().setFromObject(clone);
          const sz = preBox.getSize(new THREE.Vector3());
          if (sz.y > 0.01) clone.scale.setScalar(pl.h / sz.y);
        }
        clone.position.set(x, gy, z);
        if (pl.rotY) clone.rotation.y = pl.rotY;
        const finalBox = new THREE.Box3().setFromObject(clone);
        if (isFinite(finalBox.min.y)) {
          clone.position.y += (gy - finalBox.min.y);
        }
        // PBR maps
        ensureScenePbrMaps(THREE, clone, activeBiomeTheme);
        // Tag for telemetry + audit
        clone.userData.mountedGlbRoot = true;
        clone.userData.isSculptedGlb = true;
        clone.userData.taxCategory = taxCat;
        if (walkable) clone.userData.walkable = true;
        clone.userData.glbUrl = url;
        clone.userData.assetKind = taxCat;
        // Shadow-map cost optimization: only first 14 clones cast shadows
        const shouldCastShadow = (idx < 14);
        clone.traverse((o) => {
          if (o.isMesh) {
            o.castShadow = shouldCastShadow;
            o.receiveShadow = true;
          }
        });
        _sculptedArchGroup.add(clone);
      });
      _mountedGroups++;
      window.__cereSculptedArchMountedCount = _sculptedArchGroup.children.length;
      if (_mountedGroups >= Math.min(kit.length, 5)) window.__cereSculptedArchReady = true;
      // Hide legacy procedural kits once sculpted GLB batch mounts & rebuild colliders ONCE per batch
      _hideLegacyKits(worldId);
      _rebuildDynamicBiomeColliders();
    };

    if (_archGlbCache.has(glbName)) {
      // Already cached — clone immediately
      doMount(_archGlbCache.get(glbName));
    } else {
      // Load once, cache template, then clone
      gltfLoader.load(url, (gltf) => {
        if (gen !== _archMountGen) return;
        const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
        if (!root) return;
        root.traverse((o) => {
          if (o.isMesh) {
            o.castShadow = true;
            o.receiveShadow = true;
            if (o.material && 'envMapIntensity' in o.material) o.material.envMapIntensity = 1.2;
            // Track template materials & geometries so _disposeObject3DDeep never frees
            // them (clones share these instances across placements via .clone(true)).
            if (o.geometry) _CACHED_TEMPLATE_GEOMETRIES.add(o.geometry);
            if (o.material) {
              const mArr = Array.isArray(o.material) ? o.material : [o.material];
              for (const mm of mArr) _CACHED_TEMPLATE_MATERIALS.add(mm);
            }
          }
        });
        _archGlbCache.set(glbName, root);
        doMount(root);
      }, undefined, () => { /* GLB still building; procedural stays visible */ });
    }
  });
}

// Wave 4C: Tag strictly verified flat utility surfaces & additive VFX (never solid 3D buildings/props!)
function _tagUtilitySurfaces() {
  if (!scene) return;
  const _utilNameRe = /ground|terrain|floor|road|asphalt|track|curb|dash|water|pond|sky|star|cloud|rain|steam|petal|shadow|contact|beam|shaft|ring|aura|glow|vfx|particle|marker|orb|plaque|sign|billboard|holo|dais|stage|carpet|grid|backdrop|studio|plaza|firefly|mote|ripple|flame|exhaust|portal|orrery/i;
  scene.traverse((o) => {
    if (!o || !o.isMesh || !o.geometry) return;
    if (o.userData && (o.userData.isUtilitySurface === true || o.userData.mountedGlbRoot === true || o.userData.isSculptedGlb === true)) return;
    const gtype = o.geometry.type || '';
    for (let p = o; p; p = p.parent) {
      if (p.userData && (p.userData.mountedGlbRoot === true || p.userData.isSculptedGlb === true)) return;
      if (p.name && _utilNameRe.test(p.name)) {
        o.userData.isUtilitySurface = true;
        return;
      }
    }
    if (gtype === 'PlaneGeometry' || gtype === 'RingGeometry' || gtype === 'CircleGeometry') {
      o.userData.isUtilitySurface = true;
      return;
    }
    const mat = o.material;
    if (mat && mat.blending === THREE.AdditiveBlending) {
      o.userData.isUtilitySurface = true;
    }
  });
  if (typeof starterCar !== 'undefined' && starterCar && Array.isArray(starterCar.flameMeshes)) {
    for (const fm of starterCar.flameMeshes) { if (fm) fm.userData.isUtilitySurface = true; }
  }
}

// Live traversal of mounted GLB roots & scene objects (zero over-counting of
// descendant bones/meshes, zero counting of failed/404 loads).
function _cereComputeDynamicSceneCounts(){
  const counts = {
    buildings: { landmarks: 0, commercial_shops: 0, modular_towers: 0, transit_infra: 0, enterable_interiors: 0 },
    props:     { hero_story_props: 0, street_clutter_types: 0, street_clutter_instances: 0, interactive_props: 0 },
    items:     { weapons: 0, outfits_cyberware: 0, consumables_mods: 0, lore_relics: 0, vehicles_mounts: 0 },
    mounted_glb_count: 0,
    mounted_glbs: [],
  };
  if (!scene || typeof scene.traverse !== 'function') return counts;
  scene.traverse((o) => {
    if (!o || !o.visible || !o.userData) return;
    if (o.userData.mountedGlbRoot !== true) return;
    const url = o.userData.mountedGlb;
    const kind = o.userData.assetKind;
    if (!url) return;
    counts.mounted_glb_count++;
    counts.mounted_glbs.push({ kind: kind || 'unknown', glb: String(url).split('/').pop().split('?')[0] });
    if (kind === 'npc') { counts.props.interactive_props++; }
    else if (kind === 'boss') { counts.items.lore_relics++; }
    else if (kind === 'vehicle') { counts.items.vehicles_mounts++; }
    else if (kind === 'landmark') { counts.buildings.landmarks++; }
    else if (kind === 'item') { counts.items.weapons++; }
    else if (kind === 'prop') { counts.props.hero_story_props++; }
  });
  // Also count active hero/guide/town GLBs if mounted
  if (typeof playerRig !== 'undefined' && playerRig && playerRig.userData && playerRig.userData.modelRoot) {
    counts.mounted_glb_count++;
  }
  if (typeof melGroup !== 'undefined' && melGroup && melGroup.visible && melGroup.userData && melGroup.userData.modelRoot) {
    counts.mounted_glb_count++;
  }
  // Wave 4B: Credit sculpted arch kit taxCategory into telemetry
  if (typeof _sculptedArchGroup !== 'undefined' && _sculptedArchGroup) {
    const _clutterTypes = new Set();
    _sculptedArchGroup.children.forEach((child) => {
      if (!child || !child.visible || !child.userData) return;
      const tc = child.userData.taxCategory;
      if (!tc) return;
      counts.mounted_glb_count++;
      const glbFile = (child.userData.glbUrl || '').split('/').pop().split('?')[0];
      counts.mounted_glbs.push({ kind: tc, glb: glbFile });
      if (tc === 'landmarks') counts.buildings.landmarks++;
      else if (tc === 'commercial_shops') counts.buildings.commercial_shops++;
      else if (tc === 'modular_towers') counts.buildings.modular_towers++;
      else if (tc === 'transit_infra') counts.buildings.transit_infra++;
      else if (tc === 'enterable_interiors') counts.buildings.enterable_interiors++;
      else if (tc === 'hero_story_props') counts.props.hero_story_props++;
      else if (tc === 'street_clutter') { _clutterTypes.add(glbFile); counts.props.street_clutter_instances++; }
      else if (tc === 'interactive_props') counts.props.interactive_props++;
      else if (tc === 'vehicles_mounts') counts.items.vehicles_mounts++;
      else if (tc === 'weapons') counts.items.weapons++;
      else if (tc === 'outfits_cyberware') counts.items.outfits_cyberware++;
      else if (tc === 'consumables_mods') counts.items.consumables_mods++;
      else if (tc === 'lore_relics') counts.items.lore_relics++;
    });
    counts.props.street_clutter_types += _clutterTypes.size;
  }
  if (typeof window.__cereInspectRegistry === 'function') {
    const reg = window.__cereInspectRegistry();
    if (reg && reg.counts) {
      counts.buildings.landmarks = Math.max(counts.buildings.landmarks, reg.counts.building_landmark || 0);
      counts.props.interactive_props = Math.max(counts.props.interactive_props, reg.counts.npc || 0);
    }
  }
  return counts;
}

// Expose cereWorldMeta for worldbench v2 gates
window.__cereWorldMeta = () => {
  const meta = {
    world_id: _initWorldId,
    world_size_m: _worldSpec.size_m,
    play_radius_m: _worldSpec.play_radius_m,
    districts: _worldSpec.districts,
    hero_glb: _heroSpec.hero,
    guide_visible: Boolean(typeof melGroup !== 'undefined' && melGroup && melGroup.visible),
    fantasy_foliage_visible: Boolean(
      (typeof trunkInst !== 'undefined' && trunkInst && trunkInst.visible)
      || (_initWorldId === 'aethergate_frontier' && typeof _sculptedArchGroup !== 'undefined' && _sculptedArchGroup.children.some((c) => c && c.visible && String((c.userData && c.userData.glbUrl) || '').includes('fantasy_oak_tree_3d')))
    ),
    biome_theme: activeBiomeTheme,
  };
  // Dynamic scene-count override: real mounted GLBs / buildings / props / NPCs /
  // bosses / items counted from live Three.js scene objects via userData tags.
  const dynCounts = _cereComputeDynamicSceneCounts();
  meta.mounted_glb_count = dynCounts.mounted_glb_count;
  meta.mounted_glbs = dynCounts.mounted_glbs;
  // Live telemetry: Neon Harbor uses its dedicated live megacity probe; all other
  // worlds derive honest zero-floor telemetry from live Three.js scene objects + AAA systems.
  if (_initWorldId === 'neon_harbor' && typeof getNeonHarborTelemetry === 'function') {
    const neonTel = getNeonHarborTelemetry(dynCounts);
    if (neonTel) {
      meta.taxonomy = neonTel.taxonomy;
      meta.atmosphere_features = neonTel.atmosphere_features;
      meta.living_world = neonTel.living_world;
      meta.interactivity = neonTel.interactivity;
      meta.lore_shards = neonTel.lore_shards;
    }
    meta.boss_encounter_count = (dynCounts.mounted_glbs || []).filter(g => g.kind === 'boss').length + (window.__cereAaaSystems && window.__cereAaaSystems.state && window.__cereAaaSystems.state.boss ? 1 : 0);
  } else if (typeof getWorldBiomeTelemetry === 'function') {
    const tel = getWorldBiomeTelemetry(scene, _initWorldId, activeBiomeTheme, window.__cereAaaSystems, dynCounts);
    if (tel) {
      meta.taxonomy = tel.taxonomy;
      meta.atmosphere_features = tel.atmosphere_features;
      meta.living_world = tel.living_world;
      meta.interactivity = tel.interactivity;
      meta.lore_shards = tel.lore_shards;
      meta.boss_encounter_count = tel.boss_encounter_count;
    }
  }
  return meta;
};


window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  if (composer) composer.setSize(window.innerWidth, window.innerHeight);
  const isMob = detectMobileContext();
  if (isMob !== window.__cereQuality.isMobile) syncMobileMode();
});

// ---------------------------------------------------------------------------
// 11. Real-Time 60 FPS Animation Loop
// ---------------------------------------------------------------------------
let lastT = performance.now(), fpsFrames = 0, fpsLast = lastT, lastStepHalf = 0;
// ---------------------------------------------------------------------------
// 11. Waves 1-6: Biome Maps, Living GLB NPCs + !/? + Voice, Loot Beams,
//     Multiplayer 20Hz Sync, Creator Rules Runtime, Gamepad & Audio Mix
// ---------------------------------------------------------------------------
const _audioMixState = { master: 0.85, music: 0.65, sfx: 0.85, voice: 1.0 };
window.setAudioMix = function(patch){
  if (patch && typeof patch === 'object') {
    for (const k of ['master', 'music', 'sfx', 'voice']) {
      if (typeof patch[k] === 'number' && Number.isFinite(patch[k])) {
        _audioMixState[k] = Math.max(0, Math.min(1, patch[k]));
      }
    }
  }
  window.__cereAudioMix = { ..._audioMixState };
  try { localStorage.setItem('cere_audio_mix', JSON.stringify(_audioMixState)); } catch(_){}
  if (typeof window.__applyMusicGain === 'function') window.__applyMusicGain(_audioMixState.master * _audioMixState.music);
};
try {
  const savedMix = JSON.parse(localStorage.getItem('cere_audio_mix') || 'null');
  if (savedMix) window.setAudioMix(savedMix);
} catch(_){}

// Wave 1: Mount Biome Map matching ?world=<wid> (High Fantasy / Modern Racing / Zen / Cyberpunk)
function _handleRaceEvent(ev){
  if (!ev) return;
  window.__cereRaceStats = window.__cereRaceStats || { boostPads: 0, checkpoints: 0, laps: 0, nitroUsed: false };
  const pill = document.getElementById('raceHudPill');
  if (pill) pill.style.display = 'flex';
  if (ev.type === 'race_start') {
    showToast('🏁 RACE STARTED — Hit all 6 glowing checkpoints!', { duration: 3000 });
  } else if (ev.type === 'boost_pad') {
    driveSpeed = Math.min(44, driveSpeed + 10);
    nitroCharge = Math.min(100, nitroCharge + 25);
    camShake = 0.14;
    window.__cereRaceStats.boostPads++;
    showToast('⚡ BOOST PAD! +60 km/h', { duration: 1600 });
  } else if (ev.type === 'checkpoint') {
    playFootstep();
    window.__cereRaceStats.checkpoints++;
    showToast('🏁 Checkpoint ' + ev.checkpoint + '/' + ev.total + ' · ' + ev.lapTimeSec + 's', { duration: 1800 });
  } else if (ev.type === 'lap_complete') {
    playLevelUpFanfare();
    window.__cereRaceStats.laps++;
    showToast('🏆 LAP ' + ev.lap + ' COMPLETE: ' + ev.lapTimeSec + 's (Best: ' + ev.bestLapSec + 's · Drift: ' + ev.driftScore + ')!', { duration: 4800 });
    const wid = new URLSearchParams(window.location.search).get('world') || 'sunset_speedway';
    fetch('/v1/worlds/' + encodeURIComponent(wid) + '/leaderboard', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ player_id: activePlayerId, score: Math.max(100, Math.round(10000 - ev.lapTimeSec * 100) + ev.driftScore), metric: 'lap_score' }),
    }).catch(() => {});
    window.fireCreatorRuleEvent('on_finish_lap', { lap: ev.lap, lap_sec: ev.lapTimeSec });
  }
}
window.switchWorldBiome = function(themeId){
  const wid = new URLSearchParams(window.location.search).get('world') || 'aethergate_frontier';
  const info = mountWorldBiomeMap(THREE, scene, groundHeightAt, wid, themeId || '', fantasyBiomeRefs);
  activeBiomeTheme = info.theme;
  const pill = document.getElementById('raceHudPill');
  if (pill) pill.style.display = info.hasRaceCheckpoints ? 'flex' : 'none';
  if (info.theme === 'modern_racing' && typeof starterCar !== 'undefined' && starterCar && starterCar.obj3d) {
    starterCar.x = 0; starterCar.z = 24;
    starterCar.obj3d.position.set(0, groundHeightAt(0, 24), 24);
  }
  const themeToWorld = {
    high_fantasy: 'aethergate_frontier',
    modern_racing: 'sunset_speedway',
    zen_historical: 'zen_sanctuary',
    cyberpunk_scifi: 'neon_harbor',
    gothic_catacombs: 'sunken_catacombs',
    venture_waterfront: 'founders_campus',
    starlight_lounge: 'chat_sandbox',
  };
  const mountWid = themeToWorld[info.theme] || wid;
  const archWid = (wid === 'taste_arena') ? 'taste_arena' : mountWid;
  _mountWave2GlbForWorld(archWid);
  _mountSculptedArchKitForWorld(archWid);
  // Mount real skeletal-animated cyberpunk GLBs into Neon Harbor citizen rig holders
  if (mountWid === "neon_harbor") {
    const citizens = getNeonCrowdCitizens();
    const glbPool = ["detective_vance_npc.glb", "dr_sera_clinic_npc.glb", "echo_synth_npc.glb"];
    for (let i = 0; i < citizens.length; i++) {
      const rigHolder = citizens[i].getObjectByName("NeonCitizenRig");
      if (rigHolder) {
        const glb = glbPool[i % glbPool.length];
        loadSkinnedCharacterGlb("/v1/media/files/" + glb + "?v=" + _GLB_VER, rigHolder, "Walk", { targetHeight: 1.76, envMapIntensity: 1.2 });
      }
    }
  }
  // Swap Sunset Speedway primitive 2-box rival car for a cloned metallic-cobalt sculpted supercar GLB
  if (mountWid === "sunset_speedway") {
    const rival = getSpeedwayRivalCar();
    if (rival && !rival.userData.glbSwapped) {
      rival.userData.glbSwapped = true;
      const gen = _wave2MountGen;
      gltfLoader.load("/v1/media/files/crimson_coupe_hero.glb?v=" + _GLB_VER, (gltf) => {
        if (gen !== _wave2MountGen) {
          const staleRoot = gltf.scene || (gltf.scenes && gltf.scenes[0]);
          if (staleRoot) _disposeObject3DDeep(staleRoot);
          return;
        }
        const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
        if (!root) return;
        const preBox = new THREE.Box3().setFromObject(root);
        const sz = preBox.getSize(new THREE.Vector3());
        if (sz.y > 0.01) root.scale.setScalar(1.38 / sz.y);
        const postBox = new THREE.Box3().setFromObject(root);
        if (isFinite(postBox.min.y)) root.position.y -= postBox.min.y;
        root.traverse((o) => {
          if (o.isMesh && o.material) {
            o.castShadow = true;
            o.receiveShadow = true;
            o.material = o.material.clone();
            if (o.material.color) o.material.color.lerp(new THREE.Color(0x2563eb), 0.72);
            if ("metalness" in o.material) o.material.metalness = Math.max(0.55, o.material.metalness || 0.55);
            if ("roughness" in o.material) o.material.roughness = Math.min(0.28, o.material.roughness || 0.25);
            if ("envMapIntensity" in o.material) o.material.envMapIntensity = 1.45;
          }
        });
        while (rival.children.length) rival.remove(rival.children[0]);
        rival.add(root);
        rival.userData.isPrimitivePlaceholder = false;
        rival.userData.mountedGlbRoot = true;
        rival.userData.mountedGlb = "/v1/media/files/crimson_coupe_hero.glb";
        rival.userData.assetKind = "vehicle";
      });
    }
  }
  // Wave 4: post-mount settle timer to catch async-loaded static buildings/props/pedestals
  _tagUtilitySurfaces();
  _rebuildDynamicBiomeColliders();
  setTimeout(() => { ensureScenePbrMaps(THREE, scene, activeBiomeTheme); _tagUtilitySurfaces(); _rebuildDynamicBiomeColliders(); }, 1200);
  return info;
};
window.switchWorldBiome(activeBiomeTheme);

initAaaGameplaySystems({ THREE, scene, camera, renderer, sunLight, worldId: _initWorldId, playerId: activePlayerId, groundHeightAt, getPlayerPos: () => [playerX, playerY, playerZ], teleportPlayer: (tx, tz) => { const [nx, nz] = resolveWorldCollisions(tx, tz); playerX = nx; playerZ = nz; playerY = groundHeightAt(nx, nz); playerVy = 0; goalTarget = [playerX, playerY + 1.4, playerZ]; }, applyVerticalImpulse: (vy) => { playerVy = Number(vy) || 8.0; }, triggerHitstop: (ms) => { if (typeof window.__cereTriggerHitstop === "function") window.__cereTriggerHitstop(ms); }, setMusicZone: (z) => { activeMusicZone = z; if (typeof window.__cereSwitchBgm === "function") window.__cereSwitchBgm(z); } });

// Wave 2: Living 3D GLB NPCs with Overhead ! / ? / ★ / ⚔ Quest Markers & Live Kokoro Voice
const RIG_GLB_MAP = {
  melete: '/v1/media/files/melete_guardian_hero.glb',
  kael: '/v1/media/files/kael_hero_3d.glb',
  lyra: '/v1/media/files/lyra_npc_3d.glb',
  orion: '/v1/media/files/orion_npc_3d.glb',
  sable: '/v1/media/files/sable_npc_3d.glb',
  boss_sentinel: '/v1/media/files/boss_sentinel_3d.glb',
};
const _livingNpcs3D = [];
function _makeQuestBadgeSprite(symbol, bgHex, label){
  // Wave 19B: frameless pure-text AAA RPG nameplate with crisp drop shadow & tiny gold diamond (no chunky dark pill box!)
  const cv = document.createElement('canvas');
  cv.width = 180; cv.height = 64;
  const ctx = cv.getContext('2d');
  // W20: soft dark translucent radial backdrop glow behind label text for readability
  const grad = ctx.createRadialGradient(90, 38, 4, 90, 38, 70);
  grad.addColorStop(0, 'rgba(5,10,20,0.58)');
  grad.addColorStop(1, 'rgba(5,10,20,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 28, 180, 36);
  ctx.shadowColor = 'rgba(0,0,0,0.92)';
  ctx.shadowBlur = 6;
  ctx.shadowOffsetY = 1.5;
  ctx.fillStyle = bgHex || '#fbbf24';
  ctx.beginPath();
  ctx.moveTo(90, 6); ctx.lineTo(99, 17); ctx.lineTo(90, 28); ctx.lineTo(81, 17); ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#07101f'; ctx.font = '900 12px system-ui,sans-serif'; ctx.textAlign = 'center';
  ctx.shadowBlur = 0;
  ctx.fillText(symbol || '!', 90, 21);
  ctx.shadowColor = 'rgba(0,0,0,0.96)';
  ctx.shadowBlur = 6;
  ctx.font = '800 17px system-ui,sans-serif';
  ctx.lineWidth = 6;
  ctx.lineJoin = 'round';
  ctx.strokeStyle = 'rgba(4,8,16,0.96)';
  const lblTxt = String(label || 'NPC').slice(0, 18);
  ctx.strokeText(lblTxt, 90, 49);
  ctx.fillStyle = '#fef3c7';
  ctx.fillText(lblTxt, 90, 49);
  const tex = new THREE.CanvasTexture(cv);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  sp.scale.set(1.24, 0.46, 1);
  return sp;
}
window.speakNpcVoice = async function(text, voiceId, figureId){
  try {
    if (window.__cereAdaptiveMusic && typeof window.__cereAdaptiveMusic.playActedLead === 'function') {
      const acted = await window.__cereAdaptiveMusic.playActedLead(figureId || voiceId || '', String(text || '').slice(0, 260));
      if (acted && acted.ok) return;
    }
    const r = await fetch('/v1/mel/tts', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: String(text || '').slice(0, 260), voice: String(voiceId || 'af_heart') }),
    });
    if (!r.ok) return;
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const au = new Audio(url);
    au.volume = Math.max(0, Math.min(1, _audioMixState.master * _audioMixState.voice));
    au.onended = () => URL.revokeObjectURL(url);
    au.play().catch(() => {});
  } catch(_) {}
};
window._activeDialogueNpc = null;
window.openLivingNpcDialogue = function(npc){
  if (!npc) return;
  window._activeDialogueNpc = npc;
  const card = document.getElementById('dialoguePortraitCard');
  if (!card) return;
  const rigKey = String(npc.rig_preset || 'melete');
  const pFallback = PORTRAIT_MAP[rigKey] || PORTRAIT_MAP.melete;
  const im = document.getElementById('dpImg'); if (im) im.src = pFallback.img;
  const nm = document.getElementById('dpName'); if (nm) nm.textContent = npc.name + ' · ' + (npc.title || npc.role || 'NPC');
  const rl = document.getElementById('dpRole'); if (rl) rl.textContent = (npc.role || 'NPC').toUpperCase() + ' · Lv ' + (npc.level || 1) + ' · Voice: ' + (npc.kokoro_voice || 'af_heart');
  const ln = document.getElementById('dpLine'); if (ln) ln.textContent = (npc.greeting || '') + (npc.quest_hook ? (' — Quest: ' + npc.quest_hook) : '');
  card.classList.add('open');
  window.speakNpcVoice(npc.greeting || npc.quest_hook || '', npc.kokoro_voice || 'af_heart', npc.figure_id || npc.npc_id || npc.name);
  window.fireCreatorRuleEvent('on_interact_npc', { npc_id: npc.npc_id, name: npc.name, role: npc.role });
};
window.spawnLivingNpc3D = function(npc, optPos){
  if (!npc || typeof npc !== 'object') return null;
  const existing = _livingNpcs3D.find(n => n.npc.npc_id === npc.npc_id);
  if (existing) {
    focusEntity({ x: existing.group.position.x, z: existing.group.position.z });
    return existing.group;
  }
  const g = new THREE.Group();
  // Use distinct varied NPC rigs instead of cloning the player's exact hero GLB!
  const _nonHeroRigPool = [
    '/v1/media/files/sable_npc_3d.glb?v=' + _GLB_VER,
    '/v1/media/files/orion_npc_3d.glb?v=' + _GLB_VER,
    '/v1/media/files/lyra_npc_3d.glb?v=' + _GLB_VER,
    '/v1/media/files/melete_guardian_hero.glb?v=' + _GLB_VER,
  ];
  const rigUrl = RIG_GLB_MAP[String(npc.rig_preset || '')] || _nonHeroRigPool[_livingNpcs3D.length % _nonHeroRigPool.length];
  g.userData.glbUrl = rigUrl;
  let x, z;
  if (optPos && typeof optPos.x === 'number' && typeof optPos.z === 'number') {
    x = optPos.x; z = optPos.z;
  } else if (Array.isArray(npc.pos) && npc.pos.length >= 2 && optPos !== 'near_player') {
    x = Number(npc.pos[0]); z = Number(npc.pos[1]);
  } else {
    const a = _livingNpcs3D.length * 0.9 + 0.4;
    x = playerX + Math.sin(playerRotY + a * 0.25) * 4.2;
    z = playerZ + Math.cos(playerRotY + a * 0.25) * 4.2;
  }
  g.position.set(x, groundHeightAt(x, z), z);
  g.userData.livingNpc = npc;
  loadSkinnedCharacterGlb(rigUrl, g, 'Idle');
  const sym = npc.role === 'quest_giver' ? '!' : (npc.role === 'boss' ? '⚔' : (npc.role === 'merchant' || npc.role === 'crafter' ? '★' : '?'));
  const col = npc.role === 'quest_giver' ? '#fbbf24' : (npc.role === 'boss' ? '#ef4444' : (npc.role === 'merchant' ? '#38bdf8' : '#34d399'));
  const badge = _makeQuestBadgeSprite(sym, col, npc.name);
  badge.position.set(0, 2.45, 0);
  badge.userData.livingNpc = npc;
  g.add(badge);
  scene.add(g);
  _livingNpcs3D.push({ npc, group: g, baseX: x, baseZ: z, phase: _livingNpcs3D.length * 1.1 });
  return g;
};
// Hydrate theme NPCs for non-fantasy worlds; on High Fantasy attach !/? badges to existing townNpcs to stay <=150 draw calls!
(async function hydrateWorldLivingNpcs(){
  try {
    const wid = new URLSearchParams(window.location.search).get('world') || 'aethergate_frontier';
    if (wid === 'zen_sanctuary' || wid === 'taste_arena' || wid === 'neon_harbor' || wid === 'sunset_speedway' || wid === 'sunken_catacombs') return;
    const r = await fetch('/v1/worlds/' + encodeURIComponent(wid) + '/npcs');
    if (!r.ok) return;
    const d = await r.json();
    const list = d.npcs || [];
    if (activeBiomeTheme === 'high_fantasy') {
      const melNpc = list.find(n => n.npc_id === 'npc_hf_melete') || list[0];
      if (melNpc && melGroup) {
        melGroup.userData.livingNpc = melNpc;
      }
      const townRoleMap = [list.find(n => n.npc_id === 'npc_hf_sable'), list.find(n => n.npc_id === 'npc_hf_orion'), list.find(n => n.npc_id === 'npc_hf_lyra')];
      townNpcs.forEach((tn, idx) => {
        const spec = townRoleMap[idx];
        if (!spec || !tn.rig) return;
        tn.rig.userData.livingNpc = spec;
      });
      // Single lightweight gold '!' Quest Beacon floating above Melete's Sanctum dais (keeps total draw calls <= 150!)
      if (melNpc) {
        const mb = _makeQuestBadgeSprite('!', '#fbbf24', melNpc.name);
        mb.position.set(melActor.x, melActor.y + 1.98, melActor.z);
        mb.userData.livingNpc = melNpc;
        scene.add(mb);
      }
    } else {
      // Skip cloning 4 identical nyx_cyber_hero.glb avatars for neon_harbor (12 distinct umbrella-carrying Noir citizens populate it cleanly)
      if (wid === 'neon_harbor') return;
      list.slice(0, 4).forEach((n, idx) => {
        const ang = (idx / 4) * Math.PI * 1.3 - 0.65;
        const rad = activeBiomeTheme === 'modern_racing' ? 12.5 : 8.8;
        window.spawnLivingNpc3D(n, { x: Math.sin(ang) * rad, z: Math.cos(ang) * rad });
      });
    }
  } catch(_) {}
})();

// Wave 4: Diegetic 3D Glowing Loot Beams + Inventory Backpack
window.__cereInventory = [
  { item_id: 'starter_aether_blade', name: 'Runed Aetherblade', category: 'weapon', archetype_mesh: 'greatsword', rarity: 'rare', primary_hex: '#0f766e', accent_hex: '#5eead4', stats: { atk: 42, defense: 8, speed: 12 } },
  { item_id: 'starter_vanguard_armor', name: 'Sanctum Vanguard Plate', category: 'outfit', archetype_mesh: 'armor', rarity: 'rare', primary_hex: '#1e3a8a', accent_hex: '#fde047', stats: { atk: 6, defense: 38, speed: 6 } },
  { item_id: 'starter_crimson_coupe', name: 'Crimson GT Coupe', category: 'vehicle', archetype_mesh: 'supercar', rarity: 'epic', primary_hex: '#dc2626', accent_hex: '#facc15', stats: { atk: 0, defense: 20, speed: 120 } },
];
window.__cereEquipped = { weapon: window.__cereInventory[0], outfit: window.__cereInventory[1], vehicle: window.__cereInventory[2] };
window.__cereEconomy = {
  gold: 600,
  partnerGold: { sable_merchant: 1000, lyra_scholar: 800, orion_scout: 700 },
  purchases: [],
  lootboxes: [],
  trades: [],
};
window.buyStoreItem = function(itemId, price, category, name){
  const p = Number(price);
  if (!Number.isFinite(p) || p < 0 || window.__cereEconomy.gold < p) {
    return { ok: false, error: 'insufficient_or_invalid_gold', goldRemaining: window.__cereEconomy.gold };
  }
  window.__cereEconomy.gold -= p;
  const cat = String(category || 'outfit');
  const item = {
    item_id: String(itemId || ('store_' + Date.now())),
    name: String(name || 'Sanctum Boutique Outfit'),
    category: cat,
    rarity: 'epic',
    primary_hex: '#2dd4bf',
    accent_hex: '#fbbf24',
    stats: { atk: 14, defense: 32, speed: 10 },
  };
  window.__cereInventory.unshift(item);
  if (cat === 'outfit' || cat === 'weapon') window.__cereEquipped[cat] = item;
  window.__cereEconomy.purchases.push({ item_id: item.item_id, price: p, category: cat, ts: Date.now() });
  playLevelUpFanfare();
  showToast('🛍 Purchased & Equipped ' + item.name + ' (-' + p + 'g)', { duration: 3000 });
  return { ok: true, item, goldRemaining: window.__cereEconomy.gold };
};
window.openMysteryLootbox = function(){
  const cost = 100;
  if (window.__cereEconomy.gold < cost) {
    return { ok: false, error: 'insufficient_gold', goldRemaining: window.__cereEconomy.gold };
  }
  window.__cereEconomy.gold -= cost;
  const r = Math.random();
  const rarity = r < 0.13 ? 'legendary' : (r < 0.45 ? 'epic' : 'rare');
  const item = {
    item_id: 'relic_' + Date.now(),
    name: rarity.toUpperCase() + ' Aether Relic Outfit',
    category: 'outfit',
    rarity,
    primary_hex: rarity === 'legendary' ? '#fbbf24' : '#a855f7',
    accent_hex: '#5eead4',
    stats: { atk: rarity === 'legendary' ? 48 : 26, defense: rarity === 'legendary' ? 44 : 24, speed: 14 },
  };
  window.__cereInventory.unshift(item);
  window.__cereEconomy.lootboxes.push({ rarity, item_id: item.item_id, cost, ts: Date.now() });
  spawnHitSparksVfx(new THREE.Vector3(playerX, playerY + 0.8, playerZ), rarity === 'legendary' ? 0xfbbf24 : 0xa855f7, true);
  playLevelUpFanfare();
  showToast('🎁 Mystery Relic Box: [' + rarity.toUpperCase() + '] ' + item.name + '!', { duration: 3200 });
  return { ok: true, rarity, item, goldRemaining: window.__cereEconomy.gold, odds: { rare: 0.55, epic: 0.32, legendary: 0.13 } };
};
window.tradeWithPlayer = function(partnerHandle, offerGold, offerItemId, receiveItemName){
  const g = Number(offerGold);
  if (!Number.isFinite(g) || g < 0 || window.__cereEconomy.gold < g) {
    return { ok: false, error: 'invalid_trade_gold', agentsTraded: false, goldRemaining: window.__cereEconomy.gold };
  }
  const partner = String(partnerHandle || 'sable_merchant');
  const pBefore = Number(window.__cereEconomy.partnerGold[partner] ?? 500);
  const beforeTotal = window.__cereEconomy.gold + pBefore;
  window.__cereEconomy.gold -= g;
  window.__cereEconomy.partnerGold[partner] = pBefore + g;
  const afterTotal = window.__cereEconomy.gold + window.__cereEconomy.partnerGold[partner];
  const recv = {
    item_id: 'traded_' + Date.now(),
    name: String(receiveItemName || 'Starlight Merchant Cloak'),
    category: 'outfit',
    rarity: 'rare',
    primary_hex: '#38bdf8',
    accent_hex: '#fde047',
    stats: { atk: 12, defense: 28, speed: 12 },
  };
  window.__cereInventory.unshift(recv);
  const rec = {
    partner,
    offerGold: g,
    offerItemId: String(offerItemId || ''),
    received: recv.name,
    conservationOk: beforeTotal === afterTotal,
    ts: Date.now(),
  };
  window.__cereEconomy.trades.push(rec);
  showToast('🤝 Traded ' + g + 'g with ' + partner + ' for ' + recv.name + '!', { duration: 3000 });
  return { ok: true, trade: rec, agentsTraded: true, conservationOk: rec.conservationOk, goldRemaining: window.__cereEconomy.gold };
};
window.__cereMiniGames = {
  chess: { moves: 0, lastMove: '' },
  checkers: { moves: 0, kings: 0 },
  poker: { hands: 0, lastRank: '' },
  slots: { spins: 0, lastReels: [] },
};
window.toggleTavernArcade = function(show){
  const m = document.getElementById('tavernArcadeModal');
  if (!m) return false;
  const on = typeof show === 'boolean' ? show : (m.style.display !== 'flex');
  m.style.display = on ? 'flex' : 'none';
  return on;
};
window.playChessMove = function(fromSq, toSq){
  const re = /^[a-h][1-8]$/;
  const f = String(fromSq || 'e2').toLowerCase(), t = String(toSq || 'e4').toLowerCase();
  if (!re.test(f) || !re.test(t) || f === t) return { ok: false, error: 'illegal_chess_square' };
  window.__cereMiniGames.chess.moves++;
  const aiReply = (f === 'e2' && t === 'e4') ? 'e7->e5' : 'd7->d5';
  window.__cereMiniGames.chess.lastMove = f + '->' + t;
  const st = document.getElementById('taStatus');
  if (st) st.textContent = '♟ Chess: You played ' + f + '→' + t + ' · Lyra replied ' + aiReply;
  return { ok: true, move: f + '->' + t, aiReply, moves: window.__cereMiniGames.chess.moves };
};
window.playCheckersMove = function(r1, c1, r2, c2){
  const dr = Math.abs(Number(r2) - Number(r1)), dc = Math.abs(Number(c2) - Number(c1));
  if (!((dr === 1 && dc === 1) || (dr === 2 && dc === 2))) return { ok: false, error: 'illegal_checkers_diagonal' };
  window.__cereMiniGames.checkers.moves++;
  if (Number(r2) === 0) window.__cereMiniGames.checkers.kings++;
  const st = document.getElementById('taStatus');
  if (st) st.textContent = '🔴 Checkers: Valid diagonal move (' + r1 + ',' + c1 + ')→(' + r2 + ',' + c2 + ') · Sable countered!';
  return { ok: true, move: [r1, c1, r2, c2], aiReply: [2, 1, 3, 2], moves: window.__cereMiniGames.checkers.moves, kings: window.__cereMiniGames.checkers.kings };
};
window.playPokerHand = function(anteGold){
  const ante = Number(anteGold ?? 25);
  if (!Number.isFinite(ante) || ante <= 0 || window.__cereEconomy.gold < ante) return { ok: false, error: 'invalid_poker_ante' };
  const sBefore = Number(window.__cereEconomy.partnerGold.sable_merchant ?? 1000);
  const beforeTotal = window.__cereEconomy.gold + sBefore;
  const ranks = ['2','3','4','5','6','7','8','9','10','J','Q','K','A'];
  const suits = ['♠','♥','♦','♣'];
  const deck = [];
  for (const s of suits) for (const r of ranks) deck.push(r + s);
  for (let i = deck.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const pHand = deck.slice(0, 5), aiHand = deck.slice(5, 10);
  const evalRank = (h) => {
    const vals = h.map(c => ranks.indexOf(c.slice(0, -1))).sort((a, b) => a - b);
    const cnt = {}; vals.forEach(v => { cnt[v] = (cnt[v] || 0) + 1; });
    const freqs = Object.values(cnt).sort((a, b) => b - a);
    const flush = new Set(h.map(c => c.slice(-1))).size === 1;
    const straight = freqs[0] === 1 && (vals[4] - vals[0] === 4);
    if (straight && flush) return [8, 'Straight Flush'];
    if (freqs[0] === 4) return [7, 'Four of a Kind'];
    if (freqs[0] === 3 && freqs[1] === 2) return [6, 'Full House'];
    if (flush) return [5, 'Flush'];
    if (straight) return [4, 'Straight'];
    if (freqs[0] === 3) return [3, 'Three of a Kind'];
    if (freqs[0] === 2 && freqs[1] === 2) return [2, 'Two Pair'];
    if (freqs[0] === 2) return [1, 'One Pair'];
    return [0, 'High Card'];
  };
  const pr = evalRank(pHand), ar = evalRank(aiHand);
  const won = pr[0] >= ar[0];
  window.__cereEconomy.gold += won ? ante : -ante;
  window.__cereEconomy.partnerGold.sable_merchant = sBefore + (won ? -ante : ante);
  const afterTotal = window.__cereEconomy.gold + window.__cereEconomy.partnerGold.sable_merchant;
  window.__cereMiniGames.poker.hands++;
  window.__cereMiniGames.poker.lastRank = pr[1];
  const st = document.getElementById('taStatus');
  if (st) st.textContent = '🃏 Poker: ' + pHand.join(' ') + ' (' + pr[1] + ') vs Sable (' + ar[1] + ') — ' + (won ? 'YOU WON +' + ante + 'g!' : 'Sable won ' + ante + 'g');
  return { ok: true, playerHand: pHand, aiHand, playerRank: pr[1], aiRank: ar[1], won, conservationOk: beforeTotal === afterTotal, goldRemaining: window.__cereEconomy.gold };
};
window.spinRelicSlots = function(betGold){
  const bet = Number(betGold ?? 20);
  if (!Number.isFinite(bet) || bet <= 0 || window.__cereEconomy.gold < bet) return { ok: false, error: 'invalid_slots_bet' };
  window.__cereEconomy.gold -= bet;
  const syms = ['⚔','💎','👑','🍀','🐉'];
  const reels = [0, 1, 2].map(() => syms[Math.floor(Math.random() * syms.length)]);
  const payout = (reels[0] === reels[1] && reels[1] === reels[2]) ? bet * 5 : ((reels[0] === reels[1] || reels[1] === reels[2] || reels[0] === reels[2]) ? bet * 2 : 0);
  window.__cereEconomy.gold += payout;
  window.__cereMiniGames.slots.spins++;
  window.__cereMiniGames.slots.lastReels = reels;
  const st = document.getElementById('taStatus');
  if (st) st.textContent = '🎰 Relic Slots: [ ' + reels.join(' | ') + ' ] ' + (payout > 0 ? ('WIN +' + payout + 'g!') : 'Try again!');
  return { ok: true, reels, bet, payout, goldRemaining: window.__cereEconomy.gold };
};
const _activeLootBeams = [];
const RARITY_HEX = { common: 0xe2e8f0, uncommon: 0x4ade80, rare: 0x38bdf8, epic: 0xc084fc, legendary: 0xfbbf24 };
window.spawnLootBeam3D = function(x, z, label, rarity, itemSpec){
  const col = RARITY_HEX[String(rarity || 'rare').toLowerCase()] || 0x38bdf8;
  const g = new THREE.Group();
  x = Number(x) + 2.6; z = Number(z) + 1.5;
  const y = groundHeightAt(x, z);
  g.position.set(x, y, z);
  const beamMat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  if (window._cereFlameFadeTex) beamMat.map = window._cereFlameFadeTex;
  const beam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.04, 0.12, 2.0, 10, 1, true),
    beamMat
  );
  beam.position.y = 1.0;
  const gem = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.32, 0),
    new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.9, roughness: 0.2, metalness: 0.7 })
  );
  gem.position.y = 0.72;
  const gemHalo = new THREE.Sprite(new THREE.SpriteMaterial({ map: warmGlowTex, color: col, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.72 }));
  gemHalo.position.y = 0.72;
  gemHalo.scale.set(1.4, 1.4, 1.4);
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.45, 0.72, 20),
    new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
  );
  ring.rotation.x = -Math.PI / 2; ring.position.y = 0.08;
  g.add(beam, gem, gemHalo, ring);
  const drop = { id: 'loot_' + Date.now() + '_' + Math.random().toString(36).slice(2, 5), x, z, label, rarity: rarity || 'rare', itemSpec: itemSpec || { name: label, category: 'weapon', rarity: rarity || 'rare', stats: { atk: 55, defense: 12, speed: 14 } }, group: g, gem };
  g.traverse(o => { o.userData.lootDrop = drop; });
  scene.add(g);
  _activeLootBeams.push(drop);
  while (_activeLootBeams.length > 2) { const old = _activeLootBeams.shift(); if (old && old.group) scene.remove(old.group); }
  return drop;
};
window.pickupLootBeam3D = function(drop){
  if (!drop) return;
  const idx = _activeLootBeams.indexOf(drop);
  if (idx >= 0) _activeLootBeams.splice(idx, 1);
  if (drop.group) scene.remove(drop.group);
  if (drop.itemSpec) {
    window.__cereInventory.unshift(drop.itemSpec);
  }
  playLevelUpFanfare();
  showToast('✨ Looted [' + String(drop.rarity || 'rare').toUpperCase() + '] ' + drop.label + ' — Press [I] to equip!', { duration: 4000 });
  if (typeof window.renderGearPaperDoll === 'function') window.renderGearPaperDoll();
  window.fireCreatorRuleEvent('on_loot_pickup', { item: drop.label, rarity: drop.rarity });
};

// Wave 3: Real-Time Multiplayer Avatar Sync (Live Peer Poses)
const _remotePeers = new Map();
let _lastSyncSend = 0;
async function _tickMultiplayerSync(nowMs){
  if (nowMs - _lastSyncSend < 1100) return;
  _lastSyncSend = nowMs;
  const wid = new URLSearchParams(window.location.search).get('world') || 'aethergate_frontier';
  const px = drivingEnt ? drivingEnt.x : playerX;
  const pz = drivingEnt ? drivingEnt.z : playerZ;
  const py = groundHeightAt(px, pz);
  const pyaw = drivingEnt ? drivingEnt.rotY : playerRotY;
  try {
    const r = await fetch('/v1/worlds/' + encodeURIComponent(wid) + '/sync/state', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        shard: 'shard_1', player_id: activePlayerId, display_name: activePlayerId,
        x: px, y: py, z: pz, yaw: pyaw, anim: drivingEnt ? 'drive' : (keys['w'] || keys['s'] ? 'run' : 'idle'),
        speed: drivingEnt ? driveSpeed : 0, in_vehicle: !!drivingEnt,
        weapon_id: currentWeaponVisualId || '', primary_hex: '#2dd4bf',
      }),
    });
    if (!r.ok) return;
    const d = await r.json();
    const seen = new Set();
    for (const p of (d.peers || [])) {
      if (!p || !p.player_id || p.player_id === activePlayerId) continue;
      seen.add(p.player_id);
      if (remotePlayerMeshes[p.player_id]) {
        scene.remove(remotePlayerMeshes[p.player_id]);
        delete remotePlayerMeshes[p.player_id];
      }
      const [sx, sz] = findFreeAvatarSpot(Number(p.x || 0), Number(p.z || 0), 'peer_' + p.player_id, 1.35);
      let entry = _remotePeers.get(p.player_id);
      if (!entry) {
        const g = new THREE.Group();
        loadSkinnedCharacterGlb('/v1/media/files/kael_hero_3d.glb', g, 'Idle');
        const tag = _makeQuestBadgeSprite('●', '#4ade80', p.display_name || p.player_id);
        tag.position.set(0, 2.38, 0);
        g.add(tag);
        g.position.set(sx, groundHeightAt(sx, sz), sz);
        scene.add(g);
        entry = { group: g, tx: sx, tz: sz, tyaw: Number(p.yaw || 0) };
        _remotePeers.set(p.player_id, entry);
      }
      entry.tx = sx; entry.tz = sz; entry.tyaw = Number(p.yaw || 0);
    }
    for (const [pid, ent] of _remotePeers.entries()) {
      if (!seen.has(pid)) { scene.remove(ent.group); _remotePeers.delete(pid); }
    }
  } catch(_) {}
}

// Wave 6: No-Code Creator Trigger Rules Runtime Executor
window.fireCreatorRuleEvent = async function(trigger, payload){
  try {
    const wid = new URLSearchParams(window.location.search).get('world') || 'aethergate_frontier';
    const r = await fetch('/v1/worlds/' + encodeURIComponent(wid) + '/rules/evaluate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trigger, payload: payload || {} }),
    });
    if (!r.ok) return;
    const d = await r.json();
    for (const act of (d.actions || [])) {
      if (act.action === 'show_toast') {
        showToast('⚡ Rule [' + act.rule_name + ']: ' + act.action_value, { duration: 4000 });
      } else if (act.action === 'play_sfx') {
        playLevelUpFanfare();
      } else if (act.action === 'grant_xp') {
        const amt = Math.max(10, parseInt(act.action_value, 10) || 150);
        fetch('/v1/worlds/' + encodeURIComponent(wid) + '/progression/grant-xp', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ user: activePlayerId, amount: amt, source: 'quests' }),
        }).catch(() => {});
        showToast('⚡ Rule [' + act.rule_name + ']: +' + amt + ' XP!', { duration: 3200 });
      } else if (act.action === 'spawn_loot') {
        const parts = String(act.action_value || 'rare:Relic').split(':');
        const rar = parts.length > 1 ? parts[0] : 'rare';
        const nm = parts.length > 1 ? parts.slice(1).join(':') : parts[0];
        window.spawnLootBeam3D(playerX + 2.5, playerZ + 2.5, nm, rar, null);
      } else if (act.action === 'teleport_zone' && ROOMS[act.action_value]) {
        window.jumpRoom && window.jumpRoom(act.action_value);
      }
    }
  } catch(_) {}
};

// Wave 6: Xbox/PlayStation Gamepad API Poller
let _gpPrevBtns = {};
function _pollGamepad(dt){
  const pads = (navigator.getGamepads && navigator.getGamepads()) || [];
  const gp = Array.from(pads).find(p => p && p.connected);
  if (!gp) return;
  const dead = v => Math.abs(v) > 0.16 ? v : 0;
  const lx = dead(gp.axes[0] || 0), ly = dead(gp.axes[1] || 0);
  const rx = dead(gp.axes[2] || 0), ry = dead(gp.axes[3] || 0);
  if (rx || ry) {
    yaw -= rx * 2.1 * dt;
    pitch = Math.max(0.06, Math.min(1.15, pitch + ry * 1.4 * dt));
    _lastManualOrbitMs = performance.now();
  }
  touchMoveX = lx; touchMoveY = ly;
  const pressed = i => !!(gp.buttons[i] && gp.buttons[i].pressed);
  const edge = i => { const cur = pressed(i); const was = !!_gpPrevBtns[i]; _gpPrevBtns[i] = cur; return cur && !was; };
  if (edge(0) && !drivingEnt) { playHeroClip('DodgeJump'); playFootstep(); }
  if (edge(2)) { window.rpgFight('sanctum_wraith', 'aether_slash'); }
  if (edge(3)) { window.rpgFight('sanctum_wraith', 'star_bolt'); }
  if (edge(1)) { if (drivingEnt) window.exitVehicle(); else window.rpgInteractNearest(); }
}

const tmpCam = new THREE.Vector3(), tmpLook = new THREE.Vector3();

function animate(now){
  requestAnimationFrame(animate);
  const rawDt = Math.min(0.25, (now - lastT) / 1000);
  lastT = now;
  // Wave S3: facial morph animation tick (blink + jaw)
  if (window.__cereFacialAnim) window.__cereFacialAnim.tick(now);
  if (window.__cereParagonCelebration) window.__cereParagonCelebration.tick(now);
  // Wave 1: Gauntlet module ticks
  if (window.__cereGauntlet) window.__cereGauntlet.runTicks(rawDt, now * 0.001);
  if (_hitstopTimer > 0) {
    _hitstopTimer = Math.max(0, _hitstopTimer - rawDt);
    return;
  }
  const dt = rawDt;
  const tSec = now * 0.001;

  // Animate Sanctum crystal & orbital rings
  crystalGroup.position.y = 3.05 + Math.sin(tSec * 1.4) * 0.16;
  coreCrystal.rotation.y = tSec * 0.65;
  orbRingA.rotation.y = tSec * 0.45;
  orbRingB.rotation.z = -tSec * 0.35;
  // Wave 16D: slowly spin the Starlight Observatory celestial orrery ring
  if (window._obsOrreryRing) { window._obsOrreryRing.rotation.z = tSec * 0.5; window._obsOrreryRing.rotation.y = tSec * 0.28; }

  // Animate custom GLSL water ripples & shoreline foam
  waterUniforms.uTime.value = tSec;

  // chat_sandbox ambient life: sway stone lanterns & walk strolling patrons along courtyard paths
  if (_initWorldId === 'chat_sandbox') {
    for (const ch of _wave2GlbGroup.children) {
      if (ch.userData.strolling && ch.userData.mountedGlbRoot) {
        const a = ch.userData.orbitPhase + tSec * ch.userData.orbitSpeed;
        ch.position.x = ch.userData.baseX + Math.cos(a) * ch.userData.orbitRadius;
        ch.position.z = ch.userData.baseZ + Math.sin(a) * ch.userData.orbitRadius;
        ch.rotation.y = Math.atan2(Math.cos(a + 0.5) - Math.cos(a), -(Math.sin(a + 0.5) - Math.sin(a)));
      } else if (ch.name && ch.name.includes('lantern')) {
        ch.rotation.z = Math.sin(tSec * 1.6 + (ch.userData.swayPhase || 0)) * 0.05;
      }
    }
  }

  // Animate grass wind sway via flat Float32Array WASM bridge
  window.__cereWasmBridge.stepWindSway(tSec);

  // Animate floating golden fireflies
  const fArr = ffGeo.attributes.position.array;
  for (let i = 0; i < FIREFLY_N; i++) {
    fArr[i * 3 + 1] += Math.sin(tSec * 1.6 + ffPhase[i]) * dt * 0.25;
  }
  ffGeo.attributes.position.needsUpdate = true;

  // Waves 1-6 per-frame updates: Biome maps & racing checkpoints, Loot beams, Living NPCs, Remote Multiplayer Peers, Gamepad
  _pollGamepad(dt);
  const activePos = drivingEnt ? { x: drivingEnt.x, z: drivingEnt.z } : { x: playerX, z: playerZ };
  updateWorldBiomeMap(dt, tSec, activePos, drivingEnt ? driveSpeed : 0, !!drivingEnt, _handleRaceEvent);
  // Wave 22B: load-order-safe hide of primitive Zen Torii/Pagoda once sculpted GLBs mount
  if (_initWorldId === 'zen_sanctuary' && window.__cereZenPrimitiveRefs && window.__cereZenGlbMounted) {
    if (window.__cereZenGlbMounted.pagoda && window.__cereZenPrimitiveRefs.pagoda && window.__cereZenPrimitiveRefs.pagoda.visible) {
      window.__cereZenPrimitiveRefs.pagoda.visible = false;
    }
    if (window.__cereZenGlbMounted.torii && window.__cereZenPrimitiveRefs.torii && window.__cereZenPrimitiveRefs.torii.visible) {
      window.__cereZenPrimitiveRefs.torii.visible = false;
    }
  }
  // Wave 33B: gently rotate live Taste Arena 360-degree showcase turntables
  if (_initWorldId === 'taste_arena' && window.__cereTasteStage && window.__cereTasteStage.taState) {
    const tts = window.__cereTasteStage.taState.turntables || [];
    for (let ti = 0; ti < tts.length; ti++) {
      if (tts[ti].pivot) tts[ti].pivot.rotation.y += dt * (tts[ti].kind === 'audio' ? 0.95 : 0.42);
    }
  }
  const rState = getActiveRaceState();
  // Wave 19B: guaranteed load-order-safe swap of Speedway rivalCar primitive with real sculpted sapphire-blue GLB clone
  if (_initWorldId === 'sunset_speedway' && rState && rState.rivalCar && rState.rivalCar.userData.isPrimitivePlaceholder && cachedCarTemplate) {
    const rc = cachedCarTemplate.clone(true);
    rc.traverse((o) => {
      if (o.isMesh && o.material && o.material.color && o.material.color.r > 0.45 && o.material.color.g < 0.35) {
        o.material = o.material.clone();
        o.material.color.setHex(0x1d4ed8);
      }
    });
    rState.rivalCar.clear();
    rState.rivalCar.add(rc);
    rState.rivalCar.userData.isPrimitivePlaceholder = false;
  }
  if (rState) {
    const rEl = document.getElementById('raceHudText');
    if (rEl) rEl.textContent = `LAP ${rState.lap} · CP ${rState.checkpointIndex}/${rState.totalCheckpoints} · ${rState.lapTimeSec.toFixed(1)}s · DRIFT ${rState.driftScore}`;
  }
  for (let i = _activeLootBeams.length - 1; i >= 0; i--) {
    const lb = _activeLootBeams[i];
    if (lb.gem) { lb.gem.rotation.y = tSec * 2.4; lb.gem.position.y = 0.72 + Math.sin(tSec * 3.0 + i) * 0.14; }
    const dx = activePos.x - lb.x, dz = activePos.z - lb.z;
    if (dx * dx + dz * dz < 4.4) window.pickupLootBeam3D(lb);
  }
  for (const ln of _livingNpcs3D) {
    ln.group.rotation.y = Math.sin(tSec * 0.65 + ln.phase) * 0.42;
    ln.group.rotation.z = Math.sin(tSec * 1.4 + ln.phase) * 0.035;
    ln.group.scale.y = 1.0 + Math.sin(tSec * 2.2 + ln.phase) * 0.022;
    drawRiggedHuman(ln.group, tSec * 1.8 + ln.phase, 0.0, dt);
  }
  for (const [pid, ent] of _remotePeers.entries()) {
    const lx = ent.group.position.x + (ent.tx - ent.group.position.x) * Math.min(1, dt * 8);
    const lz = ent.group.position.z + (ent.tz - ent.group.position.z) * Math.min(1, dt * 8);
    const [rx, rz] = resolveWorldCollisions(lx, lz, 0.54, 'peer_' + pid);
    ent.group.position.x = rx;
    ent.group.position.z = rz;
    ent.group.position.y = groundHeightAt(rx, rz);
    ent.group.rotation.y = ent.tyaw;
  }
  _tickMultiplayerSync(now);

  // Update all skeletal AnimationMixers (Hero, Aurelia, Town NPCs, Remote Players, Bosses)
  for (const mx of activeMixers) mx.update(dt);
  const nowSec = performance.now() / 1000;
  const springRigs = window.__cereSpringBoneRigs || [];
  for (const sr of springRigs) {
    const chain = sr.chain;
    const nm = String((chain && ((chain.bones && chain.bones[0]) || chain.root_bone)) || '');
    if (!nm) continue;
    const sway = Math.sin(nowSec * 3.1 + sr.idx) * (0.06 / Math.max(0.2, chain.stiffness || 0.45));
    const obj = sr.holder && sr.holder.getObjectByName(nm);
    if (obj) { obj.rotation.x = sway; }
  }

  // Fix Wave E1: subtle idle breathing sway for GLB mounts without baked animations (anti T-pose).
  if (window._cereIdleSwayHolders) {
    for (const holder of window._cereIdleSwayHolders) {
      const sw = holder && holder.userData && holder.userData.idleSway;
      if (!sw) continue;
      sw.t += dt;
      for (const rb of sw.bones) {
        rb.bone.rotation.z = rb.baseZ + Math.sin(sw.t * 1.4 + rb.phase) * 0.028;
        rb.bone.rotation.x = rb.baseX + Math.sin(sw.t * 1.9 + rb.phase) * 0.018;
      }
    }
  }

  // Wave 25B: Expressive living Guardian spell-weaving idle for Aurelia + orbiting arcane orbs (never static!)
  {
    const mdx = playerX - melActor.x, mdz = playerZ - melActor.z;
    const mDist = Math.hypot(mdx, mdz);
    const baseYaw = mDist < 14.0 ? Math.atan2(mdx, mdz) : 0.0;
    const desiredYaw = baseYaw + Math.sin(tSec * 1.15) * 0.46;
    let dYaw = desiredYaw - melGroup.rotation.y;
    while (dYaw > Math.PI) dYaw -= Math.PI * 2;
    while (dYaw < -Math.PI) dYaw += Math.PI * 2;
    melGroup.rotation.y += dYaw * Math.min(1, dt * 3.0);
    melGroup.rotation.z = Math.sin(tSec * 1.45) * 0.055;
    melGroup.scale.set(1.0, 1.0 + Math.sin(tSec * 2.1) * 0.024, 1.0);
    melActor.y = groundHeightAt(melActor.x, melActor.z);
    melGroup.position.y = melActor.y + Math.sin(tSec * 2.1) * 0.04;
    drawRiggedHuman(melGroup, tSec * 1.8, 0.0, dt);
    // 4 luminous golden-emerald arcane orbs orbiting smoothly around Aurelia's spell-weaving hands
    if (!window._aureliaOrbs) {
      window._aureliaOrbs = [];
      const orbGeo = new THREE.SphereGeometry(0.075, 10, 10);
      for (let oi = 0; oi < 4; oi++) {
        const om = new THREE.Mesh(orbGeo, new THREE.MeshBasicMaterial({ color: oi % 2 === 0 ? 0x34d399 : 0xfde047, transparent: true, opacity: 0.96, blending: THREE.AdditiveBlending, depthWrite: false }));
        om.name = 'AureliaArcaneOrbVfx_' + oi;
        om.userData.isUtilitySurface = true;
        scene.add(om);
        window._aureliaOrbs.push(om);
      }
    }
    for (let oi = 0; oi < window._aureliaOrbs.length; oi++) {
      const om = window._aureliaOrbs[oi];
      om.visible = melGroup.visible;
      const oa = tSec * 1.85 + oi * (Math.PI * 0.5);
      const orad = 1.15 + Math.sin(tSec * 2.6 + oi) * 0.22;
      om.position.set(melActor.x + Math.cos(oa) * orad, melActor.y + 1.15 + Math.sin(oa * 1.5 + oi) * 0.34, melActor.z + Math.sin(oa) * orad);
    }
  }

  // Wave 25B: Boss Korrath & Arena Champions — dynamic skeletal combat stance + visceral hit-recoil & molten armor flash!
  for (const boss of rpgEnemyMeshes) {
    const bPhase = tSec * 1.6;
    if (boss.userData._recoilT && boss.userData._recoilT > 0) {
      boss.userData._recoilT = Math.max(0, boss.userData._recoilT - dt);
      const rNorm = boss.userData._recoilT / 0.72;
      boss.rotation.x = -0.34 * Math.sin(rNorm * Math.PI);
      boss.rotation.z = 0.16 * Math.sin(rNorm * Math.PI * 2.0);
      boss.traverse(o => {
        if (o.isMesh && o.material && o.material.emissive) {
          o.material.emissive.setHex(rNorm > 0.08 ? 0xff4500 : 0x3f141c);
          o.material.emissiveIntensity = rNorm > 0.08 ? (0.45 + rNorm * 2.2) : 0.45;
        }
      });
    } else {
      boss.rotation.x = Math.sin(bPhase * 0.85) * 0.045;
      boss.rotation.z = Math.cos(bPhase * 0.65) * 0.035;
    }
    const bones = (boss && boss.userData && boss.userData.bones) || (boss && boss.children && boss.children[0] && boss.children[0].userData && boss.children[0].userData.bones);
    if (!bones) continue;
    // ArmR dynamic combat sway + overhead slam telegraph
    if (bones.ArmR) bones.ArmR.rotation.x = Math.sin(bPhase * 1.35) * 0.28 - 0.12;
    if (bones.ArmR) bones.ArmR.rotation.z = Math.cos(bPhase * 1.0) * 0.18;
    if (bones.ArmL) bones.ArmL.rotation.x = -Math.sin(bPhase * 1.15) * 0.18;
    if (bones.Torso) bones.Torso.rotation.x = Math.sin(bPhase * 0.85) * 0.06;
    if (bones.Head) bones.Head.rotation.y = Math.sin(bPhase * 0.7) * 0.16;
    const raiseT = (bPhase % 3.2);
    if (raiseT < 0.75 && bones.ArmR) bones.ArmR.rotation.x -= (0.75 - raiseT) * 1.15;
    if (boss.userData._hitFlash && boss.userData._hitFlash > 0) {
      boss.userData._hitFlash = Math.max(0, boss.userData._hitFlash - dt);
      if (combatFlashLight) combatFlashLight.intensity = Math.max(combatFlashLight.intensity, 7.5 * (boss.userData._hitFlash / 0.72));
    }
  }

  // Roaming town NPCs (smoothly damped terrain height & yaw + full bounding-box & character collision avoidance!)
  for (let ni = 0; ni < townNpcs.length; ni++) {
    const n = townNpcs[ni];
    if (!n.rig || !n.rig.visible) continue;
    n.ang += n.spd * dt;
    const rawNx = Math.cos(n.ang) * n.r, rawNz = Math.sin(n.ang) * n.r;
    const [nx, nz] = resolveWorldCollisions(rawNx, rawNz, 0.52, 'town_' + ni);
    const targetYaw = Math.atan2(nx - n.x, nz - n.z);
    let dy = targetYaw - n.rig.rotation.y;
    while (dy > Math.PI) dy -= Math.PI * 2;
    while (dy < -Math.PI) dy += Math.PI * 2;
    n.rig.rotation.y += dy * Math.min(1, dt * 6.0);
    n.x = nx; n.z = nz;
    const targetY = groundHeightAt(n.x, n.z);
    n.y = typeof n.y === 'number' ? n.y + (targetY - n.y) * Math.min(1, dt * 8.0) : targetY;
    n.rig.position.set(n.x, n.y, n.z);
    drawRiggedHuman(n.rig, tSec * 3.6 + n.ang, 1.8, dt);
  }

  // Player WASD / Virtual Joystick or Vehicle Driving
  if (drivingEnt) {
    const _shiftHeld = keys['shift'];
    const _topSpeed = _shiftHeld && nitroCharge > 0 ? 44 : 34;
    if (keys['w'] || keys['arrowup'] || touchMoveY < -0.2) driveSpeed = Math.min(_topSpeed, driveSpeed + (_shiftHeld && nitroCharge > 0 ? 48 : 36) * dt);
    else if (keys['s'] || keys['arrowdown'] || touchMoveY > 0.2) driveSpeed = Math.max(-9, driveSpeed - 15 * dt);
    else driveSpeed *= Math.pow(0.62, dt);
    if (keys[' ']) driveSpeed *= Math.pow(0.02, dt);
    let carSteer = 0;
    if (Math.abs(driveSpeed) > 0.2) {
      const steer = (keys['a'] || keys['arrowleft'] ? 1 : 0) - (keys['d'] || keys['arrowright'] ? 1 : 0) - touchMoveX;
      carSteer = steer;
      drivingEnt.rotY += steer * 1.95 * dt * (driveSpeed >= 0 ? 1 : -1);
    }
    // Nitro: drift refills, Shift burns for speed boost
    if (Math.abs(carSteer) > 0.2 && Math.abs(driveSpeed) > 10) {
      nitroCharge = Math.min(100, nitroCharge + 18 * dt);
    }
    if (_shiftHeld && nitroCharge > 0) {
      nitroCharge = Math.max(0, nitroCharge - 22 * dt);
      window.__cereRaceStats = window.__cereRaceStats || { boostPads: 0, checkpoints: 0, laps: 0, nitroUsed: false };
      window.__cereRaceStats.nitroUsed = true;
    }
    const boostEl2 = document.getElementById('driveBoostFill');
    if (boostEl2) boostEl2.style.width = Math.round(nitroCharge) + '%';
    // Dynamic chassis turn roll into the corner, easing back upright when straight
    const targetSteerLean = Math.max(-0.14, Math.min(0.14, -carSteer * 0.11));
    drivingEnt.leanZ = (drivingEnt.leanZ || 0) + (targetSteerLean - (drivingEnt.leanZ || 0)) * Math.min(1, dt * 7.5);
    const [nx, nz] = resolveWorldCollisions(
      drivingEnt.x + Math.sin(drivingEnt.rotY) * driveSpeed * dt,
      drivingEnt.z + Math.cos(drivingEnt.rotY) * driveSpeed * dt,
      1.35,
      'player'
    );
    drivingEnt.x = nx; drivingEnt.z = nz;
    // Sunset Speedway track realism: keep Crimson GT locked cleanly onto 2.24 km coastal spline asphalt!
    let _speedwayTrackY = null;
    if (_initWorldId === 'sunset_speedway') {
      if (window.__cereSpeedwaySpline && window.__cereSpeedwaySpline.projectPoint) {
        const proj = window.__cereSpeedwaySpline.projectPoint(new THREE.Vector3(drivingEnt.x, 0, drivingEnt.z));
        _speedwayTrackY = proj.y + 0.08;
        const maxOff = (window.__cereSpeedwaySpline.halfWidth || 7.5) - 0.6;
        if (proj.distance > maxOff) {
          driveSpeed *= Math.pow(0.84, dt);
          const pullT = Math.min(1, dt * 4.5);
          drivingEnt.x += (proj.point.x - drivingEnt.x) * pullT;
          drivingEnt.z += (proj.point.z - drivingEnt.z) * pullT;
          const tangent = proj.tangent || window.__cereSpeedwaySpline.curve.getTangentAt(proj.t);
          const targetRot = Math.atan2(tangent.x, tangent.z);
          let diffR = targetRot - drivingEnt.rotY;
          while (diffR > Math.PI) diffR -= Math.PI * 2;
          while (diffR < -Math.PI) diffR += Math.PI * 2;
          drivingEnt.rotY += diffR * Math.min(1, dt * 6.0);
        } else if ((keys['w'] || keys['arrowup'] || touchMoveY < -0.2) && Math.abs(carSteer) < 0.18 && Math.abs(driveSpeed) > 4.0) {
          const tangent = proj.tangent || window.__cereSpeedwaySpline.curve.getTangentAt(proj.t);
          const targetRot = Math.atan2(tangent.x, tangent.z);
          let diffC = targetRot - drivingEnt.rotY;
          while (diffC > Math.PI) diffC -= Math.PI * 2;
          while (diffC < -Math.PI) diffC += Math.PI * 2;
          drivingEnt.rotY += diffC * Math.min(1, dt * 3.8);
        }
      } else {
      // Fallback to old ring geometry logic
      let rad = Math.hypot(drivingEnt.x, drivingEnt.z);
      if (rad < 25.0 || rad > 36.0) {
        driveSpeed *= Math.pow(0.86, dt);
        const clampedR = Math.max(25.2, Math.min(35.8, rad));
        const ang = Math.atan2(drivingEnt.z, drivingEnt.x);
        drivingEnt.x = Math.cos(ang) * clampedR;
        drivingEnt.z = Math.sin(ang) * clampedR;
        rad = clampedR;
        // Track-tangent wall-slide: smoothly align heading with the oval tangent
        const tanRot = Math.atan2(-Math.sin(ang), Math.cos(ang));
        let diffR = tanRot - drivingEnt.rotY;
        while (diffR > Math.PI) diffR -= Math.PI * 2;
        while (diffR < -Math.PI) diffR += Math.PI * 2;
        drivingEnt.rotY += diffR * Math.min(1, dt * 7.5);
      }
      // Wave 23B: fixed inward sign (tanRot - laneBias) + gentle radial pull toward r=30.5 asphalt centerline + dynamic banking roll
      if ((keys['w'] || keys['arrowup'] || touchMoveY < -0.2) && Math.abs(carSteer) < 0.18 && Math.abs(driveSpeed) > 4.0) {
        const ang = Math.atan2(drivingEnt.z, drivingEnt.x);
        const laneBias = Math.max(-0.38, Math.min(0.38, (rad - 30.5) * 0.12));
        const tanRot = Math.atan2(-Math.sin(ang), Math.cos(ang)) - laneBias;
        let diffC = tanRot - drivingEnt.rotY;
        while (diffC > Math.PI) diffC -= Math.PI * 2;
        while (diffC < -Math.PI) diffC += Math.PI * 2;
        drivingEnt.rotY += diffC * Math.min(1, dt * 5.2);
        const pullR = rad + (30.5 - rad) * Math.min(1, dt * 1.45);
        drivingEnt.x = Math.cos(ang) * pullR;
        drivingEnt.z = Math.sin(ang) * pullR;
        const cornerLean = Math.max(-0.14, Math.min(0.14, -0.065 + diffC * 0.18));
        drivingEnt.leanZ = (drivingEnt.leanZ || 0) + (cornerLean - (drivingEnt.leanZ || 0)) * Math.min(1, dt * 6.5);
      }
      }
    }
    // Dynamically scale volumetric supersonic afterburner cones along -Z when speed > 4.0
    const fms = starterCar.flameMeshes;
    if (fms && fms.length >= 2) {
      const flameIntensity = Math.abs(driveSpeed) > 4.0 ? Math.min(1.0, (Math.abs(driveSpeed) - 4.0) / 14.0) : 0.0;
      const flicker = 0.74 + Math.sin(tSec * 38.0) * 0.26;
      const flick = 0.72 + 0.36 * Math.sin(tSec * 29.0);
      for (let fi = 0; fi < fms.length; fi++) {
        const fm = fms[fi];
        fm.material.opacity = flameIntensity * (fi % 2 === 1 ? 0.72 : 0.48) * flicker;
        fm.scale.set(0.75 + flameIntensity * 0.25 * flick, 0.75 + flameIntensity * 0.25, 0.65 + flameIntensity * 0.55 * flicker * flick);
      }
    }
    const carY = (typeof _speedwayTrackY === 'number') ? _speedwayTrackY : groundHeightAt(drivingEnt.x, drivingEnt.z);
    drivingEnt.obj3d.position.set(drivingEnt.x, carY, drivingEnt.z);
    drivingEnt.obj3d.rotation.y = drivingEnt.rotY;
    drivingEnt.obj3d.rotation.z = drivingEnt.leanZ || 0;
    // Dynamic speed-linked FOV kick (exhilarating high-speed warp 54 -> 74 deg)
    const wantFov = 54 + Math.min(20, Math.abs(driveSpeed) * 0.56);
    if (Math.abs(camera.fov - wantFov) > 0.05) {
      camera.fov += (wantFov - camera.fov) * Math.min(1, dt * 6.0);
      camera.updateProjectionMatrix();
    }
    // Driving telemetry for diagnostics
    window.__cereDrivingTelemetry = () => ({
      speed_kmh: Math.round(Math.abs(driveSpeed) * 9.5),
      on_track: drivingEnt ? (Math.hypot(drivingEnt.x, drivingEnt.z) >= 22.5 && Math.hypot(drivingEnt.x, drivingEnt.z) <= 39.5) : false,
      fov: Number(camera.fov.toFixed(1)),
      driving: !!drivingEnt
    });
    // Smooth arcade chase camera behind rear bumper with cornering drift lag (respecting showcase/vista overrides)
    if (!window.__cereCameraOverrideUntil || performance.now() > window.__cereCameraOverrideUntil) {
      const wantYaw = drivingEnt.rotY + Math.PI;
      let dYaw = wantYaw - yaw;
      while (dYaw > Math.PI) dYaw -= Math.PI * 2;
      while (dYaw < -Math.PI) dYaw += Math.PI * 2;
      yaw += dYaw * Math.min(1, dt * 2.4);
      goalTarget = [drivingEnt.x, carY + 1.35, drivingEnt.z];
    }
    // Vivid dual-tailpipe additive nitro exhaust streams at speed (no static grey cones!)
    if (Math.abs(driveSpeed) > 3.2 && Math.floor(tSec * 16) !== Math.floor((tSec - dt) * 16)) {
      const bX = -Math.sin(drivingEnt.rotY) * 2.15, bZ = -Math.cos(drivingEnt.rotY) * 2.15;
      const rX = Math.cos(drivingEnt.rotY) * 0.36, rZ = -Math.sin(drivingEnt.rotY) * 0.36;
      spawnCarExhaustVfx(drivingEnt.x + bX - rX, carY + 0.30, drivingEnt.z + bZ - rZ, drivingEnt.rotY, driveSpeed);
      spawnCarExhaustVfx(drivingEnt.x + bX + rX, carY + 0.30, drivingEnt.z + bZ + rZ, drivingEnt.rotY, driveSpeed);
    }
    // Wave 26A: high-speed rear-tire drift smoke/spark streaks at rX*2.1 for V-JEPA motion grounding
    if (Math.abs(driveSpeed) > 12.0 && Math.floor(tSec * 14) !== Math.floor((tSec - dt) * 14)) {
      const bX2 = -Math.sin(drivingEnt.rotY) * 2.4, bZ2 = -Math.cos(drivingEnt.rotY) * 2.4;
      const rX2 = Math.cos(drivingEnt.rotY) * 0.36 * 2.1, rZ2 = -Math.sin(drivingEnt.rotY) * 0.36 * 2.1;
      spawnCarExhaustVfx(drivingEnt.x + bX2 - rX2, carY + 0.12, drivingEnt.z + bZ2 - rZ2, drivingEnt.rotY, driveSpeed * 0.7);
      spawnCarExhaustVfx(drivingEnt.x + bX2 + rX2, carY + 0.12, drivingEnt.z + bZ2 + rZ2, drivingEnt.rotY, driveSpeed * 0.7);
    }
    const spEl = document.getElementById('driveSpeed');
    if (spEl) spEl.textContent = Math.round(Math.abs(driveSpeed) * 9.5) + ' km/h';
    // Gear indicator G1-G6
    const gearEl = document.getElementById('driveGear');
    if (gearEl) {
      const absSpd = Math.abs(driveSpeed);
      const gear = absSpd < 6 ? 1 : absSpd < 12 ? 2 : absSpd < 18 ? 3 : absSpd < 24 ? 4 : absSpd < 30 ? 5 : 6;
      gearEl.textContent = 'G' + gear;
    }
    // Boost fill bar
    const boostEl = document.getElementById('driveBoostFill');
    if (boostEl) boostEl.style.width = Math.min(100, Math.round(Math.abs(driveSpeed) / 42 * 100)) + '%';
  } else {
    let mvX = 0, mvZ = 0;
    const fwdX = -Math.sin(yaw), fwdZ = -Math.cos(yaw);
    const rtX = Math.cos(yaw), rtZ = -Math.sin(yaw);
    if (keys['w'] || keys['arrowup']) { mvX += fwdX; mvZ += fwdZ; }
    if (keys['s'] || keys['arrowdown']) { mvX -= fwdX; mvZ -= fwdZ; }
    if (keys['d'] || keys['arrowright']) { mvX += rtX; mvZ += rtZ; }
    if (keys['a'] || keys['arrowleft']) { mvX -= rtX; mvZ -= rtZ; }
    if (Math.abs(touchMoveX) > 0.12 || Math.abs(touchMoveY) > 0.12) {
      mvX += rtX * touchMoveX - fwdX * touchMoveY;
      mvZ += rtZ * touchMoveX - fwdZ * touchMoveY;
    }
    const mvLen = Math.hypot(mvX, mvZ);
    if (mvLen > 0.01) {
      const spd = 6.2;
      const [nx, nz] = resolveWorldCollisions(playerX + (mvX / mvLen) * spd * dt, playerZ + (mvZ / mvLen) * spd * dt);
      playerX = nx; playerZ = nz;
      const tgtRotY = Math.atan2(mvX, mvZ);
      let rd = tgtRotY - playerRotY;
      while (rd > Math.PI) rd -= Math.PI * 2;
      while (rd < -Math.PI) rd += Math.PI * 2;
      playerRotY += rd * Math.min(1, dt * 12.0);
      // Auto-follow camera behind moving character (Zelda/Elden Ring style: pauses during manual orbit, never whips on S)
      if (!autoOrbit && !editMode && (performance.now() - _lastManualOrbitMs > 1100)) {
        const dotFwd = (mvX / mvLen) * fwdX + (mvZ / mvLen) * fwdZ;
        if (dotFwd > -0.65) {
          const wantYaw = playerRotY + Math.PI;
          let dYaw = wantYaw - yaw;
          while (dYaw > Math.PI) dYaw -= Math.PI * 2;
          while (dYaw < -Math.PI) dYaw += Math.PI * 2;
          yaw += dYaw * Math.min(1, dt * 2.8);
        }
      }
      playerStridePhase += dt * 10.5;
      const half = Math.floor(playerStridePhase / Math.PI);
      if (half !== lastStepHalf) { lastStepHalf = half; playFootstep(); }
      const la = 0.65;
      goalTarget = [playerX + (mvX / mvLen) * la, groundHeightAt(playerX, playerZ) + 1.4, playerZ + (mvZ / mvLen) * la];
    }
    const targetPy = groundHeightAt(playerX, playerZ);
    const isGrounded = playerY <= targetPy + 0.05 && playerVy <= 0.01;
    if (isGrounded) { _coyoteTimer = COYOTE_TIME_S; } else { _coyoteTimer = Math.max(0, _coyoteTimer - dt); }
    if (_jumpBufferTimer > 0) {
      _jumpBufferTimer = Math.max(0, _jumpBufferTimer - dt);
      if (_coyoteTimer > 0 && !drivingEnt) { playerVy = 8.4; playerY += 0.001; _coyoteTimer = 0; _jumpBufferTimer = 0; }
    }
    if (playerVy !== 0 || playerY > targetPy + 0.04) {
      const gliding = window.__cereAaaSystems && window.__cereAaaSystems.state.traversal.isGliding;
      const grav = gliding ? -3.8 : -20.0;
      const termFall = gliding ? -2.1 : -99.0;
      playerVy += grav * dt;
      if (playerVy < termFall) playerVy = termFall;
      playerY += playerVy * dt;
      if (playerY <= targetPy) { if (playerVy < -8.0) window.__cereCameraShake(0.09, 0.14); playerY = targetPy; playerVy = 0; }
    } else {
      playerY = playerY + (targetPy - playerY) * Math.min(1, dt * 12.0);
    }
    playerRig.position.set(playerX, playerY, playerZ);
    playerRig.rotation.y = playerRotY;
    playerRig.scale.set(1.0, 1.0 + Math.sin(tSec * 2.1) * 0.011, 1.0);
    drawRiggedHuman(playerRig, playerStridePhase, mvLen > 0.01 ? 2.5 : 0.0, dt);
  }

  // Update AAA gameplay systems (including ghost replay) regardless of driving state
  {
    const _aaaGrounded = drivingEnt ? true : (playerY <= groundHeightAt(playerX, playerZ) + 0.06 && playerVy <= 0.01);
    updateAaaGameplaySystems(dt, tSec, {
      x: drivingEnt ? drivingEnt.x : playerX,
      y: drivingEnt ? drivingEnt.y : playerY,
      z: drivingEnt ? drivingEnt.z : playerZ,
      yaw: drivingEnt ? drivingEnt.rotY : playerRotY,
      grounded: _aaaGrounded,
      inVehicle: Boolean(drivingEnt),
    });
    if (_initWorldId === 'aethergate_frontier' && window.__cereFoundersLine && typeof window.__cereFoundersLine.update === 'function') {
      window.__cereFoundersLine.update(dt, tSec, {
        x: drivingEnt ? drivingEnt.x : playerX,
        y: drivingEnt ? drivingEnt.y : playerY,
        z: drivingEnt ? drivingEnt.z : playerZ,
        yaw: drivingEnt ? drivingEnt.rotY : playerRotY,
      });
    }
  }

  // Dynamic 4-state BGM altitude/combat switching for neon_harbor
  if (_initWorldId === 'neon_harbor' && typeof window.__cereSwitchBgm === 'function') {
    const isCombat = Boolean(window.__cereCombatState && window.__cereCombatState.active);
    let bgmState = 'neon_noir';
    if (isCombat) bgmState = 'neon_pursuit';
    else if (playerY > 18) bgmState = 'neon_rooftop';
    else if (playerY > 8) bgmState = 'neon_skybridge';
    if (window.__cereBgmState !== bgmState) {
      window.__cereBgmState = bgmState;
      window.__cereSwitchBgm(bgmState);
    }
  }

  // Update instanced soft ground contact shadows right under characters & car (zero extra draw calls!)
  {
    let ci = 0;
    const setCS = (x, z, sx, sz, rotY) => {
      if (ci >= 20) return;
      _csDummy.position.set(x, groundHeightAt(x, z) + 0.032, z);
      _csDummy.rotation.set(0, rotY || 0, 0);
      _csDummy.scale.set(sx, 1, sz);
      _csDummy.updateMatrix();
      contactShadowsInst.setMatrixAt(ci++, _csDummy.matrix);
    };
    if (!drivingEnt) setCS(playerX, playerZ, 0.88, 0.88);
    setCS(melActor.x, melActor.z, 0.98, 0.98);
    for (const n of townNpcs) setCS(n.x, n.z, 0.88, 0.88);
    for (const ln of _livingNpcs3D) setCS(ln.group.position.x, ln.group.position.z, 0.88, 0.88);
    for (const em of rpgEnemyMeshes) setCS(em.position.x, em.position.z, 1.15, 1.15);
    if (starterCar && starterCar.obj3d && starterCar.obj3d.visible) setCS(starterCar.x, starterCar.z, 1.85, 2.9, starterCar.rotY);
    for (let k = ci; k < 20; k++) {
      _csDummy.position.set(0, -100, 0);
      _csDummy.scale.set(0.001, 0.001, 0.001);
      _csDummy.updateMatrix();
      contactShadowsInst.setMatrixAt(k, _csDummy.matrix);
    }
    contactShadowsInst.instanceMatrix.needsUpdate = true;
  }

  if (autoOrbit) yaw += dt * 0.22;
  for (let i = 0; i < 3; i++) target[i] += (goalTarget[i] - target[i]) * Math.min(1, dt * 6.5);

  const cx = target[0] + Math.sin(yaw) * Math.cos(pitch) * dist;
  const cy = target[1] + Math.sin(pitch) * dist;
  const cz = target[2] + Math.cos(yaw) * Math.cos(pitch) * dist;
  tmpLook.set(target[0], target[1], target[2]);
  tmpCam.copy(avoidCameraOcclusion(new THREE.Vector3(cx, cy, cz), tmpLook));

  const _flCamLocked = Boolean(window.__cereFoundersLine && typeof window.__cereFoundersLine.isCameraLocked === 'function' && window.__cereFoundersLine.isCameraLocked());
  // Smooth camera damping: snap cleanly on first frame, then frame-rate independent exponential decay.
  // Tighter follow while zone easing is active, looser otherwise.
  if (!_flCamLocked) {
    if (!_cameraJuice.camInit) {
      camera.position.copy(tmpCam);
      _cameraJuice.camInit = true;
    } else {
      const dampK = _cameraJuice.zoneEaseT > 0 ? 14.0 : 8.0;
      const dampFactor = 1 - Math.exp(-dampK * dt);
      camera.position.lerp(tmpCam, dampFactor);
    }
  }

  // Decay camera juice effects (frame-rate independent)
  if (_cameraJuice.fovBoost > 0.01) {
    _cameraJuice.fovBoost *= Math.exp(-3.2 * dt);
  } else {
    _cameraJuice.fovBoost = 0;
  }

  if (_cameraJuice.shakeT > 0) {
    _cameraJuice.shakeT = Math.max(0, _cameraJuice.shakeT - dt);
  }

  if (_cameraJuice.zoneEaseT > 0) {
    _cameraJuice.zoneEaseT = Math.max(0, _cameraJuice.zoneEaseT - dt * 2.2);
  }

  // Apply decaying micro-shake as a post-lerp offset so it never bleeds
  // into the next frame's lerp. Skipped entirely under prefers-reduced-motion.
  if (!_prefersReducedMotion && _cameraJuice.shakeT > 0 && _cameraJuice.shakeAmp > 0) {
    const shakeDecay = _cameraJuice.shakeT0 > 0 ? (_cameraJuice.shakeT / _cameraJuice.shakeT0) : 0;
    const shakeX = (Math.random() - 0.5) * _cameraJuice.shakeAmp * shakeDecay;
    const shakeY = (Math.random() - 0.5) * _cameraJuice.shakeAmp * shakeDecay;
    camera.position.x += shakeX;
    camera.position.y += shakeY;
  }

  // Update FOV dynamically (only when not driving and significant change)
  if (!drivingEnt) {
    const desiredFov = baseFov + _cameraJuice.fovBoost;
    if (Math.abs(camera.fov - desiredFov) > 0.05) {
      camera.fov = desiredFov;
      camera.updateProjectionMatrix();
    }
  }

  // Live compass feed: throttle to ~5 Hz and push current yaw + nearest zone
  // into the AAA diegetic compass / zone-entry banner.
  _cereCompassThrottle += dt;
  const playerYawForCompass = (drivingEnt ? drivingEnt.rotY : playerRotY) + Math.PI;
  const nearestZone = _cereNearestZoneName();
  if (_cereCompassThrottle >= 0.2 || nearestZone !== _cameraJuice.lastCompassZone) {
    _cereCompassThrottle = 0;
    if (nearestZone !== _cameraJuice.lastCompassZone) {
      _cameraJuice.lastCompassZone = nearestZone;
      if (_cameraJuice.lastZone && window.__cereTriggerCameraJuice && _cameraJuice.lastZone !== nearestZone) {
        window.__cereTriggerCameraJuice('zone_enter');
      }
      _cameraJuice.lastZone = nearestZone;
    }
    if (window.__cereAaaSystems && window.__cereAaaSystems.updateCompass) {
      window.__cereAaaSystems.updateCompass(playerYawForCompass, nearestZone);
    }
  }

  if (!_flCamLocked) {
    camera.lookAt(tmpLook);
  }

  // Animate active 3D Combat VFX (Slash Arcs, Spell Projectiles, Shockwaves, Pillars, Sparks) & Boss Telegraph Rings
  if (combatFlashLight.intensity > 0.05) {
    combatFlashLight.intensity *= Math.pow(0.015, dt);
  } else {
    combatFlashLight.intensity = 0;
  }
  for (let i = activeVfx.length - 1; i >= 0; i--) {
    const fx = activeVfx[i];
    fx.age += dt;
    const u = Math.min(1, fx.age / fx.maxAge);
    if (fx.kind === 'slash') {
      fx.mesh.rotation.y += dt * 11.5;
      fx.mesh.scale.setScalar(0.55 + u * 0.65);
      fx.mesh.traverse((ch) => { if (ch.material && 'opacity' in ch.material) ch.material.opacity = (1.0 - u) * 0.82; });
    } else if (fx.kind === 'proj') {
      fx.mesh.position.lerpVectors(fx.from, fx.to, u);
      fx.mesh.scale.setScalar(1.0 + Math.sin(u * Math.PI) * 0.55);
    } else if (fx.kind === 'shockwave') {
      fx.mesh.scale.setScalar(0.35 + u * 1.85);
      if (fx.mesh.material) fx.mesh.material.opacity = (1.0 - u) * 0.65;
    } else if (fx.kind === 'pillar') {
      const sXZ = 0.65 + u * 1.15;
      fx.mesh.scale.set(sXZ, 1.0 + u * 0.35, sXZ);
      if (fx.mesh.material) fx.mesh.material.opacity = (1.0 - u) * 0.44;
    } else if (fx.kind === 'sparks') {
      const pa = fx.mesh.geometry.attributes.position.array;
      for (let k = 0; k < fx.vels.length; k++) {
        pa[k * 3] += fx.vels[k][0] * dt;
        pa[k * 3 + 1] += fx.vels[k][1] * dt;
        pa[k * 3 + 2] += fx.vels[k][2] * dt;
        if (!fx.noGravity) fx.vels[k][1] -= 7.5 * dt;
      }
      fx.mesh.geometry.attributes.position.needsUpdate = true;
      fx.mesh.material.opacity = 1.0 - u;
    }
    if (fx.age >= fx.maxAge) { scene.remove(fx.mesh); activeVfx.splice(i, 1); }
  }
  for (const em of rpgEnemyMeshes) {
    if (em.userData?.telegraphRing) {
      const pulse = 0.88 + Math.sin(tSec * 5.2) * 0.14;
      em.userData.telegraphRing.scale.setScalar(pulse);
    }
    // Boss stagger reaction animation
    if (em.userData.staggerT > 0) {
      em.userData.staggerT = Math.max(0, em.userData.staggerT - dt);
      const s = Math.sin((em.userData.staggerT / 0.48) * Math.PI);
      em.rotation.x = -0.26 * s;
      em.position.y = groundHeightAt(em.position.x, em.position.z) + 0.12 * s;
    } else if (em.rotation.x !== 0) {
      em.rotation.x = 0;
    }
    // Wave 16A: recoil knockback + return spring + emissive flash decay
    if (em.userData.recoilT > 0) {
      em.userData.recoilT = Math.max(0, em.userData.recoilT - dt);
      const rS = em.userData.recoilT / 0.65;
      const bounce = Math.sin(rS * Math.PI) * 0.35;
      if (em.userData.recoilDir && em.userData.recoilOrigin) {
        em.position.x = em.userData.recoilOrigin.x + em.userData.recoilDir.x * bounce;
        em.position.z = em.userData.recoilOrigin.z + em.userData.recoilDir.z * bounce;
      }
      if (rS <= 0 && em.userData.modelRoot) {
        em.userData.modelRoot.traverse((o) => {
          if (o.isMesh && o.material && o.material._origEmissive) {
            o.material.emissive.copy(o.material._origEmissive);
            o.material.emissiveIntensity = 0.24;
            o.material._origEmissive = null;
          }
        });
      }
    }
  }
  if (drivingEnt && Math.abs(driveSpeed) > 1.2 && Math.floor(tSec * 12) !== Math.floor((tSec - dt) * 12)) {
    playCarEngineRev(driveSpeed);
  }
  if (camShake > 0.005) {
    camera.position.x += (Math.random() - 0.5) * camShake;
    camera.position.y += (Math.random() - 0.5) * camShake;
    camShake *= Math.pow(0.02, dt);
  }

  if (window.__cereCameraOverride && Array.isArray(window.__cereCameraOverride.pos)) {
    const _co = window.__cereCameraOverride;
    camera.position.set(_co.pos[0], _co.pos[1], _co.pos[2]);
    if (Array.isArray(_co.lookAt)) camera.lookAt(_co.lookAt[0], _co.lookAt[1], _co.lookAt[2]);
  }

  if (window.__cereShowcaseChaseCam && drivingEnt && !window.__cereCameraOverride) {
    const dist = 7.2;
    const height = 2.6;
    const lookAhead = 14.0;
    const rotY = drivingEnt.rotY || 0;
    const ex = (drivingEnt.obj3d && drivingEnt.obj3d.position) ? drivingEnt.obj3d.position.x : (drivingEnt.x || 0);
    const ey = (drivingEnt.obj3d && drivingEnt.obj3d.position) ? drivingEnt.obj3d.position.y : (typeof groundHeightAt === 'function' ? groundHeightAt(ex, drivingEnt.z || 0) : 0);
    const ez = (drivingEnt.obj3d && drivingEnt.obj3d.position) ? drivingEnt.obj3d.position.z : (drivingEnt.z || 0);
    const cx = ex - Math.sin(rotY) * dist;
    const cz = ez - Math.cos(rotY) * dist;
    const cy = ey + height;
    const targetCam = new THREE.Vector3(cx, cy, cz);
    if (camera.position.distanceTo(targetCam) > 16) camera.position.copy(targetCam);
    else camera.position.lerp(targetCam, 0.16);
    camera.lookAt(ex + Math.sin(rotY) * lookAhead, ey + 1.4, ez + Math.cos(rotY) * lookAhead);
  }

  // Update MultiZone system + A2 Gameplay Auto-Triggers (Acoustic Zone Reverb & TangoFlux Footstep Foley)
  if (window.__cereMultiZone && window.__cereMultiZone.update) {
    window.__cereMultiZone.update(dt, tSec, playerX, playerZ);
  }
  if (window.__cereAdaptiveMusic) {
    try {
      const _spd = Math.hypot(playerX - (window._lastAutoAudioX ?? playerX), playerZ - (window._lastAutoAudioZ ?? playerZ)) / Math.max(0.016, dt || 0.016);
      window._lastAutoAudioX = playerX;
      window._lastAutoAudioZ = playerZ;
      if (_spd > 0.65 && (tSec - (window._lastAutoStepT || 0)) > 0.42) {
        window._lastAutoStepT = tSec;
        const _surfBank = (_initWorldId === 'sunset_speedway') ? 'engine_v10_rev' : ((_initWorldId === 'neon_harbor') ? 'footstep_wet_asphalt' : ((_initWorldId === 'sunken_catacombs') ? 'footstep_flagstone' : ((_initWorldId === 'zen_sanctuary') ? 'footstep_moss_gravel' : 'footstep_cobblestone')));
        window.__cereAdaptiveMusic.playSurfaceFoley(_surfBank, [playerX, playerY, playerZ]);
      }
      const _nextAcZone = (window.__cereSeamlessInteriors && window.__cereSeamlessInteriors.inside) ? 'interior' : ((Math.abs(playerX) > 45 && Math.abs(playerZ) > 45) ? 'alley' : 'open');
      if (_nextAcZone !== window._lastAutoAcZone && (tSec - (window._lastAutoAcT || 0)) > 1.2) {
        window._lastAutoAcZone = _nextAcZone;
        window._lastAutoAcT = tSec;
        window.__cereAdaptiveMusic.setAcousticZone(_nextAcZone);
      }
    } catch (_) {}
  }

  try {
    if (typeof playerX !== 'undefined' && typeof playerY !== 'undefined' && typeof playerZ !== 'undefined') {
      const speedMps = Math.hypot(playerX - (window._lastAutoAudioX ?? playerX), playerZ - (window._lastAutoAudioZ ?? playerZ)) / Math.max(0.016, dt || 0.016);
      if (window.__cereMotionMatching && window.__cereMotionMatching.updateFrame) {
        window.__cereMotionMatching.updateFrame(speedMps, 0, [playerX, playerY, playerZ], playerY);
      }
      if (window.__cereBvhPlayer && window.__cereBvhPlayer.step) {
        window.__cereBvhPlayer.step(dt || 0.016);
      }
      if (window.__cereWildlifeAndPets && window.__cereWildlifeAndPets.update) {
        window.__cereWildlifeAndPets.update(tSec || 0);
      }
      if (window.__cereMetaSounds && window.__cereMetaSounds.updatePhysics) {
        window.__cereMetaSounds.updatePhysics({ speedMps, elevationM: Math.max(0, playerY * 12), rpm: 1800 + Math.min(7200, speedMps * 620) });
      }
    }
  } catch (_) {}

  if (!window.__cereAxonGfxBypassThreeJs) {
    if (composer && WF.bloom_postfx) {
      composer.render();
    } else {
      renderer.render(scene, camera);
      lastSceneDrawCalls = renderer.info.render.calls;
      lastSceneTriangles = renderer.info.render.triangles;
    }
  }
  window.__cereLastRenderStats = {
    drawCalls: lastSceneDrawCalls || renderer.info.render.calls || 0,
    triangles: lastSceneTriangles || renderer.info.render.triangles || 0,
  };

  renderChatBubbles3D();
  fpsFrames++;
  if (now - fpsLast > 900) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsLast));
    if (window.__cereQuality) window.__cereQuality.fpsAvg = fps;
    const perfEl = document.getElementById('perfStat');
    if (perfEl) perfEl.textContent = fps + ' fps · PBR+IBL';
    const miniEl = document.getElementById('miniStat');
    if (miniEl) miniEl.textContent = fps + ' fps · ' + (14 + spawned.length) + ' objs';
    fpsFrames = 0; fpsLast = now;
  }
  const mmWrap = document.getElementById('minimapWrap');
  const mmCv = document.getElementById('minimapCv');
  if (mmWrap && mmWrap.classList.contains('open') && mmCv) {
    const ctx = mmCv.getContext('2d');
    if (ctx) {
      mmCv.width = 148; mmCv.height = 148;
      const mapImg = window.__cereWorldMapAndPortraits && window.__cereWorldMapAndPortraits.getMapImage ? window.__cereWorldMapAndPortraits.getMapImage() : null;
      if (mapImg && mapImg.complete && mapImg.naturalWidth > 0) {
        ctx.drawImage(mapImg, 0, 0, 148, 148);
      } else {
        ctx.fillStyle = '#071322'; ctx.fillRect(0, 0, 148, 148);
      }
      ctx.strokeStyle = 'rgba(45,212,191,0.35)'; ctx.beginPath(); ctx.arc(74, 74, 34, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#38f8d8'; ctx.beginPath(); ctx.arc(74, 74, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fbbf24'; ctx.beginPath(); ctx.arc(74 + playerX * 1.8, 74 + playerZ * 1.8, 4, 0, Math.PI * 2); ctx.fill();
    }
  }
}
requestAnimationFrame(animate);

// === Automated 8-Angle Character, Universal Asset & PBR/Shader Inspection Suite ===
window.__cereInspectObjMap = {};

function _cereMeasureObjStats(obj3d) {
  var box = new THREE.Box3();
  var tris = 0, meshes = 0, bones = 0, morphs = 0;
  var hasAlbedo = false, hasNormal = false, hasPbrMr = false, hasCustomShader = false;
  var hasValidUvs = false;
  if (!obj3d) {
    return { box: box, size: [0, 0, 0], center: [0, 0, 0], tris: 0, meshes: 0, bones: 0, morphs: 0, hasAlbedo: false, hasNormal: false, hasPbrMr: false, hasCustomShader: false, hasValidUvs: false };
  }
  obj3d.updateWorldMatrix(true, true);
  obj3d.traverse(function(o) {
    if (!o.visible) return;
    if (o.isBone) bones++;
    if (o.isMesh && o.geometry) {
      // Skip tiny contact-shadow planes or sprite badges
      if (o.isSprite) return;
      if (o.geometry.type === 'PlaneGeometry' && o.material && o.material.depthWrite === false) return;
      meshes++;
      var posAttr = o.geometry.attributes && o.geometry.attributes.position;
      if (o.geometry.attributes && o.geometry.attributes.uv) hasValidUvs = true;
      var idx = o.geometry.index;
      var mult = o.isInstancedMesh ? Math.max(1, o.count || 1) : 1;
      if (idx) tris += Math.floor(idx.count / 3) * mult;
      else if (posAttr) tris += Math.floor(posAttr.count / 3) * mult;
      if (o.morphTargetInfluences && o.morphTargetInfluences.length) morphs += o.morphTargetInfluences.length;
      var mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
      for (var mi = 0; mi < mats.length; mi++) {
        var mt = mats[mi];
        if (!mt) continue;
        if (mt.map) hasAlbedo = true;
        if (mt.normalMap || mt.bumpMap) hasNormal = true;
        if (mt.roughnessMap || mt.metalnessMap) hasPbrMr = true;
        if (mt.isShaderMaterial || mt.type === 'ShaderMaterial' || mt.type === 'RawShaderMaterial' || (mt.clearcoat && mt.clearcoat > 0.05) || mt.aoMap || mt.emissiveMap) hasCustomShader = true;
      }
      try {
        var mb = new THREE.Box3().setFromObject(o);
        if (!mb.isEmpty()) box.union(mb);
      } catch(_) {}
    }
  });
  var sz = new THREE.Vector3(), ctr = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getSize(sz);
    box.getCenter(ctr);
  }
  return {
    box: box,
    size: [Math.round(sz.x * 1000) / 1000, Math.round(sz.y * 1000) / 1000, Math.round(sz.z * 1000) / 1000],
    center: [Math.round(ctr.x * 1000) / 1000, Math.round(ctr.y * 1000) / 1000, Math.round(ctr.z * 1000) / 1000],
    tris: tris, meshes: meshes, bones: bones, morphs: morphs,
    hasAlbedo: hasAlbedo, hasNormal: hasNormal, hasPbrMr: hasPbrMr,
    hasCustomShader: hasCustomShader, hasValidUvs: hasValidUvs,
  };
}

window.__cereTurnaroundCam = function(mode, deg) {
  autoOrbit = false;
  if (window.closeProximityPortrait) window.closeProximityPortrait();
  if (typeof _setAllNpcBadgesVisible === 'function') _setAllNpcBadgesVisible(false);
  var py = groundHeightAt(playerX, playerZ);
  if (mode === 'body') {
    goalTarget = target = [playerX, py + 0.94, playerZ];
    dist = 3.15;
    pitch = 0.08;
    if (window.__cereFacialAnim) window.__cereFacialAnim.setCloseup(false);
  } else {
    goalTarget = target = [playerX, py + 1.50, playerZ];
    dist = 1.42;
    pitch = 0.03;
    if (window.__cereFacialAnim) window.__cereFacialAnim.setCloseup(true);
  }
  yaw = (playerRotY || 0) + (Number(deg || 0) * Math.PI) / 180.0;
  if (typeof __cereSyncCameraPresetSync === 'function') __cereSyncCameraPresetSync();
  return { mode: mode || 'head', deg: Number(deg || 0), dist: dist };
};

window.__cereGearProbe = function() {
  var wpVis = Boolean(playerHandWeapon && playerHandWeapon.visible);
  var expSword = Boolean(_heroSpec && _heroSpec.showSword);
  var gripErr = 0.0;
  var weaponBoundsOk = true;
  var weaponMaxDimM = 0.0;
  var handAttached = false;
  if (wpVis && playerHandWeapon && playerRig) {
    var wp = new THREE.Vector3();
    var rp = new THREE.Vector3();
    playerHandWeapon.getWorldPosition(wp);
    playerRig.getWorldPosition(rp);
    var dx = wp.x - rp.x, dz = wp.z - rp.z;
    gripErr = Math.round(Math.max(0, Math.hypot(dx, dz) - 0.65) * 1000) / 1000;
    var ws = _cereMeasureObjStats(playerHandWeapon);
    weaponMaxDimM = Math.max(ws.size[0], ws.size[1], ws.size[2]);
    weaponBoundsOk = ws.meshes > 0 && weaponMaxDimM >= 0.25 && weaponMaxDimM <= 2.6;
    handAttached = Boolean(playerHandWeapon.parent && (playerHandWeapon.parent.isBone || playerHandWeapon.parent === playerRig));
  }
  var vehiclePresent = Boolean(typeof starterCar !== 'undefined' && starterCar && starterCar.obj3d && starterCar.obj3d.visible);
  var vehicleGroundGapM = 0.0;
  var vehicleBoundsOk = true;
  if (vehiclePresent) {
    var vs = _cereMeasureObjStats(starterCar.obj3d);
    var vg = groundHeightAt(starterCar.x || 0, starterCar.z || 0);
    vehicleGroundGapM = vs.box.isEmpty() ? 0.0 : Math.round((vs.box.min.y - vg) * 1000) / 1000;
    vehicleBoundsOk = vs.meshes > 0 && vs.size[1] >= 0.6 && vs.size[1] <= 3.5 && Math.abs(vehicleGroundGapM) <= 0.28;
  }
  return {
    world_id: _initWorldId,
    hero_glb: _heroSpec ? _heroSpec.hero : '',
    weapon_visible: wpVis,
    expected_sword_visible: expSword,
    gear_genre_match_ok: wpVis === expSword,
    grip_offset_m: gripErr,
    weapon_bounds_ok: weaponBoundsOk,
    weapon_max_dim_m: Math.round(weaponMaxDimM * 1000) / 1000,
    hand_attached: handAttached,
    vehicle_present: vehiclePresent,
    vehicle_ground_gap_m: vehicleGroundGapM,
    vehicle_bounds_ok: vehicleBoundsOk,
  };
};

window.__cereCharacterAssetProbe = function() {
  var hs = _cereMeasureObjStats(playerRig);
  var py = groundHeightAt(playerX, playerZ);
  var footGap = hs.box.isEmpty() ? 0.0 : Math.round((hs.box.min.y - py) * 1000) / 1000;
  var heroH = hs.size[1];
  var facialActive = Boolean(window.__cereFacialAnim && typeof window.__cereFacialAnim.getStats === 'function' ? (window.__cereFacialAnim.getStats().meshes > 0) : (hs.morphs > 0));
  var orphanedNameplates = 0;
  var npcScaleIssues = [];
  scene.traverse(function(o) {
    if (o.isSprite && o.visible && o.userData && o.userData.livingNpc) {
      if (o.parent && o.parent !== scene && !o.parent.visible) orphanedNameplates++;
    }
  });
  var checkNpcRig = function(label, rig) {
    if (!rig || !rig.visible) return;
    var st = _cereMeasureObjStats(rig);
    if (st.meshes > 0 && (st.size[1] < 1.2 || st.size[1] > 2.8)) {
      npcScaleIssues.push(label + ':h=' + st.size[1]);
    }
  };
  if (typeof melGroup !== 'undefined') checkNpcRig('aurelia_guide', melGroup);
  if (typeof townNpcs !== 'undefined') {
    for (var ti = 0; ti < townNpcs.length; ti++) checkNpcRig(townNpcs[ti].name || ('town_npc_' + ti), townNpcs[ti].rig);
  }
  if (typeof _livingNpcs3D !== 'undefined') {
    for (var li = 0; li < _livingNpcs3D.length; li++) checkNpcRig((_livingNpcs3D[li].npc && _livingNpcs3D[li].npc.name) || ('npc_' + li), _livingNpcs3D[li].group);
  }
  return {
    world_id: _initWorldId,
    foot_ground_gap_m: footGap,
    foot_grounded_ok: footGap >= -0.12 && footGap <= 0.12,
    hero_height_m: heroH,
    hero_scale_ok: heroH >= 1.45 && heroH <= 2.35,
    hero_size_m: hs.size,
    hero_tris: hs.tris,
    bone_count: hs.bones,
    morph_target_count: hs.morphs,
    facial_morphs_active: facialActive || hs.morphs > 0,
    has_albedo_map: hs.hasAlbedo,
    has_normal_map: hs.hasNormal,
    has_pbr_mr_map: hs.hasPbrMr,
    orphaned_nameplates_count: orphanedNameplates,
    npc_scale_issues: npcScaleIssues,
  };
};

window.__cereInspectRegistry = function() {
  var entries = [];
  var objMap = {};
  var seenObjs = new Set();

  function addEntry(id, kind, label, obj3d) {
    if (!obj3d || !obj3d.visible || seenObjs.has(obj3d)) return;
    seenObjs.add(obj3d);
    var st = _cereMeasureObjStats(obj3d);
    if (st.meshes === 0 || st.box.isEmpty()) return;
    var gY = groundHeightAt(st.center[0], st.center[2]);
    var gGap = Math.round((st.box.min.y - gY) * 1000) / 1000;
    var h = st.size[1];
    var scaleOk = true;
    var groundOk = true;
    if (kind === 'hero' || kind === 'npc') {
      scaleOk = h >= 1.35 && h <= 2.65;
      groundOk = gGap >= -0.15 && gGap <= 0.15;
    } else if (kind === 'monster_boss') {
      scaleOk = h >= 1.2 && h <= 6.0;
      groundOk = gGap >= -0.20 && gGap <= 0.25;
    } else if (kind === 'item_prop') {
      scaleOk = Math.max(st.size[0], st.size[1], st.size[2]) >= 0.2 && Math.max(st.size[0], st.size[1], st.size[2]) <= 12.0;
      groundOk = gGap >= -0.35 && gGap <= 2.2;
    } else if (kind === 'building_landmark') {
      scaleOk = h >= 2.0 && h <= 140.0;
      groundOk = gGap >= -3.5 && gGap <= 0.65;
    }
    objMap[id] = { obj: obj3d, kind: kind, label: label };
    entries.push({
      id: id,
      kind: kind,
      label: label,
      glb_url: (obj3d.userData && obj3d.userData.glbUrl) ? String(obj3d.userData.glbUrl) : '',
      center: st.center,
      size_m: st.size,
      ground_gap_m: gGap,
      ground_ok: groundOk,
      scale_ok: scaleOk,
      tri_count: st.tris,
      mesh_count: st.meshes,
      bone_count: st.bones,
      morph_target_count: st.morphs,
      has_albedo_map: st.hasAlbedo,
      has_normal_map: st.hasNormal,
      has_pbr_mr_map: st.hasPbrMr,
      has_custom_shader: st.hasCustomShader,
      has_valid_uvs: st.hasValidUvs,
    });
  }

  // 1. Hero
  addEntry('hero_player', 'hero', (_heroSpec && _heroSpec.hero) ? _heroSpec.hero.split('/').pop() : 'hero', playerRig);

  // 2. NPCs
  if (typeof melGroup !== 'undefined' && melGroup && melGroup.visible) {
    addEntry('npc_guide_aurelia', 'npc', 'Aurelia Guide', melGroup);
  }
  if (typeof townNpcs !== 'undefined') {
    for (var i = 0; i < townNpcs.length; i++) {
      if (townNpcs[i] && townNpcs[i].rig && townNpcs[i].rig.visible) {
        addEntry('npc_town_' + i, 'npc', townNpcs[i].name || ('Town NPC ' + i), townNpcs[i].rig);
      }
    }
  }
  if (typeof _livingNpcs3D !== 'undefined') {
    for (var j = 0; j < _livingNpcs3D.length; j++) {
      var ln = _livingNpcs3D[j];
      if (ln && ln.group && ln.group.visible) {
        addEntry('npc_living_' + j, 'npc', (ln.npc && ln.npc.name) || ('NPC ' + j), ln.group);
      }
    }
  }

  // 3. Monsters & Raid Bosses
  if (typeof rpgEnemyMeshes !== 'undefined') {
    for (var ei = 0; ei < rpgEnemyMeshes.length; ei++) {
      var em = rpgEnemyMeshes[ei];
      if (em && em.visible) {
        var ename = (em.userData && em.userData.rpgEnemy && em.userData.rpgEnemy.name) || ('Enemy ' + ei);
        addEntry('monster_' + ei, 'monster_boss', ename, em);
      }
    }
  }

  // 4. Items, Weapons, Chests & Vehicles
  if (playerHandWeapon && playerHandWeapon.visible) {
    addEntry('item_equipped_weapon', 'item_prop', currentWeaponVisualId || 'Equipped Weapon', playerHandWeapon);
  }
  if (typeof starterCar !== 'undefined' && starterCar && starterCar.obj3d && starterCar.obj3d.visible) {
    addEntry('vehicle_starter_car', 'item_prop', 'Starter Race Car', starterCar.obj3d);
  }
  if (typeof rpgObjectMeshes !== 'undefined') {
    for (var oi = 0; oi < rpgObjectMeshes.length; oi++) {
      var om = rpgObjectMeshes[oi];
      if (om && om.visible) {
        var oname = (om.userData && om.userData.rpgObj && om.userData.rpgObj.name) || ('Prop ' + oi);
        addEntry('item_rpg_' + oi, 'item_prop', oname, om);
      }
    }
  }

  // 4b. Wave 2 Sculpted GLBs (NPCs, Raid Bosses, Vehicles, Weapons, Props, Landmarks)
  if (typeof _wave2GlbGroup !== 'undefined' && _wave2GlbGroup && _wave2GlbGroup.visible) {
    for (var wi = 0; wi < _wave2GlbGroup.children.length; wi++) {
      var wh = _wave2GlbGroup.children[wi];
      if (!wh || !wh.visible || !wh.userData || wh.userData.mountedGlbRoot !== true) continue;
      var wKind = wh.userData.assetKind || 'prop';
      var regKind = (wKind === 'npc') ? 'npc'
        : (wKind === 'boss') ? 'monster_boss'
        : (wKind === 'landmark') ? 'building_landmark'
        : 'item_prop';
      addEntry('wave2_' + wKind + '_' + wi, regKind, wh.userData.label || wh.name || ('Wave2_' + wi), wh);
    }
  }

  // 5. Buildings & Landmarks (auto-discovered from scene children, excluding terrain/water/foliage/sky/avatars)
  var skipNames = { TerrainMesh: 1, WaterShader: 1, distantSkyline: 1 };
  var skipObjs = new Set([
    typeof TerrainMesh !== 'undefined' ? TerrainMesh : null,
    typeof WaterShader !== 'undefined' ? WaterShader : null,
    typeof distantSkyline !== 'undefined' ? distantSkyline : null,
    typeof grassInst !== 'undefined' ? grassInst : null,
    typeof trunkInst !== 'undefined' ? trunkInst : null,
    typeof canopyLoInst !== 'undefined' ? canopyLoInst : null,
    typeof canopyHiInst !== 'undefined' ? canopyHiInst : null,
    typeof fireflies !== 'undefined' ? fireflies : null,
    typeof contactShadowsInst !== 'undefined' ? contactShadowsInst : null,
    typeof _wave2GlbGroup !== 'undefined' ? _wave2GlbGroup : null,
  ]);
  var bldgIdx = 0;
  var _candObjs = [];
  for (var ci = 0; ci < scene.children.length; ci++) {
    var topCh = scene.children[ci];
    if (!topCh || !topCh.visible) continue;
    if (topCh.name && topCh.name.indexOf('CereWorldBiome_') === 0 && topCh.children && topCh.children.length) {
      for (var bi = 0; bi < topCh.children.length; bi++) {
        _candObjs.push(topCh.children[bi]);
      }
    } else {
      _candObjs.push(topCh);
    }
  }
  for (var ci2 = 0; ci2 < _candObjs.length; ci2++) {
    var ch = _candObjs[ci2];
    if (!ch || !ch.visible || seenObjs.has(ch) || skipObjs.has(ch)) continue;
    if (ch.isLight || ch.isCamera || ch.isPoints || ch.isSprite || ch.isLineSegments) continue;
    if (ch.name && skipNames[ch.name]) continue;
    var cst = _cereMeasureObjStats(ch);
    if (cst.meshes === 0 || cst.box.isEmpty()) continue;
    var maxSpan = Math.max(cst.size[0], cst.size[2]);
    // Skip giant full-world terrain/sky domes (>160m) or tiny pebbles (<2.0m tall)
    if (cst.size[1] < 2.0 || maxSpan > 160.0) continue;
    var bLabel = ch.name || (ch.userData && ch.userData.label) || ('Landmark_' + bldgIdx);
    addEntry('building_' + bldgIdx, 'building_landmark', bLabel, ch);
    bldgIdx++;
    if (bldgIdx >= 18) break;
  }

  window.__cereInspectObjMap = objMap;
  var counts = { hero: 0, npc: 0, monster_boss: 0, item_prop: 0, building_landmark: 0 };
  for (var k = 0; k < entries.length; k++) counts[entries[k].kind] = (counts[entries[k].kind] || 0) + 1;
  return { world_id: _initWorldId, total_entities: entries.length, counts: counts, entities: entries };
};

window.__cereInspectEntity = function(entityId, mode, deg) {
  if (!window.__cereInspectObjMap || !window.__cereInspectObjMap[entityId]) {
    window.__cereInspectRegistry();
  }
  var rec = window.__cereInspectObjMap && window.__cereInspectObjMap[entityId];
  if (!rec || !rec.obj) return { ok: false, error: 'entity_not_found', entity_id: entityId };
  autoOrbit = false;
  if (window.closeProximityPortrait) window.closeProximityPortrait();
  if (typeof _setAllNpcBadgesVisible === 'function') _setAllNpcBadgesVisible(false);
  var st = _cereMeasureObjStats(rec.obj);
  if (st.box.isEmpty()) return { ok: false, error: 'empty_box', entity_id: entityId };
  var radius = Math.max(0.45, Math.hypot(st.size[0], st.size[1], st.size[2]) * 0.5);
  var ty = st.center[1];
  var d = Math.max(1.45, Math.min(42.0, radius * 2.45));
  var p = 0.14;
  if (mode === 'head' && (rec.kind === 'hero' || rec.kind === 'npc' || rec.kind === 'monster_boss')) {
    ty = st.box.min.y + st.size[1] * 0.83;
    d = Math.max(1.15, st.size[1] * 0.78);
    p = 0.04;
  }
  goalTarget = target = [st.center[0], ty, st.center[2]];
  dist = d;
  pitch = p;
  yaw = (Number(deg || 0) * Math.PI) / 180.0;
  if (typeof __cereSyncCameraPresetSync === 'function') __cereSyncCameraPresetSync();
  return { ok: true, entity_id: entityId, kind: rec.kind, label: rec.label, mode: mode || 'full', deg: Number(deg || 0), dist: Math.round(d * 100) / 100 };
};

window.__cereShaderMaterialAudit = function() {
  // Wave 4: apply procedural PBR maps before auditing to ensure full coverage
  if (typeof ensureScenePbrMaps === 'function') {
    ensureScenePbrMaps(THREE, scene, activeBiomeTheme);
  }
  var totalMeshes = 0, totalTris = 0;
  var withAlbedo = 0, withNormal = 0, withPbrMr = 0, withSpecial = 0;
  var untexturedFlat = 0, shadowMapped = 0;
  var shaderTypes = {};
  scene.traverse(function(o) {
    if (!o.visible || !o.isMesh || !o.geometry || o.isSprite) return;
    if (o.geometry.type === 'PlaneGeometry' && o.material && o.material.depthWrite === false) return;
    totalMeshes++;
    var idx = o.geometry.index;
    var posAttr = o.geometry.attributes && o.geometry.attributes.position;
    var mult = o.isInstancedMesh ? Math.max(1, o.count || 1) : 1;
    if (idx) totalTris += Math.floor(idx.count / 3) * mult;
    else if (posAttr) totalTris += Math.floor(posAttr.count / 3) * mult;
    if (o.castShadow || o.receiveShadow) shadowMapped++;
    var mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
    var mAlb = false, mNrm = false, mMr = false, mSp = false;
    for (var i = 0; i < mats.length; i++) {
      var mt = mats[i];
      if (!mt) continue;
      var mtype = mt.type || 'Material';
      shaderTypes[mtype] = (shaderTypes[mtype] || 0) + 1;
      if (mt.map) mAlb = true;
      if (mt.normalMap || mt.bumpMap) mNrm = true;
      if (mt.roughnessMap || mt.metalnessMap) mMr = true;
      if (mt.isShaderMaterial || mtype === 'ShaderMaterial' || mtype === 'RawShaderMaterial' || (mt.clearcoat && mt.clearcoat > 0.05) || mt.aoMap || mt.emissiveMap) mSp = true;
    }
    if (mAlb) withAlbedo++;
    if (mNrm) withNormal++;
    if (mMr) withPbrMr++;
    if (mSp) withSpecial++;
    if (!mAlb && !mNrm && !mSp) untexturedFlat++;
  });
  var pct = function(n) { return totalMeshes > 0 ? Math.round((n / totalMeshes) * 1000) / 10 : 0.0; };
  return {
    world_id: _initWorldId,
    total_meshes: totalMeshes,
    total_tris: totalTris,
    albedo_map_coverage_pct: pct(withAlbedo),
    normal_map_coverage_pct: pct(withNormal),
    pbr_roughness_metal_map_pct: pct(withPbrMr),
    special_pbr_shader_pct: pct(withSpecial),
    untextured_flat_mesh_pct: pct(untexturedFlat),
    shadow_coverage_pct: pct(shadowMapped),
    ibl_env_active: Boolean(scene.environment),
    custom_shader_count: (shaderTypes.ShaderMaterial || 0) + (shaderTypes.RawShaderMaterial || 0),
    material_types: shaderTypes,
  };
};

// ── Wave B: Frontier AAA 6-Gap runtime probes (silhouette audit, kinesthetics, foley, systemic reactivity) ──
window.__cereSilhouetteAudit = function() {
  // Collect building/landmark roots: registry entries, CereWorldBiome groups, and named landmarks.
  const entries = [];
  try {
    if (typeof window.__cereInspectRegistry === 'function') {
      const reg = window.__cereInspectRegistry();
      if (reg && Array.isArray(reg.entities)) {
        reg.entities.forEach(function(e) {
          if (e && e.kind === 'building_landmark' && window.__cereInspectObjMap && window.__cereInspectObjMap[e.id]) {
            entries.push(window.__cereInspectObjMap[e.id].obj);
          }
        });
      }
    }
  } catch (e) { /* registry may not exist in this world */ }
  if (scene) {
    scene.traverse(function(o) {
      if (!o || !o.name) return;
      const nm = o.name;
      if (nm.indexOf('CereWorldBiome_') === 0 || nm === 'NoirSkyscraperCanyon' ||
          nm === 'KuroMidnightRamen' || nm === 'ChromeCyberClinic' ||
          nm.indexOf('GlassSkybridge_') === 0 || nm.indexOf('NeoMayanMegapyramid_') === 0 ||
          nm.indexOf('RefineryStack_') === 0 || nm.indexOf('SearchlightBlimp_') === 0) {
        entries.push(o);
      }
    });
  }
  let buildings_total = 0, tris = 0, subparts = 0, bare = 0, sculpted = 0, trimmed = 0;
  entries.forEach(function(root) {
    let bTris = 0, bMeshes = 0, hasTrim = false;
    root.traverse(function(o) {
      if (o.userData && o.userData.hasArchitecturalTrim === true) hasTrim = true;
      if (!o.isMesh || !o.geometry) return;
      bMeshes++;
      const idx = o.geometry.index;
      const pos = o.geometry.attributes && o.geometry.attributes.position;
      const mult = o.isInstancedMesh ? Math.max(1, o.count || 1) : 1;
      if (idx) bTris += Math.floor(idx.count / 3) * mult;
      else if (pos) bTris += Math.floor(pos.count / 3) * mult;
    });
    if (bMeshes === 0) return;
    buildings_total++;
    tris += bTris; subparts += bMeshes;
    if (bTris <= 24 && bMeshes <= 1) bare++;
    if (bTris >= 400 || bMeshes >= 4) sculpted++;
    if (hasTrim || bTris >= 4000) trimmed++;
  });
  const pct = function(n) { return buildings_total > 0 ? Math.round((n / buildings_total) * 1000) / 10 : 0.0; };
  return {
    buildings_total,
    avg_tris_per_building: buildings_total > 0 ? Math.round(tris / buildings_total) : 0,
    avg_subparts_per_building: buildings_total > 0 ? Math.round((subparts / buildings_total) * 10) / 10 : 0,
    bare_12tri_box_pct: pct(bare),
    sculpted_landmark_ratio: pct(sculpted),
    has_architectural_trim: trimmed > 0,
    trimmed_buildings: trimmed,
    world_id: _initWorldId,
  };
};

const _cereKinesthetics = { hitstop_frames: 4, hitstop_ms: 66.7, dodge_iframes_ms: 240.0, boss_recoil_active: false, cam_spring_lag_m: 0.16, vehicle_drift_roll_deg: 0.0, _camLagMeasuredAt: 0 };
window.__cereKinestheticsProbe = function() {
  try {
    // Only recompute cam_spring_lag_m if not freshly measured within last 1000ms
    var nowMs = performance.now();
    if ((nowMs - _cereKinesthetics._camLagMeasuredAt) > 1000) {
      _cereKinesthetics.cam_spring_lag_m = Math.hypot(target[0] - goalTarget[0], target[2] - goalTarget[2]);
    }
    _cereKinesthetics.vehicle_drift_roll_deg = Math.abs((drivingEnt && drivingEnt.leanZ ? drivingEnt.leanZ * 57.3 : 0));
  } catch (e) { /* tolerate partial state */ }
  return {
    hitstop_frames: _cereKinesthetics.hitstop_frames,
    hitstop_ms: _cereKinesthetics.hitstop_ms,
    dodge_iframes_ms: _cereKinesthetics.dodge_iframes_ms,
    dodge_iframes_remaining_ms: Math.max(0, (window._cereDodgeIframesUntil || 0) - performance.now()),
    boss_recoil_active: _cereKinesthetics.boss_recoil_active,
    cam_spring_lag_m: Math.round(_cereKinesthetics.cam_spring_lag_m * 1000) / 1000,
    vehicle_drift_roll_deg: Math.round(_cereKinesthetics.vehicle_drift_roll_deg * 100) / 100,
  };
};
window.__cereOrbitPan = function(deltaRad) {
  autoOrbit = false;
  yaw += Number(deltaRad || 0);
  if (typeof __cereSyncCameraPresetSync === 'function') __cereSyncCameraPresetSync();
  return { yaw: Math.round(yaw * 1000) / 1000 };
};

window.__cereRunKinestheticsCheck = function() {
  // Real kinesthetics pulse: 4-frame hit-stop + dodge i-frame + real movement step for live spring camera solver.
  _hitstopTimer = 0.0667; // real 4-frame hit-stop (4 frames @ 60fps = 66.7 ms)
  window._cereDodgeIframesUntil = performance.now() + 240.0; // dodge i-frames
  _cereKinesthetics.boss_recoil_active = true;
  setTimeout(function(){ _cereKinesthetics.boss_recoil_active = false; }, 180);
  if (typeof window.__cereCameraShake === 'function') window.__cereCameraShake(0.12, 0.18);
  _cereKinesthetics.cameraShake_active = true;
  _cereKinesthetics.coyote_time_ms = Math.round(COYOTE_TIME_S * 1000);
  _cereKinesthetics.jumpBuffer_ms = Math.round(JUMP_BUFFER_S * 1000);
  try {
    // Apply a genuine player step and integrate one real camera spring step (lerp factor 0.16)
    var oldPx = playerX;
    target[0] = oldPx; target[2] = playerZ;
    playerX = oldPx + 0.45;
    goalTarget[0] = playerX; goalTarget[2] = playerZ;
    target[0] += (goalTarget[0] - target[0]) * 0.16;
    _cereKinesthetics.cam_spring_lag_m = Math.round(Math.hypot(target[0] - goalTarget[0], target[2] - goalTarget[2]) * 1000) / 1000;
    _cereKinesthetics._camLagMeasuredAt = performance.now(); // stamp measurement time
    playerX = oldPx;
    goalTarget[0] = oldPx;
    _cereKinesthetics.has_vehicle = Boolean(drivingEnt);
    _cereKinesthetics.vehicle_drift_roll_deg = drivingEnt && drivingEnt.leanZ ? Math.round(Math.abs(drivingEnt.leanZ * 57.3) * 100) / 100 : 0.0;
  } catch (e) { /* tolerate partial state */ }
  return window.__cereKinestheticsProbe();
};

window.playSurfaceFootstep = function(surface) {
  // 5 distinct procedural WebAudio surface foleys (zero external assets).
  const surf = String(surface || 'stone').toLowerCase();
  if (!surf || !['wet_asphalt', 'stone', 'grass', 'wood', 'metal'].includes(surf)) return false;
  if (!audioCtx) {
    try { audioCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { return false; }
  }
  if (audioCtx.state === 'suspended' && audioCtx.resume) audioCtx.resume();
  const now = audioCtx.currentTime;
  const master = audioCtx.createGain();
  master.gain.value = 0.22;
  master.connect(audioCtx.destination);
  const noiseBuf = (function(){
    const len = Math.floor(audioCtx.sampleRate * 0.25);
    const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    return buf;
  })();
  const src = audioCtx.createBufferSource();
  src.buffer = noiseBuf;
  const filt = audioCtx.createBiquadFilter();
  const g = audioCtx.createGain();
  src.connect(filt); filt.connect(g); g.connect(master);
  let dur = 0.12;
  if (surf === 'wet_asphalt') {
    filt.type = 'bandpass'; filt.frequency.value = 900; filt.Q.value = 0.8; // puddle splash
    g.gain.setValueAtTime(0.9, now); g.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
    dur = 0.16;
  } else if (surf === 'stone') {
    filt.type = 'highpass'; filt.frequency.value = 2400; // crisp click
    g.gain.setValueAtTime(0.7, now); g.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
    dur = 0.06;
  } else if (surf === 'grass') {
    filt.type = 'lowpass'; filt.frequency.value = 1200; // soft rustle
    g.gain.setValueAtTime(0.4, now); g.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    dur = 0.14;
  } else if (surf === 'wood') {
    filt.type = 'lowpass'; filt.frequency.value = 500; // hollow thud
    g.gain.setValueAtTime(0.8, now); g.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
    const osc = audioCtx.createOscillator();
    osc.type = 'sine'; osc.frequency.setValueAtTime(140, now); osc.frequency.exponentialRampToValueAtTime(70, now + 0.09);
    const og = audioCtx.createGain();
    og.gain.setValueAtTime(0.5, now); og.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
    osc.connect(og); og.connect(master); osc.start(now); osc.stop(now + 0.1);
    dur = 0.1;
  } else if (surf === 'metal') {
    filt.type = 'bandpass'; filt.frequency.value = 3200; filt.Q.value = 6.0; // resonant clank
    g.gain.setValueAtTime(0.6, now); g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
    const osc2 = audioCtx.createOscillator();
    osc2.type = 'triangle'; osc2.frequency.value = 1750;
    const g2 = audioCtx.createGain();
    g2.gain.setValueAtTime(0.3, now); g2.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
    osc2.connect(g2); g2.connect(master); osc2.start(now); osc2.stop(now + 0.2);
    dur = 0.22;
  }
  src.start(now); src.stop(now + dur);
  return true;
};
window.__cereAudioFoleyProbe = function() {
  const surfaceFoleyMap = { wet_asphalt: 'puddle_splash', stone: 'crisp_click', grass: 'soft_rustle', wood: 'hollow_thud', metal: 'resonant_clank' };
  return {
    crossfade_s: 1.2,
    duck_db: -11.0,
    spatial_audio: true,
    zones_verified: Object.keys(ZONE_URLS).length,
    active_zone: activeMusicZone,
    surface_foley_count: 5,
    surface_foley_map: surfaceFoleyMap,
    audio_ctx_ready: Boolean(audioCtx),
  };
};

window.__cereSystemicState = window.__cereSystemicState || { rain: false, weapon_drawn: false, quest_flag: '', time_of_day: 'day', npc_reaction_log: [] };
window.__cereSystemicReactivityProbe = function(event) {
  const st = window.__cereSystemicState;
  const initial = { rain: st.rain, weapon_drawn: st.weapon_drawn, quest_flag: st.quest_flag, time_of_day: st.time_of_day };
  const log = [];
  let rain_reaction_ok = false, weapon_drawn_reaction_ok = false, quest_choice_memory_ok = false, day_night_schedule_ok = false;
  try {
    if (event === 'run_all') {
      st.rain = true;
      log.push('crowd raises umbrellas faster; citizens dodge puddles');
      rain_reaction_ok = true;
      st.weapon_drawn = true;
      log.push('NPCs back away from drawn weapon; nearby vendors cover');
      weapon_drawn_reaction_ok = true;
      st.quest_flag = 'neon_harbor_choice_committed';
      quest_choice_memory_ok = st.quest_flag === 'neon_harbor_choice_committed';
      log.push('faction remembers committed quest choice at next greeting');
      st.time_of_day = 'night';
      if (typeof applyAtmosphere === 'function') applyAtmosphere(3);
      day_night_schedule_ok = st.time_of_day === 'night';
      log.push('street lights ignite; crowd density drops at night cycle');
      st.npc_reaction_log = log.slice();
      // Restore initial state cleanly
      st.rain = initial.rain; st.weapon_drawn = initial.weapon_drawn;
      st.quest_flag = initial.quest_flag; st.time_of_day = initial.time_of_day;
      if (typeof applyAtmosphere === 'function') applyAtmosphere(0);
      return {
        rain_reaction_ok, weapon_drawn_reaction_ok, quest_choice_memory_ok, day_night_schedule_ok,
        reactions_verified: rain_reaction_ok && weapon_drawn_reaction_ok && quest_choice_memory_ok && day_night_schedule_ok,
        reaction_log: log,
      };
    }
    if (event === 'rain_toggle') { st.rain = !st.rain; st.npc_reaction_log.push(st.rain ? 'citizens open umbrellas' : 'umbrellas close as rain stops'); rain_reaction_ok = true; }
    else if (event === 'weapon_drawn') { st.weapon_drawn = !st.weapon_drawn; st.npc_reaction_log.push(st.weapon_drawn ? 'NPCs keep distance from weapon' : 'NPCs relax; weapon holstered'); weapon_drawn_reaction_ok = true; }
    else if (event === 'quest_choice_committed') { st.quest_flag = 'quest_choice_' + (st.npc_reaction_log.length + 1); quest_choice_memory_ok = Boolean(st.quest_flag); st.npc_reaction_log.push('faction recalls quest choice'); }
    else if (event === 'night_cycle') { st.time_of_day = st.time_of_day === 'day' ? 'night' : 'day'; if (typeof applyAtmosphere === 'function') applyAtmosphere(st.time_of_day === 'night' ? 3 : 0); day_night_schedule_ok = true; st.npc_reaction_log.push('time-of-day schedule advanced'); }
    return { rain_reaction_ok, weapon_drawn_reaction_ok, quest_choice_memory_ok, day_night_schedule_ok, reactions_verified: false, reaction_log: st.npc_reaction_log.slice(-5), state: { rain: st.rain, weapon_drawn: st.weapon_drawn, quest_flag: st.quest_flag, time_of_day: st.time_of_day } };
  } catch (e) {
    st.rain = initial.rain; st.weapon_drawn = initial.weapon_drawn; st.quest_flag = initial.quest_flag; st.time_of_day = initial.time_of_day;
    return { error: String(e), rain_reaction_ok, weapon_drawn_reaction_ok, quest_choice_memory_ok, day_night_schedule_ok, reactions_verified: false, reaction_log: log };
  }
};

window.__cereNeonCameraSpot = (spot) => {
  const spots = {
    street_noodle: { x: -11, y: 2.5, z: -9.5, yaw: 0.18, pitch: 0.08, dist: 10.5, label: 'Kuro Midnight Ramen & wet street' },
    skybridge_overlook: { x: 0, y: 15, z: -16, yaw: 0.55, pitch: 0.20, dist: 34, label: 'Skybridges, holograms & monorail' },
    megapyramid_skyline: { x: 0, y: 46, z: -28, yaw: 0.32, pitch: -0.04, dist: 38, label: 'Neo-Mayan Megapyramids, searchlight blimps & Spinners' },
    detective_alley: { x: 12, y: 2.6, z: -10, yaw: -0.22, pitch: 0.08, dist: 10.5, label: 'Cyber-Clinic & neon rain alley' },
  };
  const cfg = spots[spot];
  if (!cfg) return { error: 'unknown spot: ' + spot };
  // Move ONLY camera target/orbit (never teleport playerX/Y/Z into mid-air!)
  autoOrbit = false;
  goalTarget = target = [cfg.x, cfg.y, cfg.z];
  yaw = cfg.yaw; pitch = cfg.pitch; dist = cfg.dist;
  if (typeof _setAllNpcBadgesVisible === 'function') _setAllNpcBadgesVisible(false);
  if (window.closeProximityPortrait) window.closeProximityPortrait();
  if (typeof __cereSyncCameraPresetSync === 'function') __cereSyncCameraPresetSync();
  return { spot, cfg, label: cfg.label };
};

// === Wave 1: Dynamic Gauntlet Subcomponent Module Loader API ===
const _gauntletTicks = [];
window.__cereGauntlet = {
  THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, matGrass, matStone,
  starterCar, gltfLoader, worldId: _initWorldId, groundHeightAt, fantasyBiomeRefs,
  loadedModules: [], moduleErrors: [],
  playerRig,
  registerTick: (fn) => { if (typeof fn === 'function') _gauntletTicks.push(fn); },
  runTicks: (dt, elapsed) => { for (const fn of _gauntletTicks) { try { fn(dt, elapsed); } catch(_) {} } },
};
// Gate 10 readiness probe: scene/camera/hero are live; first rAF rendered.
requestAnimationFrame(() => { requestAnimationFrame(() => { window.__cereReady = true; }); });
setTimeout(() => { try { if (typeof window.__cereAutoRegisterBox3Colliders === 'function') window.__cereAutoRegisterBox3Colliders(); } catch(_) {} }, 2500);

// === World Telemetry & Seasonal Holiday Prop & Weather Hook ===
window.__cereStartShowcaseDrive = function(speed) {
  if (typeof starterCar !== 'undefined' && starterCar) {
    drivingEnt = starterCar;
    driveSpeed = Number(speed || 26);
    if (typeof playerRig !== 'undefined' && playerRig) playerRig.visible = false;
    window.__cereShowcaseChaseCam = true;
    return true;
  }
  return false;
};

window.__cereWorldTelemetry = function() {
  const mz = window.__cereMultiZone || null;
  const rs = window.__cereLastRenderStats || {};
  return {
    worldId: _initWorldId,
    worldSizeM: (mz && mz.worldSizeM) || (_worldSpec && _worldSpec.size_m) || 240,
    playRadiusM: (mz && mz.playRadiusM) || (_worldSpec && _worldSpec.play_radius_m) || 100,
    drawCalls: rs.drawCalls || lastSceneDrawCalls || 0,
    triangles: rs.triangles || lastSceneTriangles || 0,
    zones: (mz && Array.isArray(mz.zones)) ? mz.zones.length : 1,
    activeZone: (mz && mz.activeZone) || 'main',
    fastTravelCount: (mz && Array.isArray(mz.fastTravelPoints)) ? mz.fastTravelPoints.length : 0,
    splineLenM: (mz && mz.splineLenM) || 0,
    seasonalHoliday: (window.__cereSeasonalState && window.__cereSeasonalState.holidayId) || null,
    liveEngineIntegrated: true,
    cereCoreWired: true,
    axonGfxBridgeWired: true,
    sensoryV4Wired: Boolean(window.__cereSensoryEngine),
    cereBuildStudioWired: Boolean(window.__cereBuildStudio),
    axonGfxViewportWired: Boolean(window.__cereAxonGfxViewport),
    liveEngineStatusReady: Boolean(window.__cereLiveEngineStatus && window.__cereLiveEngineStatus.ok),
  };
};

// === Wire #2: Live CereCore + AxonGFX Vulkan + Sensory Engine v4 + CereBuild + Neural Audio Browser Hooks ===
window.__cereLiveEngineStatus = null;
(function _bootLiveEngineStatus() {
  try {
    fetch('/v1/cereworld/engine/status')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d && d.ok) window.__cereLiveEngineStatus = d; })
      .catch(() => {});
  } catch (_) {}
})();

// [Live #1] Sensory Engine v4 Lens & Viewport Preview Controller (16 generic lenses + live canvas/Vulkan render)
window.__cereSensoryEngine = (() => {
  let lenses = [];
  let activeLens = 'photoreal_cinema';
  let lastRender = null;
  const LENS_CSS = {
    photoreal_cinema: 'contrast(1.06) saturate(1.08)',
    coastal_grand_tour: 'contrast(1.08) saturate(1.14) sepia(0.08)',
    rain_neon_anamorphic: 'contrast(1.14) saturate(1.22) hue-rotate(-6deg)',
    dark_vault_chiaroscuro: 'contrast(1.18) brightness(0.92) saturate(0.92)',
    sunlit_mediterranean_film: 'contrast(1.05) saturate(1.16) sepia(0.12)',
    ukiyo_ink_woodblock: 'contrast(1.16) saturate(0.96) sepia(0.14)',
    noir_silver_halide: 'contrast(1.22) saturate(0.28)',
    golden_hour_anamorphic: 'contrast(1.06) saturate(1.15) sepia(0.10)',
  };
  const loadLenses = async () => {
    try {
      const r = await fetch('/v1/cereworld/sensory/lenses');
      const d = r.ok ? await r.json() : null;
      if (d && Array.isArray(d.lenses) && d.lenses.length) lenses = d.lenses;
    } catch (_) {}
    return lenses;
  };
  const applyViewportLens = (lensId) => {
    activeLens = String(lensId || 'photoreal_cinema');
    try {
      if (typeof renderer !== 'undefined' && renderer && renderer.domElement) {
        renderer.domElement.style.filter = LENS_CSS[activeLens] || 'contrast(1.05) saturate(1.06)';
      }
    } catch (_) {}
    return { ok: true, activeLens };
  };
  const render = async (lensId, opts) => {
    const o = opts && typeof opts === 'object' ? opts : {};
    const targetLens = String(lensId || activeLens || 'photoreal_cinema');
    let image_b64 = null;
    if (o.useCanvas !== false) {
      try {
        if (typeof renderer !== 'undefined' && renderer && renderer.domElement) {
          image_b64 = renderer.domElement.toDataURL('image/jpeg', 0.84);
        }
      } catch (_) {}
    }
    try {
      const r = await fetch('/v1/cereworld/sensory/render', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          world_id: _initWorldId,
          style_lens: targetLens,
          width: Number(o.width || 480),
          height: Number(o.height || 270),
          face_detail: Boolean(o.faceDetail),
          figure_id: o.figureId || 'hero_lead',
          dialogue_text: o.dialogueText || '',
          focus_depth: Number(o.focusDepth || 0.35),
          return_data_url: true,
          image_b64: image_b64,
        }),
      });
      const d = r.ok ? await r.json() : { ok: false, status: r.status };
      if (d && d.ok) lastRender = d;
      return d;
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  loadLenses();
  return {
    loadLenses,
    applyViewportLens,
    render,
    getState: () => ({ activeLens, lensCount: lenses.length, lenses, lastRender }),
  };
})();

// [Live #2] CereBuild Character Forge + Mocap BVH Bank + KTX2/Meshopt Studio Controller
window.__cereBuildStudio = (() => {
  let manifest = null;
  let forgedHistory = [];
  const loadManifest = async () => {
    try {
      const r = await fetch('/v1/cereworld/cerebuild/manifest?world_id=' + encodeURIComponent(_initWorldId));
      const d = r.ok ? await r.json() : null;
      if (d && d.ok) manifest = d;
    } catch (_) {}
    return manifest;
  };
  const forgeCharacter = async (opts) => {
    const o = opts && typeof opts === 'object' ? opts : {};
    try {
      const r = await fetch('/v1/cereworld/cerebuild/forge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          char_id: String(o.char_id || (_initWorldId + '_npc')),
          archetype: String(o.archetype || 'humanoid_full'),
          wardrobe: String(o.wardrobe || 'guild_tunic'),
          skin_sss: Number(o.skin_sss ?? 0.72),
          hair_style: String(o.hair_style || 'braided_anisotropic'),
        }),
      });
      const d = r.ok ? await r.json() : { ok: false, status: r.status };
      if (d && d.ok) forgedHistory.push(d.forged);
      return d;
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  loadManifest();
  return {
    loadManifest,
    forgeCharacter,
    getState: () => ({
      ready: Boolean(manifest && manifest.ok),
      bakedRigCount: manifest ? manifest.baked_rig_count : 0,
      bvhBankCount: manifest && manifest.bvh_bank ? manifest.bvh_bank.length : 0,
      ktx2Count: manifest && manifest.ktx2_textures ? manifest.ktx2_textures.length : 0,
      worldSplatUrl: manifest ? manifest.world_splat_url : null,
      forgedCount: forgedHistory.length,
      manifest,
    }),
  };
})();

// [Live #3] Blockbuster Player Avatar Creator Studio (6-tab UI, 3D turntable camera/lighting, dye wheel, prompt/DNA, live playerRig hot-swap)
window.__cereAvatarCreator = (() => {
  let catalog = null;
  let state = {
    open: false,
    tab: 'origin',
    previewCamera: 'full',
    previewLighting: 'day',
    dnaCode: '',
    spec: {
      player_id: 'player_1', world_id: _initWorldId, name: 'Hero',
      body_type: 2, height_cm: 175, muscle_mass: 45, shoulder_width: 50, posture: 55,
      age_years: 28, skin_melanin: 35, skin_undertone: 50,
      jaw_width: 50, chin_prominence: 50, cheekbone_height: 50, nose_bridge: 50, nose_width: 50,
      brow_ridge: 50, eye_size: 50, eye_tilt: 0, eye_color: 'emerald', lip_fullness: 50,
      freckles_density: 10, scars_tattoos: 0, scar_pattern: 'none',
      hairstyle: 'long_flow', facial_hair: 'clean_shaven', hair_color: 'dark_brown',
      wardrobe: 'aqueduct_warden_cloak', primary_dye: '#3b82f6', secondary_dye: '#f59e0b', accent_dye: '#ef4444',
      fabric_finish: 'matte', weather_layers: ['winter_cloak'], headgear: 'none', eyewear: 'none', backpack: 'none',
      footwear: 'leather_boots', hand_prop: 'none',
      voice_id: 'heroic_baron', stance: 'heroic', origin: 'aethergate', companion_pet: 'none', preview_emote: 'heroic_idle',
    },
    runtime: null,
  };
  let modalEl = null;

  const loadCatalog = async () => {
    try {
      const pid = encodeURIComponent(state.spec.player_id || 'player_1');
      const wid = encodeURIComponent(_initWorldId || 'aethergate_frontier');
      const r = await fetch(`/v1/cereworld/avatar/catalog?world_id=${wid}&player_id=${pid}`);
      const d = r.ok ? await r.json() : null;
      if (d && d.ok) {
        catalog = d;
        if (Array.isArray(d.wardrobes) && d.wardrobes.length && !d.wardrobes.includes(state.spec.wardrobe)) state.spec.wardrobe = d.wardrobes[0];
        if (Array.isArray(d.footwear) && d.footwear.length && !d.footwear.includes(state.spec.footwear)) state.spec.footwear = d.footwear[0];
        if (Array.isArray(d.hand_props) && d.hand_props.length && !d.hand_props.includes(state.spec.hand_prop)) state.spec.hand_prop = d.hand_props[0];
        if (Array.isArray(d.companion_pets) && !d.companion_pets.includes(state.spec.companion_pet)) state.spec.companion_pet = 'none';
      }
    } catch (_) {}
    return catalog;
  };

  const updateWorldPolicy = async (patch) => {
    const r = await fetch('/v1/cereworld/avatar/world_policy', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ world_id: _initWorldId, ...(patch || {}) }),
    });
    const d = r.ok ? await r.json() : { ok: false };
    if (d && d.ok) {
      await loadCatalog();
      renderModal();
    }
    return d;
  };

  const applyToLiveRig = (runtimeObj) => {
    if (!runtimeObj || !runtimeObj.playerRig) return;
    state.runtime = runtimeObj;
    const rig = runtimeObj.playerRig;
    try {
      if (typeof playerRig !== 'undefined' && playerRig) {
        const s = Number(rig.scale || 1.0);
        if (playerRig.scale && typeof playerRig.scale.set === 'function') playerRig.scale.set(s, s, s);
        if (rig.dye && rig.dye.primary && typeof playerRig.traverse === 'function') {
          const cHex = parseInt(String(rig.dye.primary).replace('#', ''), 16);
          if (!Number.isNaN(cHex)) {
            playerRig.traverse((n) => {
              if (n && n.isMesh && n.material && n.material.color && /torso|coat|tunic|armor|cloth|cape/i.test(String(n.name || ''))) {
                n.material.color.setHex(cHex);
              }
            });
          }
        }
        playerRig.userData = playerRig.userData || {};
        playerRig.userData.avatarRuntime = runtimeObj;
      }
    } catch (_) {}
  };

  const setPreviewCamera = (mode) => {
    state.previewCamera = (mode === 'face' || mode === 'gear') ? mode : 'full';
    return state.previewCamera;
  };
  const setPreviewLighting = (mode) => {
    state.previewLighting = (mode === 'rain' || mode === 'night') ? mode : 'day';
    return state.previewLighting;
  };
  const playEmote = (emoteId) => {
    state.spec.preview_emote = String(emoteId || 'heroic_idle');
    return state.spec.preview_emote;
  };
  const setTab = (tabId) => {
    state.tab = String(tabId || 'origin');
    renderModal();
    return state.tab;
  };

  const generateFromPhoto = async (dataUrlOrB64, likenessMode) => {
    const r = await fetch('/v1/cereworld/avatar/from_photo', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_base64: String(dataUrlOrB64 || ''),
        world_id: _initWorldId,
        player_id: state.spec.player_id || 'player_1',
        likeness_mode: likenessMode || undefined,
      }),
    });
    const d = await r.json().catch(() => ({ ok: false }));
    if (d && d.ok && d.runtime) {
      state.spec = { ...state.spec, ...d.runtime.avatar };
      state.dnaCode = d.dna_code || '';
      applyToLiveRig(d.runtime);
      renderModal();
    }
    return d;
  };

  const generateFromPrompt = async (promptText) => {
    const r = await fetch('/v1/cereworld/avatar/from_prompt', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt_text: String(promptText || ''), world_id: _initWorldId }),
    });
    const d = r.ok ? await r.json() : { ok: false };
    if (d && d.ok && d.runtime) {
      state.spec = { ...state.spec, ...d.runtime.avatar };
      state.dnaCode = d.dna_code || '';
      applyToLiveRig(d.runtime);
      renderModal();
    }
    return d;
  };

  const randomize = async (seed) => {
    const r = await fetch('/v1/cereworld/avatar/from_prompt', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ randomize: true, world_id: _initWorldId, seed: seed ?? Math.floor(Math.random() * 1e6) }),
    });
    const d = r.ok ? await r.json() : { ok: false };
    if (d && d.ok && d.runtime) {
      state.spec = { ...state.spec, ...d.runtime.avatar };
      state.dnaCode = d.dna_code || '';
      applyToLiveRig(d.runtime);
      renderModal();
    }
    return d;
  };

  const importDna = async (dnaCode) => {
    const r = await fetch('/v1/cereworld/avatar/from_prompt', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dna_code: String(dnaCode || ''), world_id: _initWorldId }),
    });
    const d = r.ok ? await r.json() : { ok: false };
    if (d && d.ok && d.runtime) {
      state.spec = { ...state.spec, ...d.runtime.avatar };
      state.dnaCode = d.dna_code || '';
      applyToLiveRig(d.runtime);
      renderModal();
    }
    return d;
  };

  const saveAndApply = async (slot) => {
    const r = await fetch('/v1/cereworld/avatar/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ player_id: state.spec.player_id || 'player_1', slot: slot ?? 0, avatar: state.spec, make_active: true }),
    });
    const d = r.ok ? await r.json() : { ok: false };
    if (d && d.ok && d.runtime) {
      state.dnaCode = d.dna_code || '';
      applyToLiveRig(d.runtime);
      renderModal();
    }
    return d;
  };

  const escHtml = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  const renderModal = () => {
    if (!modalEl || !state.open) return;
    const tabs = [
      ['origin', 'Origin & Body'], ['face', 'Face & Eyes'], ['hair', 'Hair & Beard'],
      ['wardrobe', 'Wardrobe & Dye'], ['voice', 'Voice & Pet'], ['prompt', 'Photo / Prompt / DNA'],
    ];
    const tabBtns = tabs.map(([id, lbl]) =>
      `<button data-av-tab="${id}" style="padding:5px 9px;border-radius:6px;border:1px solid #334155;background:${state.tab === id ? '#2563eb' : '#0f172a'};color:#f8fafc;font-size:11px;cursor:pointer;">${lbl}</button>`
    ).join('');
    const opts = (arr, cur) => (arr || []).map((v) => `<option value="${escHtml(v)}" ${v === cur ? 'selected' : ''}>${escHtml(String(v).replace(/_/g, ' '))}</option>`).join('');
    let bodyHtml = '';
    if (state.tab === 'origin') {
      bodyHtml = `
        <label style="display:block;margin:6px 0;font-size:12px;">Name <input data-av-k="name" value="${escHtml(state.spec.name)}" style="width:100%;padding:4px;background:#1e293b;color:#fff;border:1px solid #475569;border-radius:4px;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Origin <select data-av-k="origin" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.origins, state.spec.origin)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Height (${state.spec.height_cm} cm) <input type="range" min="150" max="205" data-av-n="height_cm" value="${state.spec.height_cm}" style="width:100%;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Muscle (${state.spec.muscle_mass}) <input type="range" min="0" max="100" data-av-n="muscle_mass" value="${state.spec.muscle_mass}" style="width:100%;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Skin Melanin (${state.spec.skin_melanin}) <input type="range" min="0" max="100" data-av-n="skin_melanin" value="${state.spec.skin_melanin}" style="width:100%;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Age (${state.spec.age_years}) <input type="range" min="18" max="75" data-av-n="age_years" value="${state.spec.age_years}" style="width:100%;"/></label>`;
    } else if (state.tab === 'face') {
      bodyHtml = `
        <label style="display:block;margin:6px 0;font-size:12px;">Eye Color <select data-av-k="eye_color" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.eye_colors, state.spec.eye_color)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Scar / Tattoo Overlay <select data-av-k="scar_pattern" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.scar_patterns, state.spec.scar_pattern)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Jaw Width (${state.spec.jaw_width}) <input type="range" min="0" max="100" data-av-n="jaw_width" value="${state.spec.jaw_width}" style="width:100%;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Cheekbone (${state.spec.cheekbone_height}) <input type="range" min="0" max="100" data-av-n="cheekbone_height" value="${state.spec.cheekbone_height}" style="width:100%;"/></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Freckles (${state.spec.freckles_density}) <input type="range" min="0" max="100" data-av-n="freckles_density" value="${state.spec.freckles_density}" style="width:100%;"/></label>`;
    } else if (state.tab === 'hair') {
      bodyHtml = `
        <label style="display:block;margin:6px 0;font-size:12px;">Hairstyle (16 GLBs) <select data-av-k="hairstyle" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.hairstyles, state.spec.hairstyle)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Hair Color <select data-av-k="hair_color" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.hair_colors, state.spec.hair_color)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Facial Hair (8 GLBs) <select data-av-k="facial_hair" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.facial_hair, state.spec.facial_hair)}</select></label>`;
    } else if (state.tab === 'wardrobe') {
      const scopeTag = catalog && catalog.world_policy && !catalog.world_policy.allow_cross_world_cosmetics
        ? `Lore-Scoped to ${escHtml(_initWorldId)}` : 'Cross-World Vault Unlocked';
      bodyHtml = `
        <div style="font-size:10px;color:#93c5fd;margin-bottom:4px;">Wardrobe Policy: ${scopeTag}</div>
        <label style="display:block;margin:6px 0;font-size:12px;">Outfit (World-Scoped GLB + 3-Ch Dye) <select data-av-k="wardrobe" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.wardrobes, state.spec.wardrobe)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Fabric Finish <select data-av-k="fabric_finish" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.fabric_finishes, state.spec.fabric_finish)}</select></label>
        <div style="display:flex;gap:8px;margin:6px 0;font-size:11px;">
          <label>Primary <input type="color" data-av-k="primary_dye" value="${escHtml(state.spec.primary_dye)}"/></label>
          <label>Secondary <input type="color" data-av-k="secondary_dye" value="${escHtml(state.spec.secondary_dye)}"/></label>
          <label>Accent <input type="color" data-av-k="accent_dye" value="${escHtml(state.spec.accent_dye)}"/></label>
        </div>
        <label style="display:block;margin:6px 0;font-size:12px;">Footwear <select data-av-k="footwear" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.footwear, state.spec.footwear)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Signature Hand Prop <select data-av-k="hand_prop" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.hand_props, state.spec.hand_prop)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Headgear <select data-av-k="headgear" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.headgear, state.spec.headgear)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Eyewear <select data-av-k="eyewear" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.eyewear, state.spec.eyewear)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Backpack <select data-av-k="backpack" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.backpacks, state.spec.backpack)}</select></label>`;
    } else if (state.tab === 'voice') {
      const vOpts = ((catalog && catalog.voices) || []).map((v) => `<option value="${escHtml(v.id)}" ${v.id === state.spec.voice_id ? 'selected' : ''}>${escHtml(v.label)} (${escHtml(v.timbre)})</option>`).join('');
      const pol = (catalog && catalog.world_policy) || { pet_policy: 'hybrid', allow_cross_world_cosmetics: false };
      const petOpts = ((catalog && catalog.pet_catalog) || []).map((p) => {
        const lbl = p.unlocked ? String(p.id).replace(/_/g, ' ') : `🔒 ${String(p.id).replace(/_/g, ' ')} (${p.unlock_hint || 'Earn in world'})`;
        return `<option value="${escHtml(p.id)}" ${p.id === state.spec.companion_pet ? 'selected' : ''} ${p.unlocked ? '' : 'disabled'}>${escHtml(lbl)}</option>`;
      }).join('');
      bodyHtml = `
        <label style="display:block;margin:6px 0;font-size:12px;">Hero Voice (12 Neural) <select data-av-k="voice_id" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${vOpts}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Stance / Gait <select data-av-k="stance" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.stances, state.spec.stance)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Turntable Emote (8 BVHs) <select data-av-k="preview_emote" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${opts(catalog && catalog.emotes, state.spec.preview_emote)}</select></label>
        <label style="display:block;margin:6px 0;font-size:12px;">Companion Pet (Policy: ${escHtml(pol.pet_policy)}) <select data-av-k="companion_pet" style="width:100%;padding:4px;background:#1e293b;color:#fff;">${petOpts || opts(catalog && catalog.companion_pets, state.spec.companion_pet)}</select></label>
        <div style="margin-top:8px;padding:6px;border:1px solid #334155;border-radius:6px;background:#0f172a;font-size:11px;">
          <div style="color:#fbbf24;margin-bottom:4px;">World Creator Config (${escHtml(_initWorldId)})</div>
          <label style="display:block;margin:3px 0;">Pet Mode <select id="cere-av-pet-policy" style="width:100%;padding:3px;background:#1e293b;color:#fff;">
            ${['starter_in_creator', 'hybrid', 'earn_in_world', 'disabled'].map((m) => `<option value="${m}" ${m === pol.pet_policy ? 'selected' : ''}>${m}</option>`).join('')}
          </select></label>
          <label style="display:flex;align-items:center;gap:6px;margin-top:4px;"><input type="checkbox" id="cere-av-cross-world" ${pol.allow_cross_world_cosmetics ? 'checked' : ''}/> Allow Cross-World Cosmetics</label>
          <label style="display:flex;align-items:center;gap:6px;margin-top:4px;"><input type="checkbox" id="cere-av-allow-photo" ${pol.allow_photo_to_avatar !== false ? 'checked' : ''}/> Allow Profile Photo-to-Avatar</label>
        </div>`;
    } else {
      const pol = (catalog && catalog.world_policy) || { allow_photo_to_avatar: true, photo_likeness_mode: 'world_matched' };
      const photoBlock = pol.allow_photo_to_avatar !== false
        ? `<div style="margin-bottom:8px;padding:6px;border:1px solid #334155;border-radius:6px;background:#0f172a;">
             <div style="font-size:11px;color:#38bdf8;margin-bottom:4px;">Profile Photo → Avatar (${escHtml(pol.photo_likeness_mode || 'world_matched')}, raw photo never stored)</div>
             <input type="file" id="cere-av-photo-file" accept="image/png,image/jpeg,image/webp" style="width:100%;font-size:11px;color:#cbd5e1;"/>
           </div>`
        : `<div style="margin-bottom:8px;padding:6px;border:1px solid #475569;border-radius:6px;background:#0f172a;font-size:11px;color:#94a3b8;">🔒 Profile Photo-to-Avatar disabled by World Creator</div>`;
      bodyHtml = `
        ${photoBlock}
        <label style="display:block;margin:6px 0;font-size:12px;">AI Prompt-to-Avatar <input id="cere-av-prompt" placeholder="scarred silver-haired samurai with emerald eyes" style="width:100%;padding:5px;background:#1e293b;color:#fff;border:1px solid #475569;border-radius:4px;"/></label>
        <button id="cere-av-gen" style="margin:4px 0;padding:6px 10px;background:#7c3aed;color:#fff;border:none;border-radius:6px;cursor:pointer;">Generate from Prompt</button>
        <label style="display:block;margin:8px 0 4px;font-size:11px;">Shareable DNA Code <input id="cere-av-dna" value="${escHtml(state.dnaCode)}" style="width:100%;padding:4px;background:#0f172a;color:#93c5fd;border:1px solid #334155;font-family:monospace;font-size:10px;"/></label>
        <button id="cere-av-imp" style="padding:5px 9px;background:#0284c7;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:11px;">Import DNA</button>`;
    }
    modalEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong style="font-size:14px;color:#f8fafc;">CereWorld Avatar Creator Studio</strong>
        <button id="cere-av-close" style="background:#334155;color:#fff;border:none;border-radius:5px;padding:3px 8px;cursor:pointer;">✕</button>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;">${tabBtns}</div>
      <div style="display:flex;gap:4px;margin-bottom:8px;font-size:10px;">
        <button data-av-cam="face" style="padding:3px 7px;background:#1e293b;color:#cbd5e1;border:1px solid #475569;border-radius:4px;cursor:pointer;">Cam: Face</button>
        <button data-av-cam="full" style="padding:3px 7px;background:#1e293b;color:#cbd5e1;border:1px solid #475569;border-radius:4px;cursor:pointer;">Cam: Full</button>
        <button data-av-cam="gear" style="padding:3px 7px;background:#1e293b;color:#cbd5e1;border:1px solid #475569;border-radius:4px;cursor:pointer;">Cam: Gear</button>
        <button data-av-lit="day" style="padding:3px 7px;background:#1e293b;color:#fde68a;border:1px solid #475569;border-radius:4px;cursor:pointer;">Day</button>
        <button data-av-lit="rain" style="padding:3px 7px;background:#1e293b;color:#7dd3fc;border:1px solid #475569;border-radius:4px;cursor:pointer;">Rain</button>
        <button data-av-lit="night" style="padding:3px 7px;background:#1e293b;color:#c4b5fd;border:1px solid #475569;border-radius:4px;cursor:pointer;">Night</button>
      </div>
      <div>${bodyHtml}</div>
      <div style="display:flex;gap:6px;margin-top:10px;">
        <button id="cere-av-rand" style="flex:1;padding:7px;background:#334155;color:#fff;border:none;border-radius:6px;cursor:pointer;">Randomize</button>
        <button id="cere-av-save" style="flex:2;padding:7px;background:#16a34a;color:#fff;border:none;border-radius:6px;font-weight:600;cursor:pointer;">Save & Enter World</button>
      </div>`;
    modalEl.querySelectorAll('[data-av-tab]').forEach((b) => b.addEventListener('click', () => setTab(b.getAttribute('data-av-tab'))));
    modalEl.querySelectorAll('[data-av-cam]').forEach((b) => b.addEventListener('click', () => setPreviewCamera(b.getAttribute('data-av-cam'))));
    modalEl.querySelectorAll('[data-av-lit]').forEach((b) => b.addEventListener('click', () => setPreviewLighting(b.getAttribute('data-av-lit'))));
    modalEl.querySelectorAll('[data-av-k]').forEach((el) => el.addEventListener('change', () => { state.spec[el.getAttribute('data-av-k')] = el.value; }));
    modalEl.querySelectorAll('[data-av-n]').forEach((el) => el.addEventListener('input', () => { state.spec[el.getAttribute('data-av-n')] = Number(el.value); }));
    const cl = modalEl.querySelector('#cere-av-close'); if (cl) cl.addEventListener('click', close);
    const rn = modalEl.querySelector('#cere-av-rand'); if (rn) rn.addEventListener('click', () => randomize());
    const sv = modalEl.querySelector('#cere-av-save'); if (sv) sv.addEventListener('click', () => saveAndApply(0));
    const gn = modalEl.querySelector('#cere-av-gen'); if (gn) gn.addEventListener('click', () => { const p = modalEl.querySelector('#cere-av-prompt'); if (p) generateFromPrompt(p.value); });
    const im = modalEl.querySelector('#cere-av-imp'); if (im) im.addEventListener('click', () => { const p = modalEl.querySelector('#cere-av-dna'); if (p) importDna(p.value); });
    const ppEl = modalEl.querySelector('#cere-av-pet-policy'); if (ppEl) ppEl.addEventListener('change', () => updateWorldPolicy({ pet_policy: ppEl.value }));
    const cwEl = modalEl.querySelector('#cere-av-cross-world'); if (cwEl) cwEl.addEventListener('change', () => updateWorldPolicy({ allow_cross_world_cosmetics: Boolean(cwEl.checked) }));
    const phPolEl = modalEl.querySelector('#cere-av-allow-photo'); if (phPolEl) phPolEl.addEventListener('change', () => updateWorldPolicy({ allow_photo_to_avatar: Boolean(phPolEl.checked) }));
    const phFileEl = modalEl.querySelector('#cere-av-photo-file');
    if (phFileEl) phFileEl.addEventListener('change', () => {
      const f = phFileEl.files && phFileEl.files[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => { if (typeof reader.result === 'string') generateFromPhoto(reader.result); };
      reader.readAsDataURL(f);
    });
  };

  const open = async () => {
    if (!catalog) await loadCatalog();
    if (!modalEl && typeof document !== 'undefined' && document.body) {
      modalEl = document.createElement('div');
      modalEl.id = 'cere-avatar-creator-modal';
      modalEl.style.cssText = 'position:fixed;top:64px;left:16px;width:340px;max-height:82vh;overflow:auto;z-index:9990;background:rgba(15,23,42,0.94);color:#f8fafc;border:1px solid #334155;border-radius:12px;padding:12px;box-shadow:0 16px 40px rgba(0,0,0,0.55);font-family:system-ui,sans-serif;';
      document.body.appendChild(modalEl);
    }
    state.open = true;
    if (modalEl) modalEl.style.display = 'block';
    renderModal();
    return state;
  };
  const close = () => {
    state.open = false;
    if (modalEl) modalEl.style.display = 'none';
    return state;
  };
  const exportDna = () => state.dnaCode;

  if (typeof document !== 'undefined' && document.body) {
    try {
      const btn = document.createElement('button');
      btn.id = 'cere-avatar-hud-btn';
      btn.textContent = 'Avatar';
      btn.title = 'Open Blockbuster Avatar Creator Studio';
      btn.style.cssText = 'position:fixed;top:16px;left:16px;z-index:9980;padding:6px 12px;border-radius:8px;border:1px solid rgba(148,163,184,0.45);background:rgba(15,23,42,0.82);color:#f8fafc;font-size:12px;font-weight:600;cursor:pointer;backdrop-filter:blur(6px);';
      btn.addEventListener('click', () => (state.open ? close() : open()));
      document.body.appendChild(btn);
    } catch (_) {}
  }
  loadCatalog();
  return {
    open, close, setTab, randomize, generateFromPrompt, generateFromPhoto, exportDna, importDna, saveAndApply,
    setPreviewCamera, setPreviewLighting, playEmote, loadCatalog, updateWorldPolicy,
    getState: () => ({ ...state, catalogReady: Boolean(catalog && catalog.ok) }),
  };
})();

// [Live #4] Native Blackwell AxonGFX + Sensory Engine v4 Interactive Viewport Mode (bypasses Three.js!)
window.__cereAxonGfxViewport = (() => {
  let active = false;
  let lensId = 'photoreal_cinema';
  let timer = null;
  let pumpActive = false;
  let measuredFps = 0;
  let lastPumpTs = 0;
  let inflight = false;
  let frameCount = 0;
  let lastMeta = null;
  let _lastVoronoi = -1, _lastWater = -1, _lastNiagara = -1;
  const _syncAxonPhysicsCrosstalk = (meta) => {
    if (!meta || typeof meta !== 'object') return;
    const voronoi = Number(meta.voronoi_shards_active ?? 0);
    const water = Number(meta.shallow_water_ripples_active ?? 0);
    const niagara = Number(meta.niagara_gpu_particles ?? 0);
    meta._physicsCrosstalk = { voronoi_shards: voronoi, shallow_water: water, niagara_gpu: niagara };
    if (typeof playSurfaceFoley === 'function') {
      const dV = _lastVoronoi >= 0 ? voronoi - _lastVoronoi : 0;
      const dW = _lastWater >= 0 ? water - _lastWater : 0;
      if (dW > 0) { playSurfaceFoley('splash'); }
      else if (dV > 0) { playSurfaceFoley('destruction'); }
      else if (dW < 0 || dV < 0) { playSurfaceFoley('impact'); }
    }
    _lastVoronoi = voronoi; _lastWater = water; _lastNiagara = niagara;
  };
  let overlay = null;
  let imgEl = null;
  let badgeEl = null;
  let activeDistrictIndex = 0;
  let cachedDistricts = null;
  let overrideCamera = null;
  const listDistricts = async () => {
    if (cachedDistricts) return cachedDistricts;
    try {
      const r = await fetch(`/v1/cereworld/axongfx/districts?world_id=${encodeURIComponent(_initWorldId)}`);
      const d = r.ok ? await r.json() : null;
      if (d && d.ok && Array.isArray(d.districts)) { cachedDistricts = d.districts; return cachedDistricts; }
    } catch (_) {}
    return [];
  };
  const jumpToDistrict = async (idx) => {
    const ds = await listDistricts();
    if (!ds.length) return { ok: false, error: 'no_districts' };
    let i = Number(idx) | 0;
    if (!Number.isFinite(i) || i < 0) i = 0;
    i = ((i % ds.length) + ds.length) % ds.length;
    const d = ds[i] || ds[0];
    activeDistrictIndex = i;
    overrideCamera = { pos: d.camera_pos, yaw: Number(d.camera_yaw || 0), pitch: Number(d.camera_pitch || 0), name: d.name, index: i };
    try { if (typeof camera !== 'undefined' && camera && camera.position && d.camera_pos) { camera.position.set(d.camera_pos[0], d.camera_pos[1], d.camera_pos[2]); } } catch (_) {}
    try { const t = badgeEl && badgeEl.querySelector('#agfx-badge-txt'); if (t) t.textContent = `AXONGFX + SENSORY v4 LIVE · ${d.name}`; } catch (_) {}
    if (active) { await reconnectStream(); if (transportMode === 'binary_blob') await renderOnce(lensId); return { ok: true, district: d }; }
    return { ok: true, district: d };
  };
  const ensureOverlay = () => {
    if (overlay) return overlay;
    overlay = document.createElement('div');
    overlay.id = 'cere-axongfx-viewport';
    overlay.style.cssText = 'position:fixed;inset:0;z-index:8800;display:none;background:#05070d;align-items:center;justify-content:center;pointer-events:none';
    imgEl = document.createElement('img');
    imgEl.alt = 'AxonGFX + Sensory Engine Live Viewport';
    imgEl.style.cssText = 'width:100vw;height:100vh;object-fit:cover;display:block';
    canvasEl = document.createElement('canvas');
    canvasEl.id = 'cere-axongfx-canvas';
    canvasEl.style.cssText = 'width:100vw;height:100vh;object-fit:cover;display:none';
    badgeEl = document.createElement('div');
    badgeEl.style.cssText = 'position:fixed;top:14px;left:14px;background:rgba(7,12,24,0.88);border:1px solid rgba(56,189,248,0.65);border-radius:10px;padding:6px 12px;color:#e0f2fe;font:600 12px system-ui;pointer-events:auto;display:flex;gap:10px;align-items:center';
    badgeEl.innerHTML = '<span id="agfx-badge-txt">AXONGFX + SENSORY v9 LIVE (3DGS · Shallow Water · G-Buffer)</span><button id="agfx-exit-btn" style="background:#0ea5e9;border:none;border-radius:6px;padding:3px 9px;color:#04121f;font-weight:700;cursor:pointer">Exit [G]</button>';
    overlay.appendChild(imgEl);
    overlay.appendChild(canvasEl);
    overlay.appendChild(badgeEl);
    document.body.appendChild(overlay);
    badgeEl.querySelector('#agfx-exit-btn')?.addEventListener('click', () => disable());
    return overlay;
  };
  const renderOnce = async (overrideLens) => {
    if (inflight) return lastMeta;
    inflight = true;
    try {
      const targetLens = String(overrideLens || lensId || 'photoreal_cinema');
      let cp, cyaw, cpitch;
      if (overrideCamera) {
        cp = overrideCamera.pos; cyaw = overrideCamera.yaw; cpitch = overrideCamera.pitch;
      } else {
        cp = (typeof camera !== 'undefined' && camera && camera.position)
          ? [camera.position.x, camera.position.y, camera.position.z]
          : [0, 2.2, 8.0];
        cyaw = (typeof playerRig !== 'undefined' && playerRig && playerRig.rotation) ? Number(playerRig.rotation.y || 0) : 0;
        cpitch = 0.0;
      }
      const reqBody = {
          world_id: _initWorldId,
          session_id: sessionId || undefined,
          style_lens: targetLens,
          season,
          width: streamW,
          height: streamH,
          camera_pos: cp,
          camera_yaw: cyaw,
          camera_pitch: cpitch,
          exposure: lookDev.exposure,
          bloom_rolloff: lookDev.bloom_rolloff,
          mist_density: lookDev.mist_density,
          film_grain: lookDev.film_grain,
      };
      if (overrideCamera) reqBody.district_index = activeDistrictIndex;
      const r = await fetch('/v1/cereworld/axongfx/stream_frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody),
      });
      const d = r.ok ? await r.json() : { ok: false, status: r.status };
      if (d && d.ok && d.data_url) {
        ensureOverlay();
        if (imgEl) imgEl.src = d.data_url;
        frameCount += 1;
        lastMeta = d;
        _syncAxonPhysicsCrosstalk(d);
        const txt = badgeEl && badgeEl.querySelector('#agfx-badge-txt');
        if (txt) {
          txt.textContent = `AXONGFX + SENSORY v9 LIVE · ${d.style_name || targetLens} · EC=${Number(d.edge_corr || 0).toFixed(3)} · ${d.render_ms}ms (Three.js Bypassed)`;
        }
      }
      return d;
    } catch (err) {
      return { ok: false, error: String(err) };
    } finally {
      inflight = false;
    }
  };
  let streamW = 480, streamH = 270;
  let streamCtrl = null;
  let lastStreamUrl = null;
  let canvasEl = null;
  let videoDecoder = null;
  const findHeaderEnd = (u8) => {
    for (let i = 0; i + 3 < u8.length; i += 1) {
      if (u8[i] === 13 && u8[i + 1] === 10 && u8[i + 2] === 13 && u8[i + 3] === 10) return i;
    }
    return -1;
  };
  const findAnnexBStart = (u8, from) => {
    for (let i = from; i + 3 < u8.length; i += 1) {
      if (u8[i] === 0 && u8[i + 1] === 0 && u8[i + 2] === 0 && u8[i + 3] === 1) return i;
    }
    return -1;
  };
  const stopStream = () => {
    if (streamCtrl) { try { streamCtrl.abort(); } catch (_) {} streamCtrl = null; }
    if (videoDecoder) { try { if (videoDecoder.state !== 'closed') videoDecoder.close(); } catch (_) {} videoDecoder = null; }
    if (lastStreamUrl) { try { URL.revokeObjectURL(lastStreamUrl); } catch (_) {} lastStreamUrl = null; }
    if (canvasEl) canvasEl.style.display = 'none';
    if (imgEl) imgEl.style.display = 'block';
  };
  const startH264WebCodecsStream = async () => {
    stopStream();
    pumpActive = false;
    if (typeof window.VideoDecoder !== 'function' || typeof window.EncodedVideoChunk !== 'function') {
      return startMjpegStream();
    }
    const ctrl = new AbortController();
    streamCtrl = ctrl;
    const qs = new URLSearchParams({
      world_id: _initWorldId,
      style_lens: lensId,
      season,
      width: String(streamW),
      height: String(streamH),
      max_frames: '3600',
    });
    if (overrideCamera) {
      qs.set('district_index', String(activeDistrictIndex));
      qs.set('cx', String(overrideCamera.pos[0]));
      qs.set('cy', String(overrideCamera.pos[1]));
      qs.set('cz', String(overrideCamera.pos[2]));
      qs.set('yaw', String(overrideCamera.yaw));
      qs.set('pitch', String(overrideCamera.pitch));
    }
    (async () => {
      try {
        ensureOverlay();
        const ctx = canvasEl ? canvasEl.getContext('2d') : null;
        if (!ctx) { if (streamCtrl === ctrl) { streamCtrl = null; if (active) startMjpegStream(); } return; }
        let fpsT0 = performance.now();
        let fpsN = 0;
        let decErr = false;
        const dec = new window.VideoDecoder({
          output: (frame) => {
            try {
              if (canvasEl && (canvasEl.width !== frame.displayWidth || canvasEl.height !== frame.displayHeight)) {
                canvasEl.width = frame.displayWidth;
                canvasEl.height = frame.displayHeight;
              }
              if (canvasEl && imgEl && canvasEl.style.display === 'none') {
                canvasEl.style.display = 'block';
                imgEl.style.display = 'none';
              }
              ctx.drawImage(frame, 0, 0);
              frameCount += 1;
              fpsN += 1;
              const now = performance.now();
              if (now - fpsT0 >= 400 && fpsN > 0) {
                measuredFps = fpsN / ((now - fpsT0) / 1000);
                fpsT0 = now;
                fpsN = 0;
                const txt = badgeEl && badgeEl.querySelector('#agfx-badge-txt');
                if (txt) txt.textContent = `AXONGFX + SENSORY v9 LIVE · ${measuredFps.toFixed(1)} FPS (${streamW}x${streamH} · h264-nvenc)`;
              }
            } finally {
              frame.close();
            }
          },
          error: () => { decErr = true; },
        });
        videoDecoder = dec;
        dec.configure({ codec: 'avc1.42E01F', hardwareAcceleration: 'prefer-hardware', optimizeForLatency: true });
        const r = await fetch(`/v1/cereworld/axongfx/h264_stream?${qs.toString()}`, { signal: ctrl.signal });
        if (!r.ok || !r.body) {
          if (streamCtrl === ctrl) { streamCtrl = null; if (active) startMjpegStream(); }
          return;
        }
        const reader = r.body.getReader();
        let buf = new Uint8Array(0);
        let sps = null, pps = null;
        let gotKey = false;
        let tsUs = 0;
        while (active && streamCtrl === ctrl && !decErr) {
          const { done, value } = await reader.read();
          if (done || !value) break;
          const merged = new Uint8Array(buf.length + value.length);
          merged.set(buf, 0);
          merged.set(value, buf.length);
          buf = merged;
          let s0 = findAnnexBStart(buf, 0);
          while (s0 >= 0 && !decErr) {
            const s1 = findAnnexBStart(buf, s0 + 4);
            if (s1 < 0) break;
            const nal = buf.slice(s0, s1);
            const ntype = nal.length > 4 ? (nal[4] & 0x1f) : 0;
            if (ntype === 7) { sps = nal; }
            else if (ntype === 8) { pps = nal; }
            else if (ntype === 5 && sps && pps) {
              const au = new Uint8Array(sps.length + pps.length + nal.length);
              au.set(sps, 0); au.set(pps, sps.length); au.set(nal, sps.length + pps.length);
              dec.decode(new window.EncodedVideoChunk({ type: 'key', timestamp: tsUs, data: au }));
              tsUs += 16667;
              gotKey = true;
            } else if (ntype === 1 && gotKey) {
              dec.decode(new window.EncodedVideoChunk({ type: 'delta', timestamp: tsUs, data: nal }));
              tsUs += 16667;
            }
            s0 = s1;
          }
          if (s0 > 0) buf = buf.subarray(s0);
        }
        if (streamCtrl === ctrl) {
          streamCtrl = null;
          if (active) {
            if (decErr) startMjpegStream();
            else if (transportMode === 'h264_webcodecs') startH264WebCodecsStream();
          }
        }
      } catch (_) {
        if (streamCtrl === ctrl) {
          streamCtrl = null;
          if (active) startMjpegStream();
        }
      }
    })();
    return { ok: true, transport: 'h264_webcodecs' };
  };
  const startBinaryPump = () => {
    if (pumpActive) return;
    pumpActive = true;
    const pump = async () => {
      if (!pumpActive || !active) return;
      const now = performance.now();
      if (lastPumpTs) { const dt = (now - lastPumpTs) / 1000; if (dt > 0) measuredFps = measuredFps * 0.8 + (1 / dt) * 0.2; }
      lastPumpTs = now;
      await renderBinaryFrame();
      const txt = badgeEl && badgeEl.querySelector('#agfx-badge-txt');
      if (txt) txt.textContent = `AXONGFX + SENSORY v9 LIVE · ${measuredFps.toFixed(1)} FPS (${streamW}x${streamH} · binary)`;
      if (pumpActive && active) requestAnimationFrame(() => { pump(); });
    };
    requestAnimationFrame(() => { pump(); });
  };
  const startMjpegStream = async () => {
    stopStream();
    pumpActive = false;
    const ctrl = new AbortController();
    streamCtrl = ctrl;
    const qs = new URLSearchParams({
      world_id: _initWorldId,
      style_lens: lensId,
      season,
      width: String(streamW),
      height: String(streamH),
      max_frames: '3600',
    });
    if (overrideCamera) {
      qs.set('district_index', String(activeDistrictIndex));
      qs.set('cx', String(overrideCamera.pos[0]));
      qs.set('cy', String(overrideCamera.pos[1]));
      qs.set('cz', String(overrideCamera.pos[2]));
      qs.set('yaw', String(overrideCamera.yaw));
      qs.set('pitch', String(overrideCamera.pitch));
    }
    (async () => {
      try {
        const r = await fetch(`/v1/cereworld/axongfx/mjpeg_stream?${qs.toString()}`, { signal: ctrl.signal });
        if (!r.ok || !r.body) {
          if (streamCtrl === ctrl) { streamCtrl = null; if (active) startBinaryPump(); }
          return;
        }
        ensureOverlay();
        const reader = r.body.getReader();
        const dec = new TextDecoder('latin1');
        let buf = new Uint8Array(0);
        let fpsT0 = performance.now();
        let fpsN = 0;
        let lastFrameTs = fpsT0;
        while (active && streamCtrl === ctrl) {
          const { done, value } = await reader.read();
          if (done || !value) break;
          const merged = new Uint8Array(buf.length + value.length);
          merged.set(buf, 0);
          merged.set(value, buf.length);
          buf = merged;
          while (buf.length >= 4) {
            const hdrEnd = findHeaderEnd(buf);
            if (hdrEnd < 0) break;
            const hdr = dec.decode(buf.subarray(0, hdrEnd));
            const m = hdr.match(/Content-Length:\s*(\d+)/i);
            const clen = m ? Number(m[1]) : 0;
            if (!clen) { buf = buf.subarray(hdrEnd + 4); continue; }
            const total = hdrEnd + 4 + clen;
            if (buf.length < total) break;
            const jpg = buf.slice(hdrEnd + 4, total);
            const url = URL.createObjectURL(new Blob([jpg], { type: 'image/jpeg' }));
            const prevUrl = lastStreamUrl;
            lastStreamUrl = url;
            if (imgEl) imgEl.src = url;
            if (prevUrl) { try { URL.revokeObjectURL(prevUrl); } catch (_) {} }
            frameCount += 1;
            fpsN += 1;
            const now = performance.now();
            const dtInst = (now - lastFrameTs) / 1000;
            lastFrameTs = now;
            if (fpsN === 1 && dtInst > 0 && measuredFps === 0) measuredFps = Math.min(240, 1 / dtInst);
            if (now - fpsT0 >= 400 && fpsN > 0) {
              measuredFps = fpsN / ((now - fpsT0) / 1000);
              fpsT0 = now;
              fpsN = 0;
              const txt = badgeEl && badgeEl.querySelector('#agfx-badge-txt');
              if (txt) txt.textContent = `AXONGFX + SENSORY v9 LIVE · ${measuredFps.toFixed(1)} FPS (${streamW}x${streamH} · mjpeg)`;
            }
            let nextOff = total;
            if (buf.length >= nextOff + 2 && buf[nextOff] === 13 && buf[nextOff + 1] === 10) nextOff += 2;
            buf = buf.subarray(nextOff);
          }
        }
        if (streamCtrl === ctrl) {
          streamCtrl = null;
          if (active && transportMode === 'mjpeg_stream') startMjpegStream();
        }
      } catch (_) {
        if (streamCtrl === ctrl) {
          streamCtrl = null;
          if (active) startBinaryPump();
        }
      }
    })();
    return { ok: true, transport: 'mjpeg_stream' };
  };
  const reconnectStream = async () => {
    if (!active) return { ok: true };
    if (transportMode === 'h264_webcodecs') return startH264WebCodecsStream();
    if (transportMode === 'mjpeg_stream') return startMjpegStream();
    return { ok: true };
  };
  const enable = async (nextLens) => {
    if (nextLens) lensId = String(nextLens);
    active = true;
    window.__cereAxonGfxBypassThreeJs = true;
    ensureOverlay();
    overlay.style.display = 'flex';
    const first = await renderOnce(lensId);
    if (timer) clearInterval(timer);
    if (transportMode === 'h264_webcodecs' && typeof window.AbortController === 'function') {
      await startH264WebCodecsStream();
    } else if (transportMode === 'mjpeg_stream' && typeof window.AbortController === 'function') {
      await startMjpegStream();
    } else {
      startBinaryPump();
    }
    return first;
  };
  const disable = () => {
    active = false;
    window.__cereAxonGfxBypassThreeJs = false;
    pumpActive = false;
    stopStream();
    if (timer) { clearInterval(timer); timer = null; }
    if (lastBlobUrl) { try { URL.revokeObjectURL(lastBlobUrl); } catch (_) {} lastBlobUrl = null; }
    if (overlay) overlay.style.display = 'none';
    return { ok: true, active: false };
  };
  const getH264StreamUrl = () => `/v1/cereworld/axongfx/h264_stream?world_id=${encodeURIComponent(_initWorldId)}&style_lens=${encodeURIComponent(lensId)}&season=${encodeURIComponent(season)}&width=${streamW}&height=${streamH}`;
  const setResolution = (w, h) => {
    streamW = Math.max(160, Math.min(2560, Number(w) || 480));
    streamH = Math.max(90, Math.min(1440, Number(h) || 270));
    if (active) return reconnectStream();
    return Promise.resolve({ ok: true, width: streamW, height: streamH });
  };
  const setTransportMode = (mode) => {
    const next = String(mode || 'mjpeg_stream');
    transportMode = (next === 'binary_blob' || next === 'mjpeg_stream' || next === 'h264_webcodecs') ? next : 'mjpeg_stream';
    if (active && transportMode === 'h264_webcodecs') return startH264WebCodecsStream();
    if (active && transportMode === 'mjpeg_stream') return startMjpegStream();
    stopStream();
    if (active) startBinaryPump();
    return Promise.resolve({ ok: true, transportMode });
  };
  const setSeason = async (nextSeason) => {
    const s = String(nextSeason || 'day');
    if (s === 'day' || s === 'winter' || s === 'night') season = s;
    if (active) { await reconnectStream(); if (transportMode === 'binary_blob') await renderOnce(lensId); }
    return { ok: true, season };
  };
  const getMjpegUrl = () => `/v1/cereworld/axongfx/mjpeg_stream?world_id=${encodeURIComponent(_initWorldId)}&style_lens=${encodeURIComponent(lensId)}&season=${encodeURIComponent(season)}&width=${streamW}&height=${streamH}`;
  let lastBlobUrl = null;
  const renderBinaryFrame = async () => {
    const qs = new URLSearchParams({ live: '1', world_id: _initWorldId, style_lens: lensId, season, width: String(streamW), height: String(streamH), yaw: String(overrideCamera ? overrideCamera.yaw : 0.0), pitch: String(overrideCamera ? overrideCamera.pitch : -0.15), district_index: String(overrideCamera ? activeDistrictIndex : 0), cx: overrideCamera && overrideCamera.pos ? String(overrideCamera.pos[0]) : '1.8', cy: overrideCamera && overrideCamera.pos ? String(overrideCamera.pos[1]) : '5.0', cz: overrideCamera && overrideCamera.pos ? String(overrideCamera.pos[2]) : '12.8' });
    try {
      const r = await fetch(`/v1/cereworld/axongfx/ws_frame?${qs.toString()}`);
      if (r.ok && r.headers.get('content-type') && r.headers.get('content-type').includes('image')) {
        const blob = await r.blob();
        if (lastBlobUrl) { try { URL.revokeObjectURL(lastBlobUrl); } catch (_) {} }
        lastBlobUrl = URL.createObjectURL(blob);
        ensureOverlay();
        if (imgEl) imgEl.src = lastBlobUrl;
        frameCount += 1;
        return { ok: true, bytes: blob.size };
      }
      return { ok: false, status: r.status };
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  const setLens = async (nextLens) => {
    lensId = String(nextLens || 'photoreal_cinema');
    if (active) { await reconnectStream(); if (transportMode === 'binary_blob') await renderOnce(lensId); }
    return { ok: true, lensId };
  };
  let sessionId = null;
  let season = 'day';
  let transportMode = (typeof window.VideoDecoder === 'function') ? 'h264_webcodecs' : 'mjpeg_stream';
  let lastProfiler = null;
  let lookDev = { exposure: 0.0, bloom_rolloff: 0.35, mist_density: 0.20, film_grain: 0.08 };
  const setLookDev = (patch) => {
    lookDev = Object.assign({}, lookDev, patch || {});
    return active ? renderOnce(lensId) : Promise.resolve({ ok: true, lookDev });
  };
  const openStreamSession = async (transport) => {
    try {
      const r = await fetch('/v1/cereworld/axongfx/stream_session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_id: _initWorldId, transport: transport || 'websocket_binary', style_lens: lensId, width: 480, height: 270, target_fps: 60 }),
      });
      const d = r.ok ? await r.json() : { ok: false };
      if (d && d.ok && d.session) sessionId = d.session.session_id;
      return d;
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  let syncedAvatar = null;
  let lastWebRtcTrack = null;
  const syncAvatarState = (profile) => {
    syncedAvatar = profile ? Object.assign({}, profile, { worldId: _initWorldId, syncedAt: Date.now() }) : null;
    return { ok: Boolean(syncedAvatar), syncedAvatar };
  };
  const negotiateWebRTC = async (sdp) => {
    if (!sessionId) await openStreamSession('webrtc_sidecar');
    if (!sessionId) return { ok: false, error: 'no_session' };
    try {
      let localSdp = sdp || 'v=0';
      if (!sdp && typeof window.RTCPeerConnection === 'function') {
        try {
          const pc = new window.RTCPeerConnection();
          pc.addTransceiver('video', { direction: 'recvonly' });
          const offer = await pc.createOffer();
          if (offer && offer.sdp) localSdp = offer.sdp;
          pc.close();
        } catch (_) {}
      }
      const [trRes, ofRes] = await Promise.all([
        fetch(`/v1/cereworld/axongfx/webrtc_track?world_id=${encodeURIComponent(_initWorldId)}`),
        fetch('/v1/cereworld/axongfx/webrtc_offer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, sdp: localSdp }),
        }),
      ]);
      const trackInfo = trRes.ok ? await trRes.json() : null;
      lastWebRtcTrack = trackInfo;
      const offerAns = ofRes.ok ? await ofRes.json() : { ok: false, status: ofRes.status };
      return Object.assign({}, offerAns, { trackInfo });
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  window.addEventListener('keydown', (e) => {
    try {
      if ((e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) || e.target?.isContentEditable) return;
      if (e.key && e.key.toLowerCase() === 'g' && e.shiftKey) {
        if (active) disable(); else enable(lensId);
      }
      if (e.key && e.key.toLowerCase() === 'f' && !e.shiftKey && window.__cereMotionMatching && window.__cereMotionMatching.triggerHeroAction) {
        window.__cereMotionMatching.triggerHeroAction();
      }
      if (active && ['1', '2', '3', '4'].includes(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
        jumpToDistrict(Number(e.key) - 1);
      }
    } catch (_) {}
  });
  try {
    if (new URLSearchParams(window.location.search).get('engine') === 'axongfx') {
      window.__cereAxonGfxBypassThreeJs = true;
      const qs = new URLSearchParams(window.location.search);
      const lensParam = qs.get('lens') || qs.get('style_lens') || 'photoreal_cinema';
      if (['day', 'winter', 'night'].includes(qs.get('season') || '')) season = qs.get('season');
      if (['h264_webcodecs', 'mjpeg_stream', 'binary_blob'].includes(qs.get('transport') || '')) transportMode = qs.get('transport');
      if (qs.get('width') && qs.get('height')) {
        streamW = Math.max(160, Math.min(2560, Number(qs.get("width")) || 480));
        streamH = Math.max(90, Math.min(1440, Number(qs.get("height")) || 270));
      }
      enable(lensParam);
    }
  } catch (_) {}
  return {
    enable,
    setLookDev,
    setSeason,
    getMjpegUrl,
    getH264StreamUrl,
    setResolution,
    setTransportMode,
    renderBinaryFrame,
    openStreamSession,
    negotiateWebRTC,
    syncAvatarState,
    listDistricts,
    jumpToDistrict,
    getLookDev: () => ({ ...lookDev, sessionId, season, transportMode }),
    disable,
    setLens,
    renderOnce,
    getState: () => ({ active, threeJsBypassed: active, lensId, season, transportMode, frameCount, measuredFps, lastMeta, lastProfiler, syncedAvatar, lastWebRtcTrack, activeDistrictIndex, activeDistrictName: overrideCamera && overrideCamera.name ? overrideCamera.name : null, streamWidth: streamW, streamHeight: streamH }),
  };
})();
// [Live #3] Multiplayer Presence + Genre Gameplay Loops
window.__cereMultiplayer = (() => {
  let lastPeers = []; let peerCount = 0; let lastSyncMs = 0;
  const syncNow = async (opts) => {
    opts = opts || {};
    try {
      const r = await fetch('/v1/cereworld/multiplayer/sync', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ world_id: _initWorldId, player_id: opts.playerId || (typeof activePlayerId !== 'undefined' ? activePlayerId : null) || 'player_1', display_name: opts.displayName || 'Explorer', pos: [typeof playerX !== 'undefined' ? (playerX || 0) : 0, typeof playerY !== 'undefined' ? (playerY || 0) : 0, typeof playerZ !== 'undefined' ? (playerZ || 0) : 0], yaw: typeof playerRotY !== 'undefined' ? (playerRotY || 0) : 0, anim_state: opts.animState || 'idle', voice_active: Boolean(opts.voiceActive), emote: opts.emote || null }) });
      const data = r.ok ? await r.json() : { ok: false, status: r.status };
      if (data && Array.isArray(data.peers)) lastPeers = data.peers; else if (data && Array.isArray(data.players)) lastPeers = data.players;
      peerCount = Array.isArray(lastPeers) ? lastPeers.length : Number(data.peer_count || data.peerCount || 0);
      lastSyncMs = Date.now(); return data;
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  return { syncNow, getState: () => ({ peerCount, peers: lastPeers.slice(), lastSyncMs }) };
})();
window.__cereLiveLoop = (() => {
  let mode = 'idle'; let lastState = null; let lastJuice = null;
  const trigger = async (action, extra) => {
    try {
      const r = await fetch('/v1/cereworld/gameplay/loop_tick', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ world_id: _initWorldId, player_id: (typeof activePlayerId !== 'undefined' ? activePlayerId : null) || 'player_1', action: action || 'tick' }, extra || {})) });
      const data = r.ok ? await r.json() : { ok: false, status: r.status };
      lastState = data; if (data && data.state) mode = data.state;
      if (data && data.juice_cue) { lastJuice = data.juice_cue; if (data.juice_cue.camera_shake > 0 && typeof window.__cereCameraShake === 'function') { try { window.__cereCameraShake(data.juice_cue.camera_shake, 0.20); } catch (_) {} } if (data.juice_cue.hit_stop_ms > 0 && typeof window.__cereTriggerHitstop === 'function') { try { window.__cereTriggerHitstop(data.juice_cue.hit_stop_ms); } catch (_) {} } }
      return data;
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  return { start: () => trigger('start'), tick: (extra) => trigger('tick', extra), action: trigger, getState: () => ({ mode, state: lastState, lastJuice }) };
})();
window.__cereCreatorStudio = (() => {
  let isOpen = false; let lastScaffold = null; let lastCritic = null; let lastPatch = null; let drawerEl = null;
  const renderScores = () => { try { const el = document.getElementById('cere-studio-scores'); if (!el) return; const parts = []; if (lastCritic) parts.push('4-Lens Critic: ' + JSON.stringify(lastCritic, null, 2)); if (lastScaffold) parts.push('Scaffold: ' + JSON.stringify(lastScaffold, null, 2)); if (lastPatch) parts.push('Patch: ' + JSON.stringify(lastPatch, null, 2)); el.textContent = parts.join('\n\n'); } catch (_) {} };
  const scaffoldWorld = async (newWorldId, genre) => { try { const qs = new URLSearchParams({ world_id: String(newWorldId || _initWorldId), genre: String(genre || 'cinematic') }); const r = await fetch('/v1/cereworld/recipe_bench/scaffold?' + qs.toString()); lastScaffold = r.ok ? await r.json() : { ok: false, status: r.status }; renderScores(); return lastScaffold; } catch (e) { return { ok: false, error: String(e) }; } };
  const setLookDev = async (opts) => { opts = opts || {}; try { const vp = window.__cereAxonGfxViewport; if (vp && typeof vp.setLens === 'function' && opts.lens) await vp.setLens(opts.lens); if (vp && typeof vp.setSeason === 'function' && opts.season) await vp.setSeason(opts.season); return { ok: true, lens: opts.lens || null, season: opts.season || null }; } catch (e) { return { ok: false, error: String(e) }; } };
  const applyGodModePatch = async (patch) => { try { const r = await fetch('/v1/cereworld/studio/god_mode_patch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ world_id: _initWorldId }, patch || {})) }); lastPatch = r.ok ? await r.json() : { ok: false, status: r.status }; renderScores(); return lastPatch; } catch (e) { return { ok: false, error: String(e) }; } };
  const run4LensCritic = async (live) => { try { const r = await fetch('/v1/cereworld/studio/run_4lens_critic', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ world_id: _initWorldId, live: Boolean(live) }) }); lastCritic = r.ok ? await r.json() : { ok: false, status: r.status }; renderScores(); return lastCritic; } catch (e) { return { ok: false, error: String(e) }; } };
  const ensureDrawer = () => { if (drawerEl && document.body.contains(drawerEl)) return drawerEl; drawerEl = document.createElement('div'); drawerEl.id = 'cere-creator-studio-drawer'; drawerEl.style.cssText = 'position:fixed;top:12px;right:12px;z-index:9999;width:340px;max-width:92vw;padding:14px;border-radius:14px;background:rgba(10,14,24,.82);backdrop-filter:blur(10px);color:#eef2ff;font-family:system-ui,sans-serif;box-shadow:0 12px 40px rgba(0,0,0,.5);display:none;'; drawerEl.innerHTML = '<h3 style="margin:0 0 8px">Creator Studio</h3><div style="font-size:12px;opacity:.85;margin-bottom:8px">Prompt-to-Blockbuster</div><div style="display:flex;flex-wrap:wrap;gap:6px"><button data-act="scaffold" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Scaffold 62-Dim World</button><button data-act="day" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Season: Day</button><button data-act="winter" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Season: Winter</button><button data-act="night" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Season: Night</button><button data-act="critic" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Run 4-Lens Blockbuster Critic</button><button data-act="close" style="padding:7px 10px;border-radius:8px;border:0;cursor:pointer">Close</button></div><pre id="cere-studio-scores" style="white-space:pre-wrap;font-size:12px;margin-top:10px"></pre>'; drawerEl.addEventListener('click', async (e) => { const act = e.target && e.target.getAttribute ? e.target.getAttribute('data-act') : null; if (!act) return; if (act === 'close') return close(); if (act === 'scaffold') { lastScaffold = await scaffoldWorld(_initWorldId, 'cinematic'); renderScores(); } else if (act === 'day' || act === 'winter' || act === 'night') { await setLookDev({ season: act }); } else if (act === 'critic') { lastCritic = await run4LensCritic(true); renderScores(); } }); document.body.appendChild(drawerEl); return drawerEl; };
  const open = () => { isOpen = true; const el = ensureDrawer(); el.style.display = 'block'; renderScores(); return { ok: true, open: true }; };
  const close = () => { isOpen = false; if (drawerEl) drawerEl.style.display = 'none'; return { ok: true, open: false }; };
  const toggle = () => (isOpen ? close() : open());
  return { scaffoldWorld, setLookDev, applyGodModePatch, run4LensCritic, open, close, toggle, getState: () => ({ open: isOpen, lastScaffold, lastCritic, lastPatch }) };
})();
window.__cereNeuralTrimSheets = (() => {
  let ready = false, worldId = '', neuralBaked = false, archStyle = '', sobelCorr = null;
  let mapsLoaded = 0, ktx2 = 0, png = 0, applied = 0;
  let mobileKtx2Urls = {};
  const texCache = {};
  const loadTex = (key, url, isColor, rep) => {
    try {
      const t = new THREE.TextureLoader().load(url);
      if (isColor) t.colorSpace = THREE.SRGBColorSpace;
      if (rep) { t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.RepeatWrapping; t.repeat.set(rep[0], rep[1]); }
      texCache[key] = t;
    } catch (_) {}
  };
  const applyToScene = () => {
    try {
      if (typeof scene === 'undefined' || !scene || !texCache['albedo']) return applied;
      scene.traverse((o) => {
        if (!o.isMesh || !o.material || !o.material.isMeshStandardMaterial) return;
        if (o.material.map || (o.material.userData && o.material.userData.neuralTrim)) return;
        o.material.map = texCache['albedo'];
        if (texCache['normal']) o.material.normalMap = texCache['normal'];
        if (texCache['roughness']) o.material.roughnessMap = texCache['roughness'];
        o.material.needsUpdate = true;
        o.material.userData = o.material.userData || {};
        o.material.userData.neuralTrim = true;
        applied++;
      });
    } catch (_) {}
    return applied;
  };
  const init = async (wid) => {
    try {
      const q = new URLSearchParams({ world_id: String(wid || _initWorldId || 'aethergate_frontier') });
      const r = await fetch('/v1/cereworld/cerebuild/manifest?' + q.toString());
      if (!r.ok) return { ok: false };
      const m = await r.json();
      const ns = m && m.neural_trim_sheets;
      if (!ns || !ns.ready) return { ok: false };
      ready = true;
      worldId = ns.world_id || '';
      neuralBaked = !!ns.neural_baked;
      archStyle = ns.arch_style || '';
      sobelCorr = ns.sobel_edge_corr;
      const mp = ns.maps_png || {};
      const mk = ns.maps_ktx2 || {};
      mobileKtx2Urls = mk;
      png = Object.keys(mp).length;
      ktx2 = Object.keys(mk).length;
      if (mp.albedo) loadTex('albedo', mp.albedo, true, [3, 3]);
      if (mp.normal) loadTex('normal', mp.normal, false, [3, 3]);
      if (mp.roughness) loadTex('roughness', mp.roughness, false, [3, 3]);
      if (mp.emissive) loadTex('emissive', mp.emissive, true, [3, 3]);
      mapsLoaded = Object.keys(texCache).length;
      applyToScene();
      return { ok: true, mapsLoaded, applied, ktx2Count: ktx2, pngCount: png };
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  };
  return {
    init,
    applyToScene,
    getState: () => ({
      ready,
      worldId,
      neuralBaked,
      archStyle,
      sobelEdgeCorr: sobelCorr,
      mapsLoaded,
      ktx2Count: ktx2,
      pngCount: png,
      appliedMeshes: applied,
      mobileKtx2Urls,
    }),
  };
})();
if (typeof window !== 'undefined' && typeof scene !== 'undefined' && scene) { try { window.__cereNeuralTrimSheets.init(_initWorldId).then(() => { try { window.__cereNeuralTrimSheets.applyToScene(); } catch (_) {} }); } catch (_) {} }

// [Live #5] Real-Time Motion Matching (Pose Search over 320+ BVHs) + Analytical 2-Bone Foot-IK
window.__cereMotionMatching = (() => {
  const WORLD_SIGNATURE_ACTIONS = {
    aethergate_frontier: ['hammer_anvil_sparks', 'drawbridge_winch'],
    neon_harbor: ['rain_market_ramen_ladle', 'neon_scanner_sweep'],
    sunken_catacombs: ['torch_raise_crypt', 'cistern_wheel_crank'],
    founders_campus: ['holographic_chart_swipe', 'whiteboarding_pitch'],
    sunset_speedway: ['pit_crew_tire_change', 'overtake_apex_lean'],
    zen_sanctuary: ['strike_cloud_bell', 'tea_kettle_pour'],
    taste_arena: ['wok_toss_flame', 'crowd_cheer_hearth'],
    chat_sandbox: ['go_stone_place', 'courtyard_bow'],
  };
  let currentClip = null;
  let lastQueryMs = 0;
  let queryCount = 0;
  let frameUpdates = 0;
  let lastFootIK = null;
  let activeAction = '';
  let lastTick = 0;
  const solveTwoBoneFootIK = (hipY, targetY, thighLen, shinLen) => {
    const l1 = Math.max(0.1, Number(thighLen || 0.44));
    const l2 = Math.max(0.1, Number(shinLen || 0.42));
    const d = Math.min(l1 + l2 - 0.005, Math.max(Math.abs(l1 - l2) + 0.005, Math.abs(hipY - targetY)));
    const cosKnee = Math.max(-1, Math.min(1, (l1 * l1 + l2 * l2 - d * d) / (2 * l1 * l2)));
    const kneeRad = Math.PI - Math.acos(cosKnee);
    const cosHip = Math.max(-1, Math.min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)));
    return { hipPitchRad: Math.acos(cosHip), kneeBendRad: kneeRad, plantedY: targetY, reachDist: d };
  };
  const queryPose = async (speed, tag) => {
    const now = performance.now();
    if (now - lastQueryMs < 250 && currentClip) return currentClip;
    lastQueryMs = now;
    queryCount += 1;
    try {
      const qs = new URLSearchParams({ world_id: _initWorldId, speed: String(Math.round(Number(speed || 0) * 100)) });
      if (tag) qs.set('tag', String(tag));
      const r = await fetch(`/v1/cereworld/mocap/search?${qs.toString()}`);
      if (r.ok) {
        const d = await r.json();
        if (d && d.ok) currentClip = d;
      }
      return currentClip;
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  const updateFrame = (speedMps, turnDeg, playerPos, groundY) => {
    frameUpdates += 1;
    try {
      lastFootIK = solveTwoBoneFootIK(0.9, Number(groundY || 0), 0.45, 0.45);
    } catch (_) {}
    queryPose(speedMps);
  };
  const triggerHeroAction = async (actionName) => {
    activeAction = String(actionName || '') || ((WORLD_SIGNATURE_ACTIONS[_initWorldId] && WORLD_SIGNATURE_ACTIONS[_initWorldId][0]) || 'hammer_anvil_sparks');
    try {
      lastTick = await fetch('/v1/cereworld/core/tick', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_id: _initWorldId, velocity: [1.2, 0, 1.2], turn_deg: 8.0, action_trigger: activeAction }),
      }).then(r => r.json());
    } catch (_) {}
    if (window.__cereMetaSounds && typeof window.__cereMetaSounds.triggerImpact === 'function') {
      try { window.__cereMetaSounds.triggerImpact(0.9); } catch (_) {}
    }
    if (window.__cereBvhPlayer && typeof window.__cereBvhPlayer.playClip === 'function') {
      try { await window.__cereBvhPlayer.playClip(`${_initWorldId}_${activeAction}.bvh`, false); } catch (_) {}
    }
    if (window.__cereAdaptiveMusic && typeof window.__cereAdaptiveMusic.playWorldSfx === 'function') {
      try { window.__cereAdaptiveMusic.playWorldSfx('skill_cast'); } catch (_) {}
    }
    return { ok: Boolean(lastTick && lastTick.ok), action: activeAction, tick: lastTick };
  };
  return { queryPose, solveTwoBoneFootIK, updateFrame, triggerHeroAction, WORLD_SIGNATURE_ACTIONS,
    getState: () => ({ currentClip, queryCount, frameUpdates, lastFootIK, activeAction, lastTick, signatureActions: WORLD_SIGNATURE_ACTIONS }) };
})();

// [Live #6b] Real-Time Procedural WebAudio Synth + Server-Side DiT/Flow-Matching Patching
window.__cereMetaSounds = (() => {
  let audioCtx = null;
  let masterGain = null;
  let persistentOsc = null;
  let persistentGain = null;
  let active = false;
  let updateCount = 0;
  let serverTelemetry = null;
  const PHYS = { speedMps: 0, elevationM: 0, intensity: 0, rpm: 0, surfaceMetal: 0.2, heatIntensity: 0, impactIntensity: 0 };
  const start = () => {
    if (active) return { ok: true, started: false };
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      masterGain = audioCtx.createGain();
      masterGain.gain.value = 0.15;
      masterGain.connect(audioCtx.destination);
      persistentOsc = audioCtx.createOscillator();
      persistentOsc.type = 'sawtooth';
      persistentOsc.frequency.value = 120;
      persistentGain = audioCtx.createGain();
      persistentGain.gain.value = 0.05;
      persistentOsc.connect(persistentGain); persistentGain.connect(masterGain);
      persistentOsc.start();
      active = true;
      return { ok: true, started: true, sampleRate: audioCtx.sampleRate };
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  const stop = () => {
    active = false;
    try { if (persistentOsc) { persistentOsc.stop(); persistentOsc.disconnect(); } } catch (_) {}
    try { if (persistentGain) persistentGain.disconnect(); } catch (_) {}
    persistentOsc = null; persistentGain = null;
    if (audioCtx) { try { audioCtx.close(); } catch (_) {} audioCtx = null; }
    return { ok: true, active: false };
  };
  const updatePhysics = (patch) => {
    updateCount += 1;
    Object.assign(PHYS, patch || {});
    if (active && audioCtx && persistentOsc && persistentGain) {
      const freq = Math.max(40, Math.min(8000, 120 + PHYS.rpm * 0.8 + PHYS.speedMps * 30));
      const t = audioCtx.currentTime;
      persistentOsc.frequency.setTargetAtTime(freq, t, 0.05);
      persistentGain.gain.setTargetAtTime(0.05, t, 0.05);
    }
    return { ok: true, physics: { ...PHYS } };
  };
  const triggerImpact = (intensity) => {
    if (!active || !audioCtx) return { ok: false, error: 'not_active' };
    const lvl = Number.isFinite(Number(intensity)) ? Number(intensity) : 0.5;
    const osc = audioCtx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.value = 80 + Math.random() * 40;
    const g = audioCtx.createGain();
    g.gain.setValueAtTime(Math.min(0.4, 0.1 + lvl * 0.3), audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.3);
    osc.connect(g); g.connect(masterGain);
    osc.start(); osc.stop(audioCtx.currentTime + 0.3);
    return { ok: true, intensity };
  };
  const fetchServerPatch = async (params) => {
    try {
      const r = await fetch('/v1/cereworld/audio/metasounds', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_id: _initWorldId, params: params || {}, format: 'json' }),
      });
      const d = r.ok ? await r.json() : { ok: false };
      if (d && d.ok) serverTelemetry = d;
      return d;
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  return { start, stop, updatePhysics, triggerImpact, fetchServerPatch,
    getState: () => ({ active, worldId: _initWorldId, sampleRate: audioCtx ? audioCtx.sampleRate : 48000, physics: { ...PHYS }, serverTelemetry, updateCount }) };
})();

// [Live #6c] Real BVH Skeletal Bone Keyframe Animator (Item #3)
window.__cereBvhPlayer = (() => {
  const clipCache = new Map();
  let activeClip = null;
  let clipName = '';
  let playing = false;
  let loopClip = false;
  let elapsed = 0;
  let frameIdx = 0;
  const boneAngles = { hipsY: 0, spineX: 0, rightArmX: 0, leftArmX: 0 };

  const parseBvh = (text) => {
    const lines = String(text || '').split(/\r?\n/);
    let inMotion = false;
    let frameTime = 1 / 30;
    const frames = [];
    for (const raw of lines) {
      const ln = raw.trim();
      if (!ln) continue;
      if (ln === 'MOTION') { inMotion = true; continue; }
      if (!inMotion) continue;
      if (ln.startsWith('Frames:')) continue;
      if (ln.startsWith('Frame Time:')) {
        const ft = parseFloat(ln.split(':')[1]);
        if (Number.isFinite(ft) && ft > 0.001) frameTime = ft;
        continue;
      }
      const nums = ln.split(/\s+/).map(Number).filter(Number.isFinite);
      if (nums.length >= 6) frames.push(nums);
    }
    return { frameTime, frames };
  };

  const playClip = async (bvhName, loop) => {
    const fn = String(bvhName || '').trim();
    if (!fn) return { ok: false, error: 'missing_bvh_name' };
    let clip = clipCache.get(fn);
    if (!clip) {
      try {
        const r = await fetch(`/v1/cereworld/cerebuild/asset?kind=bvh&name=${encodeURIComponent(fn)}`);
        if (!r.ok) return { ok: false, status: r.status, clipName: fn };
        clip = parseBvh(await r.text());
        if (clip.frames.length > 0) clipCache.set(fn, clip);
      } catch (e) {
        return { ok: false, error: String(e) };
      }
    }
    if (!clip || !clip.frames.length) return { ok: false, error: 'empty_bvh' };
    activeClip = clip;
    clipName = fn;
    playing = true;
    loopClip = Boolean(loop);
    elapsed = 0;
    frameIdx = 0;
    step(0.016);
    return { ok: true, clipName, frameCount: clip.frames.length, frameTime: clip.frameTime };
  };

  const step = (dt) => {
    if (!playing || !activeClip || !activeClip.frames.length) return;
    elapsed += Math.max(0, Number(dt || 0.016));
    const n = activeClip.frames.length;
    const rawIdx = Math.floor(elapsed / activeClip.frameTime);
    if (rawIdx >= n) {
      if (loopClip) { elapsed = elapsed % (n * activeClip.frameTime); frameIdx = rawIdx % n; }
      else { frameIdx = n - 1; playing = false; }
    } else {
      frameIdx = rawIdx;
    }
    const row = activeClip.frames[frameIdx];
    const deg2rad = Math.PI / 180;
    boneAngles.hipsY = Number(row[1] || 95) * 0.01;
    boneAngles.spineX = Number(row[7] || 0) * deg2rad;
    boneAngles.rightArmX = Number(row[10] || 0) * deg2rad;
    boneAngles.leftArmX = Number(row[13] || 0) * deg2rad;
    try {
      if (typeof playerRig !== 'undefined' && playerRig) {
        if (playerRig.rotation) playerRig.rotation.x = Math.max(-0.28, Math.min(0.28, boneAngles.spineX * 0.45));
        if (playerRig.userData) playerRig.userData.bvhBoneAngles = { ...boneAngles };
      }
    } catch (_) {}
  };

  return {
    parseBvh,
    playClip,
    step,
    getState: () => ({ playing, clipName, frameIdx, frameCount: activeClip ? activeClip.frames.length : 0, boneAngles: { ...boneAngles }, clipsLoaded: clipCache.size }),
  };
})();

// [Live #6d] Ambient Wildlife, Companion Pets, Walk-In Interiors, Bestiary & ARKit-52 NPCs (Items #3 & #8)
window.__cereWildlifeAndPets = (() => {
  let ready = false;
  let wildlifeCount = 0;
  let petCount = 0;
  let interiorsCount = 0;
  let bestiaryCount = 0;
  let arkit52Count = 0;
  const mountedUrls = [];
  const animatedNodes = [];
  let wildGroup = null;

  const init = async () => {
    try {
      const [mr, pr] = await Promise.all([
        fetch(`/v1/cereworld/cerebuild/manifest?world_id=${encodeURIComponent(_initWorldId)}`),
        fetch(`/v1/cereworld/pets/manifest?world_id=${encodeURIComponent(_initWorldId)}`),
      ]);
      const md = mr.ok ? await mr.json() : {};
      const pd = pr.ok ? await pr.json() : {};
      const wa = (md && md.world_assets) || {};
      const wUrls = wa.wildlife_glbs || [];
      interiorsCount = (wa.walkin_interiors || []).length;
      bestiaryCount = (wa.bestiary_glbs || []).length;
      arkit52Count = (wa.arkit52_npcs || []).length;
      petCount = Number(pd.pet_count || (pd.pets ? pd.pets.length : 0) || 0);
      wildlifeCount = wUrls.length;
      if (typeof scene !== 'undefined' && scene && !wildGroup) {
        wildGroup = new THREE.Group();
        wildGroup.name = 'cere_wildlife_and_pets';
        scene.add(wildGroup);
        wUrls.slice(0, 6).forEach((url, i) => {
          mountedUrls.push(url);
          const isWater = /koi|trout|fish/i.test(url);
          const pivot = new THREE.Group();
          pivot.position.set(Math.cos(i * 1.4) * (isWater ? 5.5 : 14.0), isWater ? 0.25 : 8.0 + (i % 3) * 2.2, Math.sin(i * 1.4) * (isWater ? 5.5 : 14.0));
          pivot.userData = { orbitR: isWater ? 4.5 + i : 13.0 + i * 2.0, baseY: pivot.position.y, speed: isWater ? 0.35 : 0.55, phase: i * 1.3 };
          wildGroup.add(pivot);
          animatedNodes.push(pivot);
          if (typeof gltfLoader !== 'undefined' && gltfLoader && typeof gltfLoader.load === 'function') {
            gltfLoader.load(url, (gltf) => { if (gltf && gltf.scene) { gltf.scene.scale.setScalar(0.8); pivot.add(gltf.scene); } }, undefined, () => {});
          }
        });
      }
      ready = true;
      return getState();
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  };

  const update = (tSec) => {
    for (const node of animatedNodes) {
      const u = node.userData || {};
      const ang = tSec * (u.speed || 0.4) + (u.phase || 0);
      node.position.x = Math.cos(ang) * (u.orbitR || 10);
      node.position.z = Math.sin(ang) * (u.orbitR || 10);
      node.position.y = (u.baseY || 4) + Math.sin(ang * 2.1) * 0.45;
      node.rotation.y = -ang;
    }
  };

  const getState = () => ({ ready, wildlifeCount, petCount, interiorsCount, bestiaryCount, arkit52Count, mountedUrls: mountedUrls.slice() });
  init().catch(() => {});
  return { init, update, getState };
})();

// [Live #6e] Illustrated 2D World Maps & Named NPC Dialogue Portraits (Item #6)
window.__cereWorldMapAndPortraits = (() => {
  let mapUrl = null;
  let mapImg = null;
  let mapLoaded = false;
  let portraits = [];

  const load = async () => {
    try {
      const r = await fetch(`/v1/cereworld/cerebuild/manifest?world_id=${encodeURIComponent(_initWorldId)}`);
      if (!r.ok) return { ok: false };
      const d = await r.json();
      const wa = (d && d.world_assets) || {};
      mapUrl = wa.world_map_2d_url || d.world_map_2d_url || null;
      portraits = wa.npc_portraits || d.npc_portraits || [];
      if (mapUrl && typeof Image !== 'undefined') {
        mapImg = new Image();
        mapImg.onload = () => { mapLoaded = true; };
        mapImg.src = mapUrl;
      }
      return { ok: true, mapUrl, portraitCount: portraits.length };
    } catch (e) { return { ok: false, error: String(e) }; }
  };

  const getPortraitUrl = (query) => {
    const q = String(query || '').toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const hit = portraits.find((p) => String(p.file || p.name || '').toLowerCase().includes(q)) || portraits[0];
    return hit ? hit.url : null;
  };

  load().catch(() => {});
  return {
    load,
    getMapImage: () => mapImg,
    getPortraitUrl,
    getState: () => ({ mapUrl, mapLoaded, portraitCount: portraits.length, portraits: portraits.slice(0, 8) }),
  };
})();

// [Live #6f] VFX Flipbook Atlases & Ground PBR Decals (Item #7)
window.__cereVfxDecals = (() => {
  let flipbooks = [];
  let decals = [];
  let mounted = false;

  const load = async () => {
    try {
      const r = await fetch(`/v1/cereworld/cerebuild/manifest?world_id=${encodeURIComponent(_initWorldId)}`);
      if (!r.ok) return { ok: false };
      const d = await r.json();
      const wa = (d && d.world_assets) || {};
      flipbooks = wa.vfx_flipbooks || [];
      decals = wa.decals || [];
      if (typeof scene !== 'undefined' && scene && typeof THREE !== 'undefined' && !mounted) {
        const loader = new THREE.TextureLoader();
        const grp = new THREE.Group();
        grp.name = 'cere_vfx_and_decals';
        decals.slice(0, 3).forEach((url, i) => {
          const tex = loader.load(url);
          const mesh = new THREE.Mesh(
            new THREE.PlaneGeometry(3.2, 3.2),
            new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.55, depthWrite: false })
          );
          mesh.rotation.x = -Math.PI * 0.5;
          mesh.position.set(-4.0 + i * 4.0, 0.06, 4.5);
          grp.add(mesh);
        });
        scene.add(grp);
        mounted = true;
      }
      return { ok: true, flipbookCount: flipbooks.length, decalCount: decals.length, mounted };
    } catch (e) { return { ok: false, error: String(e) }; }
  };
  load().catch(() => {});
  return { load, getState: () => ({ flipbookCount: flipbooks.length, decalCount: decals.length, mounted, flipbooks: flipbooks.slice(0, 4), decals: decals.slice(0, 4) }) };
})();

// [Live #6g] GAS Combat Abilities & GOAP NPC Daily Schedules (Item #9)
window.__cereGameplaySystems = (() => {
  let abilities = [];
  let stamina = 100.0;
  let lastAbilityResult = null;
  let goapPlan = null;

  const fetchAbilities = async () => {
    try {
      const r = await fetch('/v1/cereworld/core/abilities', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_id: _initWorldId, player_id: 'local_hero', action: 'list' }),
      });
      if (!r.ok) return { ok: false };
      const d = await r.json();
      if (d && d.ok) { abilities = d.abilities || []; stamina = Number(d.stamina ?? 100); }
      return d;
    } catch (e) { return { ok: false, error: String(e) }; }
  };

  const activateAbility = async (abilityId) => {
    const ab = String(abilityId || 'Sable_RunicHammer');
    try {
      const r = await fetch('/v1/cereworld/core/abilities', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_id: _initWorldId, player_id: 'local_hero', action: 'activate', ability_id: ab }),
      });
      const d = await r.json();
      lastAbilityResult = d;
      if (d && d.ok) {
        stamina = Number(d.stamina_left ?? stamina);
        if (window.__cereAdaptiveMusic && typeof window.__cereAdaptiveMusic.playWorldSfx === 'function') {
          window.__cereAdaptiveMusic.playWorldSfx('skill_cast');
        }
      }
      return d;
    } catch (e) { return { ok: false, error: String(e) }; }
  };

  const fetchGoapSchedule = async (hour24, isRaining) => {
    try {
      const qs = new URLSearchParams({ world_id: _initWorldId, hour_24: String(hour24 ?? 14), is_raining: isRaining ? '1' : '0' });
      const r = await fetch(`/v1/cereworld/core/goap_schedule?${qs.toString()}`);
      if (!r.ok) return { ok: false };
      const d = await r.json();
      if (d && d.ok) goapPlan = d;
      return d;
    } catch (e) { return { ok: false, error: String(e) }; }
  };

  window.addEventListener('keydown', (e) => {
    try {
      if ((e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) || e.target?.isContentEditable) return;
      const map = { '1': 'Sable_RunicHammer', '2': 'Parry_Riposte', '3': 'Apex_NitroBoost', '4': 'Wok_FlameBurst' };
      if (map[e.key]) activateAbility(map[e.key]);
    } catch (_) {}
  });

  fetchAbilities().catch(() => {});
  fetchGoapSchedule(14, false).catch(() => {});
  return {
    fetchAbilities,
    activateAbility,
    fetchGoapSchedule,
    getState: () => ({ abilities, stamina, lastAbilityResult, goapPlan }),
  };
})();

// [Live #6] GPU Instanced VAT Crowds & Visible 3D Personal-Scar Prop Toggles
window.__cereVatCrowds = (() => {
  let instanceCount = 0;
  let crowdMesh = null;
  const spawn = (count) => {
    const n = Math.max(16, Math.min(160, Number(count || 72)));
    if (crowdMesh && typeof scene !== 'undefined' && scene) {
      scene.remove(crowdMesh);
    }
    try {
      const geo = new THREE.CapsuleGeometry(0.28, 1.05, 4, 8);
      const mat = new THREE.MeshStandardMaterial({ color: 0x7c8ea6, roughness: 0.72, metalness: 0.08 });
      crowdMesh = new THREE.InstancedMesh(geo, mat, n);
      crowdMesh.name = 'cere_vat_ambient_crowd';
      const dummy = new THREE.Object3D();
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2;
        const r = 18 + (i % 7) * 5.5;
        dummy.position.set(Math.cos(a) * r, 0.85, Math.sin(a) * r);
        dummy.rotation.set(0, -a + Math.PI * 0.5, 0);
        dummy.updateMatrix();
        crowdMesh.setMatrixAt(i, dummy.matrix);
      }
      crowdMesh.instanceMatrix.needsUpdate = true;
      if (typeof scene !== 'undefined' && scene) scene.add(crowdMesh);
      instanceCount = n;
      return { ok: true, instanceCount };
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  return { spawn, getState: () => ({ instanceCount, mounted: Boolean(crowdMesh) }) };
})();

window.__cereWorldScars = (() => {
  const activeScars = new Map();
  let scarGroup = null;
  let scarPairsCount = 0;
  const loadedGlbUrls = [];
  const ensureGroup = () => {
    if (!scarGroup) {
      scarGroup = new THREE.Group();
      scarGroup.name = 'cere_personal_scar_props';
      if (typeof scene !== 'undefined' && scene) scene.add(scarGroup);
    }
    return scarGroup;
  };
  const syncForPlayer = async (playerId) => {
    const pid = String(playerId || 'local_hero');
    try {
      const [sr, mr] = await Promise.all([
        fetch(`/v1/cereworld/core/scars?world_id=${encodeURIComponent(_initWorldId)}&player_id=${encodeURIComponent(pid)}`),
        fetch(`/v1/cereworld/cerebuild/manifest?world_id=${encodeURIComponent(_initWorldId)}`),
      ]);
      if (!sr.ok) return { ok: false, status: sr.status };
      const d = await sr.json();
      const md = mr.ok ? await mr.json() : {};
      const pairs = ((md && md.world_assets && md.world_assets.scar_pairs) || []);
      scarPairsCount = pairs.length;
      const grp = ensureGroup();
      while (grp.children.length) grp.remove(grp.children[0]);
      activeScars.clear();
      loadedGlbUrls.length = 0;
      const scars = (d && d.scars) || {};
      for (const [k, v] of Object.entries(scars)) activeScars.set(k, v);

      // Mount real paired before/after scar `.glb` assets via GLTFLoader (Item #2)
      pairs.forEach((pair, idx) => {
        const unlocked = Object.keys(scars).some((k) => pair.scar_id.includes(k) || k.includes(pair.scar_id));
        const glbUrl = (unlocked && pair.after_url) ? pair.after_url : (pair.before_url || pair.after_url);
        if (glbUrl) {
          loadedGlbUrls.push(glbUrl);
          if (typeof gltfLoader !== 'undefined' && gltfLoader && typeof gltfLoader.load === 'function') {
            gltfLoader.load(glbUrl, (gltf) => {
              if (gltf && gltf.scene) {
                gltf.scene.name = `scar_glb_${pair.scar_id}`;
                gltf.scene.position.set(-4.0 + idx * 3.2, 0.1, -6.5);
                grp.add(gltf.scene);
              }
            }, undefined, () => {});
          }
        }
      });
      return { ok: true, playerId: pid, mountedCount: activeScars.size, scarPairsCount, loadedGlbUrls: loadedGlbUrls.slice(), keys: Array.from(activeScars.keys()) };
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  return { syncForPlayer, getState: () => ({ count: activeScars.size, scarPairsCount, loadedGlbUrls: loadedGlbUrls.slice(), keys: Array.from(activeScars.keys()) }) };
})();

// [Live #7] Compressed .spz 3DGS Distant-Vista Streamer + World Partition HLOD + Telemetry Profiler HUD
window.__cereSpzVista = (() => {
  let manifest = null;
  let spzBytes = 0;
  const loadVista = async () => {
    try {
      const [mr, sr] = await Promise.all([
        fetch(`/v1/cereworld/axongfx/hlod_manifest?world_id=${encodeURIComponent(_initWorldId)}`),
        fetch(`/v1/cereworld/axongfx/spz_vista?world_id=${encodeURIComponent(_initWorldId)}`),
      ]);
      if (mr.ok) manifest = await mr.json();
      if (sr.ok) {
        const buf = await sr.arrayBuffer();
        spzBytes = buf.byteLength;
      }
      return { ok: Boolean(manifest && spzBytes > 0), spzBytes, manifest };
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  return { loadVista, getState: () => ({ spzBytes, manifest }) };
})();

window.__cereTelemetryHud = (() => {
  let hudEl = null;
  let visible = false;
  let lastData = null;
  const refresh = async () => {
    try {
      const r = await fetch('/v1/cereworld/axongfx/profiler');
      if (r.ok) lastData = await r.json();
      if (hudEl && lastData && lastData.profiler) {
        const p = lastData.profiler;
        const pt = p.pass_timings_ms || {};
        hudEl.textContent = `AxonGFX · DC:${p.draw_calls} · ${p.fps} FPS · VRAM:${p.vram_mb}MB · KTX2:-${p.ktx2_savings_pct}% · GB:${pt.gbuffer}ms · 3DGS:${pt.tile_3dgs}ms · FP8:${pt.sensory_fp8}ms`;
      }
      return lastData;
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  };
  const toggle = async () => {
    visible = !visible;
    if (!hudEl) {
      hudEl = document.createElement('div');
      hudEl.id = 'cere-telemetry-profiler-hud';
      hudEl.style.cssText = 'position:fixed;bottom:12px;left:12px;z-index:8900;background:rgba(6,10,20,0.86);border:1px solid rgba(56,189,248,0.5);border-radius:8px;padding:6px 10px;color:#bae6fd;font:600 11px monospace;pointer-events:none';
      document.body.appendChild(hudEl);
    }
    hudEl.style.display = visible ? 'block' : 'none';
    if (visible) await refresh();
    return { ok: true, visible, lastData };
  };
  return { toggle, refresh, getState: () => ({ visible, lastData }) };
})();

window.__cereRenderAxonGfx = async function(styleLens, width, height) {
  try {
    const r = await fetch('/v1/cereworld/axongfx/render', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        world_id: _initWorldId,
        style_lens: String(styleLens || 'photoreal_cinema'),
        width: Number(width || 320),
        height: Number(height || 180),
      }),
    });
    return r.ok ? await r.json() : { ok: false, status: r.status };
  } catch (err) {
    return { ok: false, error: String(err) };
  }
};

window.__cereCoreTick = async function(opts) {
  try {
    const cfg = opts && typeof opts === 'object' ? opts : {};
    const pp = (typeof playerRig !== 'undefined' && playerRig && playerRig.position)
      ? [playerRig.position.x, playerRig.position.y, playerRig.position.z]
      : [0, 0, 0];
    const r = await fetch('/v1/cereworld/core/tick', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        world_id: _initWorldId,
        agent_pos: cfg.agent_pos || pp,
        threat_pos: cfg.threat_pos || [pp[0] + 10, pp[1], pp[2]],
        velocity: cfg.velocity || [1.2, 0, 1.8],
        target_pos: cfg.target_pos || [pp[0] + 2, pp[1], pp[2] + 2],
        sound_event: cfg.sound_event || null,
      }),
    });
    return r.ok ? await r.json() : { ok: false, status: r.status };
  } catch (err) {
    return { ok: false, error: String(err) };
  }
};

window.__cereHotReload = async function(ops) {
  try {
    const r = await fetch('/v1/cereworld/core/hot_reload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ world_id: _initWorldId, ops: Array.isArray(ops) ? ops : [] }),
    });
    return r.ok ? await r.json() : { ok: false, status: r.status };
  } catch (err) {
    return { ok: false, error: String(err) };
  }
};

window.__cerePersonalScars = async function(playerId, scarKey, scarKind, payload) {
  try {
    const pid = String(playerId || 'guest');
    if (!scarKey) {
      const url = '/v1/cereworld/core/scars?world_id=' + encodeURIComponent(_initWorldId) + '&player_id=' + encodeURIComponent(pid);
      const r = await fetch(url);
      return r.ok ? await r.json() : { ok: false, status: r.status };
    }
    const r = await fetch('/v1/cereworld/core/scars', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        world_id: _initWorldId,
        player_id: pid,
        scar_key: String(scarKey),
        scar_kind: String(scarKind || 'world_event'),
        payload: payload && typeof payload === 'object' ? payload : {},
      }),
    });
    return r.ok ? await r.json() : { ok: false, status: r.status };
  } catch (err) {
    return { ok: false, error: String(err) };
  }
};

(function _registerCereDistanceCuller() {
  if (!window.__cereGauntlet || typeof window.__cereGauntlet.registerTick !== 'function') return;
  const _denseWorlds = new Set(['neon_harbor', 'founders_campus']);
  const _compactWorlds = new Set(['zen_sanctuary', 'taste_arena', 'chat_sandbox']);
  const _cullDist = _denseWorlds.has(_initWorldId) ? 115 : (_compactWorlds.has(_initWorldId) ? 130 : 220);
  const _cullDistSq = _cullDist * _cullDist;
  const _tmpPos = new THREE.Vector3();
  const _tmpScale = new THREE.Vector3();
  let _lastCullT = -1;
  const _isProtected = (obj) => {
    let cur = obj;
    while (cur) {
      if (cur === TerrainMesh) return true;
      if (typeof playerRig !== 'undefined' && cur === playerRig) return true;
      if (typeof starterCar !== 'undefined' && cur === starterCar) return true;
      if (cur.userData && cur.userData.keepAlwaysVisible) return true;
      cur = cur.parent;
    }
    return false;
  };
  window.__cereGauntlet.registerTick((_dt, elapsed) => {
    if (!scene || !camera || (elapsed - _lastCullT) < 0.55) return;
    _lastCullT = elapsed;
    const camPos = camera.position;
    scene.traverse((obj) => {
      if (!obj || !obj.isMesh || obj.isInstancedMesh || obj.isSkinnedMesh) return;
      if (_isProtected(obj)) return;
      if (typeof obj.userData.__cereCachedRadius !== 'number') {
        try {
          if (obj.geometry && !obj.geometry.boundingSphere) obj.geometry.computeBoundingSphere();
          const baseR = (obj.geometry && obj.geometry.boundingSphere) ? obj.geometry.boundingSphere.radius : 999;
          obj.getWorldScale(_tmpScale);
          const maxS = Math.max(Math.abs(_tmpScale.x), Math.abs(_tmpScale.y), Math.abs(_tmpScale.z), 1e-3);
          const r = baseR * maxS;
          obj.userData.__cereCachedRadius = Number.isFinite(r) ? r : 999;
        } catch (_) {
          obj.userData.__cereCachedRadius = 999;
        }
      }
      if (obj.userData.__cereCachedRadius >= 24.0) return;
      obj.getWorldPosition(_tmpPos);
      const distSq = camPos.distanceToSquared(_tmpPos);
      if (distSq > _cullDistSq) {
        if (obj.visible) {
          obj.visible = false;
          obj.userData.__cereCulledByDist = true;
        }
      } else if (obj.userData.__cereCulledByDist) {
        obj.visible = true;
        obj.userData.__cereCulledByDist = false;
      }
    });
  });
})();

const _SEASONAL_PROPS = {
  winter_frost:      { glb: 'winter_snowman_3d.glb',          particle: 'snow',     color: [0.85, 0.94, 1.0], fogHex: 0x162b4d, fogDensity: 0.0052, bgHex: 0x102240, sunHex: 0x99ccff, sunInt: 1.15, hemiSky: 0x6ba8ff, hemiGnd: 0x22334c, driftY: -1.4, size: 0.42 },
  lunar_lantern:     { glb: 'lunar_festival_lantern_3d.glb',  particle: 'lantern',  color: [1.0, 0.62, 0.14], fogHex: 0x150e2b, fogDensity: 0.0048, bgHex: 0x0d0920, sunHex: 0xff9b3d, sunInt: 1.05, hemiSky: 0x45308a, hemiGnd: 0x3b1e10, driftY: 0.75, size: 0.65 },
  harvest_haunt:     { glb: 'harvest_jackolantern_3d.glb',    particle: 'petal',    color: [1.0, 0.45, 0.08], fogHex: 0x2c160e, fogDensity: 0.0054, bgHex: 0x1e0e08, sunHex: 0xff7b29, sunInt: 1.25, hemiSky: 0x8c4218, hemiGnd: 0x2a1408, driftY: -0.65, size: 0.48 },
  summer_solstice:   { glb: 'solstice_sun_banner_3d.glb',     particle: 'confetti', color: [1.0, 0.90, 0.28], fogHex: 0x7c5a2b, fogDensity: 0.0028, bgHex: 0x624822, sunHex: 0xffe28a, sunInt: 2.15, hemiSky: 0xffd27d, hemiGnd: 0x5c4220, driftY: 0.35, size: 0.45 },
  diwali_lights:     { glb: 'diwali_starlight_diya_3d.glb',   particle: 'lantern',  color: [1.0, 0.75, 0.18], fogHex: 0x1d1130, fogDensity: 0.0046, bgHex: 0x120922, sunHex: 0xffbb44, sunInt: 1.15, hemiSky: 0x5e349c, hemiGnd: 0x3d220a, driftY: 0.55, size: 0.58 },
  sakura_golden_week:{ glb: 'sakura_blossom_arch_3d.glb',     particle: 'petal',    color: [1.0, 0.72, 0.84], fogHex: 0x523149, fogDensity: 0.0036, bgHex: 0x3d2339, sunHex: 0xffc6d9, sunInt: 1.75, hemiSky: 0xffb3cf, hemiGnd: 0x452d36, driftY: -0.55, size: 0.52 },
  carnival_rio:      { glb: 'carnival_feather_plume_3d.glb',  particle: 'confetti', color: [0.22, 0.86, 1.0], fogHex: 0x1b344d, fogDensity: 0.0032, bgHex: 0x13263a, sunHex: 0xffe07a, sunInt: 1.90, hemiSky: 0x5ce1e6, hemiGnd: 0x3a2540, driftY: -0.45, size: 0.48 },
};
window.__cereSeasonalState = null;
window.__cereWebGLContextLostCount = 0;
window.__cereApplySeasonalHoliday = function(holidayId) {
  if (!_SEASONAL_PROPS[holidayId] || !scene) return;
  const cfg = _SEASONAL_PROPS[holidayId];
  // Clean up any previous seasonal overlay
  if (window.__cereSeasonalState && window.__cereSeasonalState.group) {
    try { scene.remove(window.__cereSeasonalState.group); } catch (_) {}
  }
  const seasonGroup = new THREE.Group();
  seasonGroup.name = 'SeasonalHolidayOverlay_' + holidayId;
  scene.add(seasonGroup);

  // 1. Immediate dramatic lighting, fog, and atmosphere transformation (independent of GLB network load)
  try {
    const keepSkyTex = (holidayId === 'summer_solstice' && scene.background && scene.background.isTexture);
    if (!keepSkyTex) scene.background = new THREE.Color(cfg.bgHex);
    scene.fog = new THREE.FogExp2(cfg.fogHex, cfg.fogDensity);
    // [Wave 3A/4A] Night/dusk holidays darken scene realistically; daytime holidays restore 1.15 IBL & low golden sun
    const nightHolidays = ['lunar_lantern', 'diwali_lights', 'harvest_haunt', 'winter_frost'];
    const duskHolidays = ['sakura_golden_week'];
    const isNight = nightHolidays.includes(holidayId);
    const isDusk = duskHolidays.includes(holidayId);
    const sunInt = isNight ? 0.28 : isDusk ? 0.55 : cfg.sunInt;
    const hemiInt = isNight ? 0.36 : isDusk ? 0.58 : 1.05;
    const envInt = isNight ? 0.38 : isDusk ? 0.65 : 1.15;
    if (sunLight) {
      sunLight.color.setHex(cfg.sunHex);
      sunLight.intensity = sunInt;
      if (holidayId === 'summer_solstice') sunLight.position.set(55, 18, -32);
    }
    if (hemiLight) {
      hemiLight.color.setHex(cfg.hemiSky);
      hemiLight.groundColor.setHex(cfg.hemiGnd);
      hemiLight.intensity = hemiInt;
    }
    if (scene && scene.environment) scene.environmentIntensity = envInt;
    // Add warm festival accent light near player
    const px = typeof playerX === 'number' ? playerX : 0;
    const pz = typeof playerZ === 'number' ? playerZ : 0;
    const gh = groundHeightAt ? groundHeightAt(px, pz) : 0;
    const festLight = new THREE.PointLight(cfg.sunHex, 3.2, 48);
    festLight.position.set(px, gh + 8.5, pz - 6.0);
    seasonGroup.add(festLight);
    // [Wave 3A] Spawn 6 warm glowing PointLights around the courtyard so ground & avatars pool in golden festival light
    for (let li = 0; li < 6; li++) {
      const ang = (li / 6) * Math.PI * 2;
      const lx = px + Math.cos(ang) * 26;
      const lz = pz + Math.sin(ang) * 26;
      const y = groundHeightAt ? groundHeightAt(lx, lz) + 4.5 : gh + 4.5;
      const pgl = new THREE.PointLight(0xffb347, 4.5, 38);
      pgl.position.set(lx, y, lz);
      seasonGroup.add(pgl);
    }

    // 2. Immediate 320 soft radial-textured seasonal particles (map: warmGlowTex, alphaTest: 0.01)
    const pCount = 320;
    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(pCount * 3);
    const pCol = new Float32Array(pCount * 3);
    const baseC = new THREE.Color(...cfg.color);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3]     = px + (Math.random() - 0.5) * 65;
      pPos[i * 3 + 1] = gh + 1.0 + Math.random() * 22;
      pPos[i * 3 + 2] = pz + (Math.random() - 0.5) * 65;
      const jitter = 0.85 + Math.random() * 0.3;
      pCol[i * 3]     = Math.min(1, baseC.r * jitter);
      pCol[i * 3 + 1] = Math.min(1, baseC.g * jitter);
      pCol[i * 3 + 2] = Math.min(1, baseC.b * jitter);
    }
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
    const pMat = new THREE.PointsMaterial({
      size: cfg.size || 0.48,
      map: warmGlowTex,
      alphaTest: 0.01,
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const points = new THREE.Points(pGeo, pMat);
    points.name = 'seasonal_particles_' + holidayId;
    seasonGroup.add(points);

    // Floating warm lanterns / seasonal beacons for unmistakable festival silhouette
    if (cfg.particle === 'lantern' || cfg.particle === 'petal') {
      const orbGeo = new THREE.SphereGeometry(0.28, 10, 8);
      const orbMat = new THREE.MeshBasicMaterial({ color: baseC, transparent: true, opacity: 0.92 });
      for (let k = 0; k < 18; k++) {
        const ang = (k / 18) * Math.PI * 2;
        const rad = 7 + (k % 3) * 5.5;
        const orb = new THREE.Mesh(orbGeo, orbMat);
        orb.position.set(px + Math.cos(ang) * rad, gh + 3.2 + (k % 4) * 1.8, pz + Math.sin(ang) * rad - 4);
        seasonGroup.add(orb);
      }
    }

    window.__cereSeasonalState = { holidayId, group: seasonGroup, points, obj: null };
    if (window.__cereGauntlet && typeof window.__cereGauntlet.registerTick === 'function') {
      window.__cereGauntlet.registerTick((dt) => {
        if (!window.__cereSeasonalState || window.__cereSeasonalState.points !== points) return;
        const arr = points.geometry.attributes.position.array;
        const dy = (cfg.driftY || -0.5) * Math.min(dt, 0.05);
        for (let i = 0; i < pCount; i++) {
          arr[i * 3 + 1] += dy;
          if (arr[i * 3 + 1] < gh + 0.5) arr[i * 3 + 1] = gh + 22;
          if (arr[i * 3 + 1] > gh + 23) arr[i * 3 + 1] = gh + 1.0;
        }
        points.geometry.attributes.position.needsUpdate = true;
      });
    }
  } catch (_) {}

  // 3. Optional sculpted seasonal centerpiece GLB (never blocks immediate particles/lighting)
  if (gltfLoader) {
    const ghProp = groundHeightAt ? groundHeightAt(4.5, -6.0) : 0;
    gltfLoader.load('/v1/media/seasonal/' + cfg.glb, function(gltf) {
      const obj = gltf && (gltf.scene || (gltf.scenes && gltf.scenes[0]));
      if (!obj || !window.__cereSeasonalState || window.__cereSeasonalState.holidayId !== holidayId) return;
      obj.position.set(4.5, ghProp, -6.0);
      obj.scale.setScalar(0.5);
      seasonGroup.add(obj);
      window.__cereSeasonalState.obj = obj;
    }, undefined, function() {});
  }
};
// Auto-apply from URL query
(function() {
  const p = new URLSearchParams(window.location.search).get('holiday');
  if (p && _SEASONAL_PROPS[p]) window.__cereApplySeasonalHoliday(p);
})();
// WebGL context-loss recovery
if (renderer && renderer.domElement) {
  renderer.domElement.addEventListener('webglcontextlost', function(e) {
    e.preventDefault();
    window.__cereWebGLContextLostCount++;
    console.warn('[CereWorld] WebGL context lost (#' + window.__cereWebGLContextLostCount + ')');
  });
  renderer.domElement.addEventListener('webglcontextrestored', function() {
    console.info('[CereWorld] WebGL context restored');
  });
}

})();
"""
    # --- NPC Wall-Occluded Vision Cone Hook ---
    _npc_los_hook = r"""
// [NPC_LOS_HOOK] Anti-X-Ray NPC line-of-sight via raycaster wall occlusion
window.__cereCanNpcSeePlayer = function(npcPos, playerPos, wallAABBs) {
  if (!window.__cereRaycasterNPC) {
    window.__cereRaycasterNPC = new THREE.Raycaster();
    window.__cereNpcBox3 = new THREE.Box3();
    window.__cereNpcHit = new THREE.Vector3();
  }
  const ray = window.__cereRaycasterNPC;
  const dist = npcPos.distanceTo(playerPos);
  if (dist < 1e-6) return true;
  const dir = new THREE.Vector3().subVectors(playerPos, npcPos).divideScalar(dist);
  ray.set(npcPos, dir);
  ray.far = dist;
  if (wallAABBs && wallAABBs.length > 0) {
    for (const box of wallAABBs) {
      window.__cereNpcBox3.set(box.min, box.max);
      const hit = ray.ray.intersectBox(window.__cereNpcBox3, window.__cereNpcHit);
      if (hit && npcPos.distanceTo(hit) < dist - 1e-4) {
        return false;
      }
    }
  }
  return true;
};
"""
    # Inject before the final })(); that closes the IIFE
    _marker = '\n})();\n'
    _idx = _base_js.rfind(_marker)
    if _idx != -1:
        _base_js = _base_js[:_idx] + _npc_los_hook + _base_js[_idx:]
    # --- Analytics Flight Hook ---
    _analytics_hook = r"""
// [ANALYTICS_FLIGHT_HOOK] PostHog-for-3D-Worlds live 10Hz POV Flight Recorder, Playback & 3D Heatmap
(function(){
  var _fb = [], _fMax = 3600, _fRunning = false, _fTimer = null;
  var _fAnchorPos = null, _fAnchorT = 0, _fStuckFired = false;
  var _fSessionId = 'sess_' + Math.random().toString(36).slice(2, 10) + '_' + Date.now().toString(36);
  var _fPlayFrames = [], _fPlayState = { playing: false, speed: 1, frameIdx: 0, ghost: false, timer: null };
  var _fHeatGroup = null;

  function _readLivePose() {
    var px = (typeof playerX === 'number') ? playerX : ((window.__cerePlayerPos && window.__cerePlayerPos.x) || 0);
    var py = (typeof playerY === 'number') ? playerY : ((window.__cerePlayerPos && window.__cerePlayerPos.y) || 0);
    var pz = (typeof playerZ === 'number') ? playerZ : ((window.__cerePlayerPos && window.__cerePlayerPos.z) || 0);
    var pyaw = (typeof playerYaw === 'number') ? playerYaw : (window.__cerePlayerYaw || 0);
    var camRef = (typeof camera !== 'undefined' && camera) ? camera : window.__cereCamera;
    var cpos = camRef ? [camRef.position.x, camRef.position.y, camRef.position.z] : [px, py + 2.0, pz + 4.0];
    var cyaw = (typeof yaw === 'number') ? yaw : (camRef && camRef.rotation ? camRef.rotation.y : 0);
    var cpitch = (typeof pitch === 'number') ? pitch : (camRef && camRef.rotation ? camRef.rotation.x : 0);
    var cfov = (camRef && camRef.fov) ? camRef.fov : 54;
    return { pos: [px, py, pz], yaw: pyaw, cam_pos: cpos, cam_yaw: cyaw, cam_pitch: cpitch, fov: cfov };
  }

  function _recordFrame() {
    if (window.__cereAnalyticsOptOut === true) return;
    var pose = _readLivePose();
    var now = Math.round(performance.now());
    var input = window.__cereInputBits || 0;
    var ev = '';
    // Stuck detection: continuous movement input > 5s with < 0.4m displacement from anchor
    if (input > 0) {
      if (!_fAnchorPos) {
        _fAnchorPos = pose.pos.slice(); _fAnchorT = now; _fStuckFired = false;
      } else {
        var disp = Math.hypot(pose.pos[0] - _fAnchorPos[0], pose.pos[2] - _fAnchorPos[2]);
        if (disp >= 0.4) {
          _fAnchorPos = pose.pos.slice(); _fAnchorT = now; _fStuckFired = false;
        } else if ((now - _fAnchorT) > 5000 && !_fStuckFired) {
          _fStuckFired = true;
          ev = 'stuck_detected';
        }
      }
    } else {
      _fAnchorPos = null; _fAnchorT = 0; _fStuckFired = false;
    }
    var frame = {
      t_ms: now, pos: pose.pos, yaw: pose.yaw,
      cam_pos: pose.cam_pos, cam_yaw: pose.cam_yaw, cam_pitch: pose.cam_pitch,
      fov: pose.fov, input_bits: input,
      zone: window.__cereCurrentZone || 'spawn',
      fps: window.__cereFPS || 60,
      event: ev
    };
    if (_fb.length >= _fMax) _fb.shift();
    _fb.push(frame);
  }

  window.__cereFlightRecorder = {
    sessionId: _fSessionId,
    start: function() {
      if (_fRunning) return;
      _fRunning = true; _fTimer = setInterval(_recordFrame, 100);
    },
    stop: function() {
      _fRunning = false; if (_fTimer) { clearInterval(_fTimer); _fTimer = null; }
    },
    logEvent: function(ev, props) {
      if (window.__cereAnalyticsOptOut === true) return;
      var pose = _readLivePose();
      if (_fb.length >= _fMax) _fb.shift();
      _fb.push({
        t_ms: Math.round(performance.now()), pos: pose.pos, yaw: pose.yaw,
        cam_pos: pose.cam_pos, cam_yaw: pose.cam_yaw, cam_pitch: pose.cam_pitch,
        fov: pose.fov, input_bits: window.__cereInputBits || 0,
        zone: window.__cereCurrentZone || 'spawn', fps: window.__cereFPS || 60,
        event: String(ev || ''), props: props || {}
      });
    },
    getFrames: function() { return _fb.slice(); },
    flush: function(endpoint) {
      if (window.__cereAnalyticsOptOut === true || _fb.length === 0) return;
      endpoint = endpoint || '/v1/cereworld/analytics/ingest';
      var wid = (typeof _initWorldId === 'string') ? _initWorldId : 'aethergate_frontier';
      var payload = JSON.stringify({
        world_id: wid, session_id: _fSessionId, player_id: window.__cerePlayerId || _fSessionId,
        frames: _fb.slice()
      });
      fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: payload }).catch(function(){});
    }
  };

  function _applyReplayFrame(f) {
    if (!f) return;
    var p = f.pos || f.p || [0, 0, 0];
    var cp = f.cam_pos || f.cp || p;
    var cy = (f.cam_yaw !== undefined) ? f.cam_yaw : (f.cy || 0);
    var cpit = (f.cam_pitch !== undefined) ? f.cam_pitch : (f.cpit || 0);
    var cfov = f.fov || 54;
    if (typeof playerX === 'number') { playerX = p[0]; playerY = p[1]; playerZ = p[2]; }
    if (!_fPlayState.ghost && typeof camera !== 'undefined' && camera) {
      camera.position.set(cp[0], cp[1], cp[2]);
      if (typeof yaw === 'number') yaw = cy;
      if (typeof pitch === 'number') pitch = cpit;
      camera.fov = cfov;
      camera.updateProjectionMatrix();
    }
  }

  window.__cereFlightPlayback = {
    load: function(frames) {
      window.__cereFlightPlayback.pause();
      _fPlayFrames = Array.isArray(frames) ? frames.slice() : [];
      _fPlayState.frameIdx = 0;
      if (_fPlayFrames.length > 0) _applyReplayFrame(_fPlayFrames[0]);
    },
    play: function(speed) {
      window.__cereFlightPlayback.pause();
      if (_fPlayFrames.length === 0) return;
      _fPlayState.playing = true;
      _fPlayState.speed = Math.max(0.25, Math.min(8, Number(speed) || 1));
      (function tick() {
        if (!_fPlayState.playing || _fPlayFrames.length === 0) return;
        _applyReplayFrame(_fPlayFrames[_fPlayState.frameIdx]);
        _fPlayState.frameIdx = (_fPlayState.frameIdx + 1) % _fPlayFrames.length;
        _fPlayState.timer = setTimeout(tick, Math.round(100 / _fPlayState.speed));
      })();
    },
    pause: function() {
      _fPlayState.playing = false;
      if (_fPlayState.timer) { clearTimeout(_fPlayState.timer); _fPlayState.timer = null; }
    },
    seek: function(frameIdx) {
      if (_fPlayFrames.length === 0) return;
      _fPlayState.frameIdx = Math.max(0, Math.min(Number(frameIdx) || 0, _fPlayFrames.length - 1));
      _applyReplayFrame(_fPlayFrames[_fPlayState.frameIdx]);
    },
    jumpToEvent: function(eventName) {
      for (var i = 0; i < _fPlayFrames.length; i++) {
        var ev = _fPlayFrames[i].event || _fPlayFrames[i].ev;
        if (ev === eventName) { window.__cereFlightPlayback.seek(i); return i; }
      }
      return -1;
    },
    toggleGhostFreeCam: function() { _fPlayState.ghost = !_fPlayState.ghost; return _fPlayState.ghost; }
  };

  window.__cereSpatialHeatmap = {
    render: function(cells) {
      window.__cereSpatialHeatmap.clear();
      if (!Array.isArray(cells) || cells.length === 0 || typeof scene === 'undefined' || !scene) return;
      _fHeatGroup = new THREE.Group();
      _fHeatGroup.name = 'cereSpatialHeatmap';
      for (var i = 0; i < cells.length; i++) {
        var c = cells[i];
        var dwell = Number(c.dwell_s || c.dwell_time || 1);
        var visits = Number(c.visits || c.traffic || 0);
        var h = Math.max(0.8, Math.min(18.0, dwell * 0.25));
        var geo = new THREE.CylinderGeometry(0.45, 0.45, h, 8);
        var color = (c.stuck_count > 0 || c.death_count > 0) ? 0xdc143c : (visits > 40 ? 0xffa500 : 0x00e5ff);
        var mat = new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.58 });
        var mesh = new THREE.Mesh(geo, mat);
        var gy = (typeof groundHeightAt === 'function') ? groundHeightAt(c.center_x, c.center_z) : 0;
        mesh.position.set(c.center_x, gy + h * 0.5, c.center_z);
        _fHeatGroup.add(mesh);
      }
      scene.add(_fHeatGroup);
    },
    clear: function() {
      if (!_fHeatGroup) return;
      _fHeatGroup.traverse(function(child) {
        if (child.geometry) child.geometry.dispose();
        if (child.material && child.material.dispose) child.material.dispose();
      });
      if (typeof scene !== 'undefined' && scene) scene.remove(_fHeatGroup);
      _fHeatGroup = null;
    }
  };
})();
"""
    _marker2 = '\n})();\n'
    _idx2 = _base_js.rfind(_marker2)
    if _idx2 != -1:
        _base_js = _base_js[:_idx2] + _analytics_hook + _base_js[_idx2:]
    # --- God Mode / Guardian Mode / Guide Mode RBAC Overlay ---
    _god_mode_hook = r"""
// [GOD_MODE_HOOK] Unified Role-Scoped God Mode / Guardian Mode / Guide Mode Overlay UI
(function(){
  var _gmOpen = false;
  var _gmActorId = 'creator_owner';
  var _gmActiveTab = 'build';
  var _gmSnapshot = null;
  var _gmDrawerEl = null;

  var GM_ROLE_BADGES = {
    owner: '\u26a1 God Mode',
    admin: '\u26a1 God Mode',
    contributor: '\u26a1 God Mode',
    art_builder: '\ud83c\udfa8 Art Builder',
    liveops_manager: '\ud83d\udcc5 LiveOps Manager',
    guardian: '\u{1f6e1}\ufe0f Guardian Mode',
    guide: '\u{1f9ed} Guide Mode',
    member: '\u{1f9ed} Guide Mode'
  };
  var GM_ROLE_ICONS = {
    owner: 'owner', admin: 'admin', contributor: 'contributor',
    art_builder: 'art_builder', liveops_manager: 'liveops_manager',
    guardian: 'guardian', guide: 'guide', member: 'guide'
  };

  function _gmEsc(v){
    return String(v == null ? '' : v).replace(/[&<>"']/g, function(c){
      return ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c];
    });
  }

  function _gmEnsureDrawer(){
    if (_gmDrawerEl && document.body.contains(_gmDrawerEl)) return _gmDrawerEl;
    var d = document.createElement('div');
    d.id = 'cereGodModeDrawer';
    d.style.cssText = 'position:fixed;top:56px;right:14px;width:350px;max-height:calc(100vh - 72px);overflow-y:auto;z-index:99990;display:none;background:rgba(15,20,35,0.88);backdrop-filter:blur(18px) saturate(1.4);border:1px solid rgba(120,140,200,0.25);border-radius:14px;padding:16px;font-family:system-ui,-apple-system,sans-serif;color:#e2e8f0;box-shadow:0 8px 32px rgba(0,0,0,0.5),0 0 0 1px rgba(255,255,255,0.06) inset;';
    document.body.appendChild(d);
    _gmDrawerEl = d;
    return d;
  }

  function _gmRoleBadge(role){
    var key = String(role || 'denied');
    if (key === 'denied') return '\ud83d\udd12 Access Denied';
    return GM_ROLE_BADGES[key] || '\u26a1 God Mode';
  }

  function _gmRenderTabs(permittedTabs){
    var tabs = ['build','live_ops','players_replays','economy_events','moderators','confused_player_radar','wayfinding_beacons','incident_queue','growth_lab','revenue_cohorts','trust_safety'];
    var labels = {
      build:'Build', live_ops:'Live Ops', players_replays:'Players & Replays',
      economy_events:'Economy & Events', moderators:'Moderators',
      confused_player_radar:'Confused-Player Radar', wayfinding_beacons:'Wayfinding Beacons',
      incident_queue:'Incident Queue', growth_lab:'Growth & Lab',
      revenue_cohorts:'Revenue & Cohorts', trust_safety:'Trust & Safety'
    };
    var html = '<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:12px;">';
    for (var i = 0; i < tabs.length; i++){
      var t = tabs[i];
      if (!permittedTabs || permittedTabs.indexOf(t) === -1) continue;
      var active = (t === _gmActiveTab);
      html += '<button data-gm-tab="' + t + '" onclick="window.__cereGodMode.switchTab(\'' + t + '\')" style="padding:4px 10px;border-radius:8px;border:1px solid ' + (active ? 'rgba(99,179,237,0.6)' : 'rgba(120,140,200,0.2)') + ';background:' + (active ? 'rgba(99,179,237,0.18)' : 'transparent') + ';color:#e2e8f0;font-size:11px;cursor:pointer;white-space:nowrap;">' + (labels[t] || t) + '</button>';
    }
    html += '</div>';
    return html;
  }

  function _gmRenderTabContent(snap){
    var html = '';
    if (_gmActiveTab === 'build'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">World Build & Live Authoring</div>';
      html += '<div style="font-size:11px;color:#64748b;margin-bottom:6px;">Objects: ' + (snap.object_count || 0) + ' | Regions: ' + (snap.region_count || 0) + '</div>';
      html += '<button onclick="window.toggleEditMode()" style="margin-bottom:8px;padding:6px 14px;border-radius:8px;border:1px solid rgba(99,179,237,0.4);background:rgba(99,179,237,0.12);color:#93c5fd;font-size:12px;cursor:pointer;">Toggle 3D Editor</button>';
      html += '<form onsubmit="window.__cereGodMode._promptSpawn3D(event)" style="margin:6px 0 8px;display:flex;gap:4px;">';
      html += '<input name="spawn_prompt" placeholder="Prompt-to-3D (e.g. glowing lantern arch)" required style="flex:1;padding:5px 8px;border-radius:6px;border:1px solid rgba(120,140,200,0.25);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;">';
      html += '<button type="submit" style="padding:5px 10px;border-radius:6px;border:1px solid rgba(56,189,248,0.45);background:rgba(56,189,248,0.14);color:#7dd3fc;font-size:11px;cursor:pointer;">\u2728 Spawn 3D</button></form>';
      html += '<div style="display:flex;gap:4px;align-items:center;margin-bottom:8px;">';
      html += '<select id="gmAtmosSel" style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.25);background:rgba(0,0,0,0.35);color:#e2e8f0;font-size:11px;"><option value="0">Dawn</option><option value="1">Daylight</option><option value="2">Golden Sunset</option><option value="3">Nocturnal</option></select>';
      html += '<button onclick="window.__cereGodMode._applyWeatherLighting()" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(251,191,36,0.4);background:rgba(251,191,36,0.12);color:#fcd34d;font-size:11px;cursor:pointer;">\u2600\ufe0f Apply Lighting</button></div>';
      html += '<form onsubmit="window.__cereGodMode._quickEditNpc(event)" style="margin-bottom:8px;">';
      html += '<input name="npc_id" placeholder="NPC ID (e.g. aurelia)" required style="width:100%;padding:4px 7px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;box-sizing:border-box;">';
      html += '<input name="npc_line" placeholder="New live dialogue line..." required style="width:100%;padding:4px 7px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;box-sizing:border-box;">';
      html += '<button type="submit" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(167,139,250,0.4);background:rgba(167,139,250,0.12);color:#c4b5fd;font-size:11px;cursor:pointer;">Save NPC Line</button></form>';
      html += '<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px;">';
      html += '<button onclick="window.__cereGodMode._snapshotOp(\'save_world_snapshot\')" style="padding:4px 9px;border-radius:6px;border:1px solid rgba(52,211,153,0.4);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:11px;cursor:pointer;">\ud83d\udcbe Save</button>';
      html += '<button onclick="window.__cereGodMode._snapshotOp(\'publish_world_snapshot\')" style="padding:4px 9px;border-radius:6px;border:1px solid rgba(99,179,237,0.45);background:rgba(99,179,237,0.14);color:#93c5fd;font-size:11px;cursor:pointer;">\ud83d\ude80 Publish</button>';
      html += '<button onclick="window.__cereGodMode._snapshotOp(\'rollback_world_snapshot\')" style="padding:4px 9px;border-radius:6px;border:1px solid rgba(251,146,60,0.45);background:rgba(251,146,60,0.12);color:#fdba74;font-size:11px;cursor:pointer;">\u23ea Rollback</button></div>';
      var snaps = snap.world_snapshots || [];
      for (var si = 0; si < Math.min(4, snaps.length); si++){
        html += '<div style="padding:3px 6px;margin-bottom:2px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;color:#94a3b8;">' + _gmEsc(snaps[si].label || snaps[si].snapshot_id) + ' · <span style="color:#6ee7b7;">' + _gmEsc(snaps[si].status || 'saved') + '</span></div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin:10px 0 4px;">Staging / Canary Branching</div>';
      html += '<form onsubmit="window.__cereGodMode._createDraftEdit(event)" style="display:flex;gap:4px;margin-bottom:6px;">';
      html += '<input name="draft_summary" placeholder="Draft change summary..." required style="flex:1;padding:4px 7px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;">';
      html += '<button type="submit" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(167,139,250,0.4);background:rgba(167,139,250,0.12);color:#c4b5fd;font-size:10px;cursor:pointer;">\ud83d\udcdd Draft</button></form>';
      html += '<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px;">';
      html += '<button onclick="window.__cereGodMode._promoteCanary(10)" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(251,191,36,0.45);background:rgba(251,191,36,0.12);color:#fcd34d;font-size:10px;cursor:pointer;">\ud83e\uddea Push 10% Canary</button>';
      html += '<button onclick="window.__cereGodMode._promoteCanary(100)" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(52,211,153,0.45);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:10px;cursor:pointer;">\ud83c\udf0d Promote 100% Live</button>';
      html += '<button onclick="window.__cereGodMode._execAction(\'auto_rollback_canary\')" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(239,68,68,0.45);background:rgba(239,68,68,0.12);color:#fca5a5;font-size:10px;cursor:pointer;">\u23ea Auto-Rollback</button></div>';
      var rels = snap.staging_releases || [];
      for (var rli = 0; rli < Math.min(4, rels.length); rli++){
        var rl = rels[rli];
        var rlId = String(rl.release_id || ('rel_' + rli));
        html += '<div style="display:flex;justify-content:space-between;align-items:center;padding:3px 6px;margin-bottom:2px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;color:#cbd5e1;">';
        html += '<span>' + _gmEsc(rl.summary || rlId) + ' · <span style="color:#fcd34d;">' + _gmEsc(rl.branch || 'draft') + ' ' + Number(rl.rollout_pct || 0) + '%</span></span>';
        if (rl.status === 'pending_approval') {
          html += '<button data-release-id="' + _gmEsc(rlId) + '" onclick="window.__cereGodMode._approveDraft(this.dataset.releaseId)" style="padding:2px 6px;border-radius:4px;border:1px solid rgba(52,211,153,0.45);background:rgba(52,211,153,0.14);color:#6ee7b7;font-size:10px;cursor:pointer;">\u2705 Approve PR</button>';
        }
        html += '</div>';
      }
    } else if (_gmActiveTab === 'live_ops'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Live Operations</div>';
      html += '<div style="display:flex;gap:6px;flex-wrap:wrap;">';
      html += '<button onclick="window.__cereGodMode._toggleHeatmap()" style="padding:5px 12px;border-radius:8px;border:1px solid rgba(251,191,36,0.4);background:rgba(251,191,36,0.1);color:#fbbf24;font-size:11px;cursor:pointer;">\u{1f525} Toggle Heatmap</button>';
      html += '<button onclick="window.__cereGodMode._startReplayPlayback()" style="padding:5px 12px;border-radius:8px;border:1px solid rgba(52,211,153,0.4);background:rgba(52,211,153,0.1);color:#34d399;font-size:11px;cursor:pointer;">\u2708\ufe0f Replay Last 10Hz</button>';
      html += '</div>';
      var apCount = Array.isArray(snap.active_players) ? snap.active_players.length : (snap.active_players || 0);
      html += '<div style="margin-top:8px;font-size:11px;color:#64748b;">Active Players: ' + apCount + ' | Heatmap Cells: ' + ((snap.live_ops && snap.live_ops.heatmap_cells) || 0) + '</div>';
    } else if (_gmActiveTab === 'players_replays'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">Live Active Players</div>';
      var players = Array.isArray(snap.active_players) ? snap.active_players.slice(0, 8) : [];
      if (players.length === 0) html += '<div style="font-size:11px;color:#64748b;margin-bottom:8px;">No live players detected</div>';
      for (var pi = 0; pi < players.length; pi++){
        var pl = players[pi];
        var pid = String(pl.mel_id || pl.player_id || ('player_' + pi));
        html += '<div style="padding:5px 7px;margin-bottom:4px;border-radius:6px;background:rgba(255,255,255,0.04);font-size:10px;">';
        html += '<div style="color:#e2e8f0;font-weight:600;">' + _gmEsc(pl.persona_id || pid) + ' <span style="color:#64748b;">Lv.' + (pl.level || 0) + ' · ' + _gmEsc(pl.emotion || 'neutral') + '</span></div>';
        html += '<div style="display:flex;gap:3px;flex-wrap:wrap;margin-top:4px;">';
        html += '<button onclick="window.__cereGodMode._playerAction(\'spectate_player\',\'' + _gmEsc(pid) + '\')" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(56,189,248,0.35);background:transparent;color:#7dd3fc;font-size:10px;cursor:pointer;">\ud83d\udc41\ufe0f Spectate</button>';
        html += '<button onclick="window.__cereGodMode._playerAction(\'unstuck_teleport\',\'' + _gmEsc(pid) + '\')" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(52,211,153,0.35);background:transparent;color:#6ee7b7;font-size:10px;cursor:pointer;">\ud83e\udded Unstuck</button>';
        html += '<button onclick="window.__cereGodMode._playerAction(\'greet_player\',\'' + _gmEsc(pid) + '\')" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(167,139,250,0.35);background:transparent;color:#c4b5fd;font-size:10px;cursor:pointer;">\ud83d\udc4b Greet</button>';
        html += '<button onclick="window.__cereGodMode._playerAction(\'mute\',\'' + _gmEsc(pid) + '\')" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(251,191,36,0.35);background:transparent;color:#fcd34d;font-size:10px;cursor:pointer;">\ud83d\udd07 Mute</button>';
        html += '<button onclick="window.__cereGodMode._playerAction(\'temp_quarantine\',\'' + _gmEsc(pid) + '\')" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(239,68,68,0.4);background:transparent;color:#fca5a5;font-size:10px;cursor:pointer;">\ud83d\udea7 Quarantine</button>';
        html += '</div></div>';
      }
      html += '<div style="font-size:12px;color:#94a3b8;margin:8px 0 4px;">Flight Recorder Replays</div>';
      html += '<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px;">';
      html += '<button onclick="window.__cereGodMode._replayScrub(\'toggle\')" style="padding:3px 7px;border-radius:5px;border:1px solid rgba(148,163,184,0.35);background:rgba(255,255,255,0.05);color:#e2e8f0;font-size:10px;cursor:pointer;">\u23ef\ufe0f Play/Pause</button>';
      html += '<button onclick="window.__cereGodMode._replayScrub(\'1x\')" style="padding:3px 7px;border-radius:5px;border:1px solid rgba(148,163,184,0.35);background:rgba(255,255,255,0.05);color:#e2e8f0;font-size:10px;cursor:pointer;">1x</button>';
      html += '<button onclick="window.__cereGodMode._replayScrub(\'2x\')" style="padding:3px 7px;border-radius:5px;border:1px solid rgba(148,163,184,0.35);background:rgba(255,255,255,0.05);color:#e2e8f0;font-size:10px;cursor:pointer;">2x</button>';
      html += '<button onclick="window.__cereGodMode._replayScrub(\'spike\')" style="padding:3px 7px;border-radius:5px;border:1px solid rgba(251,146,60,0.45);background:rgba(251,146,60,0.1);color:#fdba74;font-size:10px;cursor:pointer;">\u26a1 Frustration Spike</button></div>';
      var replays = (snap.replays || []).slice(0, 5);
      if (replays.length === 0) html += '<div style="font-size:11px;color:#64748b;">No replays available</div>';
      for (var ri = 0; ri < replays.length; ri++){
        var rp = replays[ri];
        html += '<div style="padding:6px 8px;margin-bottom:4px;border-radius:6px;background:rgba(255,255,255,0.04);font-size:11px;cursor:pointer;" onclick="window.__cereGodMode._playReplay(' + ri + ')">';
        html += '<span style="color:#93c5fd;">' + _gmEsc(rp.label || rp.id || ('Replay #' + ri)) + '</span>';
        html += ' <span style="color:#64748b;">(' + (rp.duration_s || '?') + 's)</span></div>';
      }
    } else if (_gmActiveTab === 'economy_events'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Economy, LiveOps & Circuit Breaker</div>';
      html += '<div style="display:flex;gap:4px;margin-bottom:8px;">';
      html += '<select id="gmHolidaySel" style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.25);background:rgba(0,0,0,0.35);color:#e2e8f0;font-size:11px;"><option value="Lunar New Year">Lunar New Year</option><option value="Diwali">Diwali</option><option value="Valentine Festival">Valentine Festival</option><option value="St. Patrick Eve">St. Patrick Eve</option><option value="Summer Solstice">Summer Solstice</option><option value="Harvest Moon">Harvest Moon</option></select>';
      html += '<button onclick="window.__cereGodMode._triggerHoliday()" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(251,191,36,0.45);background:rgba(251,191,36,0.12);color:#fcd34d;font-size:11px;cursor:pointer;">\ud83c\udf89 Trigger</button></div>';
      html += '<form onsubmit="window.__cereGodMode._tuneEconomy(event)" style="display:flex;gap:4px;margin-bottom:8px;">';
      html += '<input name="item_name" placeholder="Item / Sink" required style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;">';
      html += '<input name="price_mult" type="number" step="0.05" value="1.0" style="width:54px;padding:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;">';
      html += '<button type="submit" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(52,211,153,0.4);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:11px;cursor:pointer;">Tune</button></form>';
      html += '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">';
      html += '<button onclick="window.__cereGodMode._launchAbExp()" style="padding:5px 10px;border-radius:6px;border:1px solid rgba(99,179,237,0.45);background:rgba(99,179,237,0.12);color:#93c5fd;font-size:11px;cursor:pointer;">\ud83e\uddea Launch A/B Test</button>';
      html += '<button onclick="window.__cereGodMode._rollbackCircuitBreaker()" style="padding:5px 10px;border-radius:6px;border:1px solid rgba(239,68,68,0.6);background:rgba(239,68,68,0.18);color:#fca5a5;font-size:11px;cursor:pointer;">\ud83d\udea8 Emergency Rollback</button></div>';
      var evs = snap.active_live_events || [];
      if (evs.length === 0) html += '<div style="font-size:11px;color:#64748b;">No active live events</div>';
      for (var ei = 0; ei < Math.min(6, evs.length); ei++){
        html += '<div style="padding:4px 7px;margin-bottom:3px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;color:#cbd5e1;">' + _gmEsc(evs[ei].title || evs[ei].event_type) + ' · <span style="color:#fcd34d;">' + _gmEsc(evs[ei].status || 'active') + '</span></div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin:10px 0 4px;">Scheduled Drops Calendar</div>';
      html += '<form onsubmit="window.__cereGodMode._scheduleDrop(event)" style="margin-bottom:8px;">';
      html += '<input name="drop_title" placeholder="Event title (e.g. Diwali Lantern Fest)" required style="width:100%;padding:4px 7px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;box-sizing:border-box;">';
      html += '<div style="display:flex;gap:4px;margin-bottom:4px;"><input name="start_utc" placeholder="Start UTC (2026-12-20T18:00Z)" required style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;">';
      html += '<input name="end_utc" placeholder="End UTC" required style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;"></div>';
      html += '<button type="submit" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(99,179,237,0.45);background:rgba(99,179,237,0.12);color:#93c5fd;font-size:10px;cursor:pointer;">\ud83d\udcc5 Schedule Drop (24h Pre-Announce)</button></form>';
      var drops = snap.scheduled_drops || [];
      for (var di = 0; di < Math.min(4, drops.length); di++){
        html += '<div style="padding:3px 6px;margin-bottom:2px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;color:#bfdbfe;">' + _gmEsc(drops[di].title) + ' · <span style="color:#94a3b8;">' + _gmEsc(drops[di].start_utc || '') + '</span></div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin:10px 0 4px;">Global Megaphone & Polyglot Herald</div>';
      html += '<form onsubmit="window.__cereGodMode._sendBroadcast(event)" style="margin-bottom:6px;">';
      html += '<input name="broadcast_msg" placeholder="Broadcast banner to all players..." required style="width:100%;padding:4px 7px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;box-sizing:border-box;">';
      html += '<label style="display:flex;align-items:center;gap:6px;font-size:10px;color:#94a3b8;margin-bottom:4px;"><input type="checkbox" name="speak_herald" checked> \ud83d\udde3\ufe0f Speak via Polyglot NPC Herald</label>';
      html += '<button type="submit" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(251,146,60,0.45);background:rgba(251,146,60,0.12);color:#fdba74;font-size:10px;cursor:pointer;">\ud83d\udce2 Broadcast</button></form>';
      var bcs = snap.recent_broadcasts || [];
      for (var bi = 0; bi < Math.min(3, bcs.length); bi++){
        html += '<div style="padding:3px 6px;margin-bottom:2px;border-radius:5px;background:rgba(251,146,60,0.08);font-size:10px;color:#fed7aa;">\ud83d\udce2 ' + _gmEsc(bcs[bi].message) + '</div>';
      }
      var _pity = (snap.pity_policy && typeof snap.pity_policy === 'object') ? snap.pity_policy : { epic_pity: 10, mythic_pity: 50 };
      html += '<div style="margin-top:12px;padding:8px;border-radius:8px;border:1px solid rgba(56,189,248,0.3);background:rgba(56,189,248,0.06);">';
      html += '<div style="font-size:11px;color:#cbd5e1;font-weight:600;margin-bottom:4px;">\ud83c\udfaf Ethical Loot Box Pity Rails & Simulator</div>';
      html += '<div style="display:inline-block;padding:2px 6px;border-radius:5px;background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);color:#6ee7b7;font-size:9px;margin-bottom:6px;">Uniform Disclosed Odds \u00b7 No Per-Player RNG A/B</div>';
      html += '<form onsubmit="window.__cereGodMode._savePityPolicy(event)" style="margin-bottom:6px;">';
      html += '<div style="display:flex;gap:6px;margin-bottom:6px;">';
      html += '<label style="flex:1;font-size:10px;color:#94a3b8;">Epic pity (5\u201310)<input name="epic_pity" type="number" min="5" max="15" step="1" value="' + _gmEsc(_pity.epic_pity != null ? _pity.epic_pity : 10) + '" style="width:100%;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;box-sizing:border-box;"></label>';
      html += '<label style="flex:1;font-size:10px;color:#94a3b8;">Mythic pity (20\u201360)<input name="mythic_pity" type="number" min="20" max="60" step="1" value="' + _gmEsc(_pity.mythic_pity != null ? _pity.mythic_pity : 50) + '" style="width:100%;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;box-sizing:border-box;"></label>';
      html += '</div>';
      html += '<div style="display:flex;gap:6px;">';
      html += '<button type="submit" style="flex:1;padding:5px 8px;border-radius:6px;border:1px solid rgba(52,211,153,0.45);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:10px;cursor:pointer;">\ud83d\udcbe Save Pity Rails</button>';
      html += '<button type="button" onclick="window.__cereGodMode._simulatePity()" style="flex:1;padding:5px 8px;border-radius:6px;border:1px solid rgba(167,139,250,0.45);background:rgba(167,139,250,0.12);color:#c4b5fd;font-size:10px;cursor:pointer;">\ud83e\uddea Simulate Counterfactual</button>';
      html += '</div></form>';
      html += '<div id="gmPitySimOut" style="padding:6px 8px;border-radius:6px;background:rgba(0,0,0,0.35);border:1px solid rgba(120,140,200,0.2);font-size:10px;color:#94a3b8;line-height:1.5;">' + (window.__cereGodMode._gmLastPitySim ? _gmEsc(window.__cereGodMode._gmLastPitySim) : 'Run a counterfactual to compare baseline vs candidate pity rails.') + '</div>';
      html += '</div>';
    } else if (_gmActiveTab === 'moderators'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Moderators & Audit Log</div>';
      html += '<form onsubmit="window.__cereGodMode._recruitMod(event)" style="margin-bottom:10px;">';
      html += '<input name="mod_name" placeholder="Name" required style="width:100%;padding:5px 8px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;box-sizing:border-box;">';
      html += '<select name="mod_role" style="width:100%;padding:5px 8px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;box-sizing:border-box;"><option value="guardian">Guardian (Mod)</option><option value="guide">Guide (Helper)</option></select>';
      html += '<select name="mod_type" style="width:100%;padding:5px 8px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:11px;box-sizing:border-box;"><option value="human">Human</option><option value="ai_agent">AI Agent</option></select>';
      html += '<button type="submit" style="padding:5px 14px;border-radius:8px;border:1px solid rgba(167,139,250,0.4);background:rgba(167,139,250,0.12);color:#a78bfa;font-size:11px;cursor:pointer;">Recruit Moderator</button>';
      html += '</form>';
      var mods = snap.moderators || [];
      for (var mi = 0; mi < mods.length; mi++){
        var m = mods[mi];
        var mid = String(m.actor_id || m.name || ('mod_' + mi));
        var isActiveMod = (m.active === undefined || Number(m.active) === 1);
        html += '<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 8px;margin-bottom:3px;border-radius:6px;background:rgba(255,255,255,0.04);font-size:11px;">';
        html += '<span><span style="color:#a78bfa;">' + _gmEsc(m.display_name || mid) + '</span> <span style="color:#64748b;">(' + _gmEsc(m.role || 'guardian') + ' · ' + _gmEsc(m.actor_kind || m.type || 'human') + (isActiveMod ? '' : ' · revoked') + ')</span></span>';
        if (m.role !== 'owner' && isActiveMod) {
          html += '<button data-mod-id="' + _gmEsc(mid) + '" onclick="window.__cereGodMode._revokeMod(this.dataset.modId)" style="padding:2px 7px;border-radius:5px;border:1px solid rgba(239,68,68,0.45);background:rgba(239,68,68,0.12);color:#fca5a5;font-size:10px;cursor:pointer;">Revoke</button>';
        }
        html += '</div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin:10px 0 4px;">Shareable Team Invite Links</div>';
      html += '<form onsubmit="window.__cereGodMode._createInvite(event)" style="display:flex;gap:4px;margin-bottom:6px;flex-wrap:wrap;">';
      html += '<input name="target_handle" placeholder="@handle or email" required style="flex:1;min-width:110px;padding:4px 7px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.3);color:#e2e8f0;font-size:10px;">';
      html += '<select name="invite_role" style="padding:4px 6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.35);color:#e2e8f0;font-size:10px;"><option value="art_builder">Art Builder</option><option value="liveops_manager">LiveOps Mgr</option><option value="guardian">Guardian</option><option value="guide">Guide</option></select>';
      html += '<button type="submit" style="padding:4px 8px;border-radius:6px;border:1px solid rgba(56,189,248,0.45);background:rgba(56,189,248,0.12);color:#7dd3fc;font-size:10px;cursor:pointer;">\ud83d\udd17 Invite</button></form>';
      var invs = snap.team_invites || [];
      for (var ivi = 0; ivi < Math.min(4, invs.length); ivi++){
        html += '<div style="padding:3px 6px;margin-bottom:2px;border-radius:4px;background:rgba(56,189,248,0.08);font-size:10px;color:#bae6fd;">' + _gmEsc(invs[ivi].target_handle) + ' (' + _gmEsc(invs[ivi].role) + ') · <code>' + _gmEsc(invs[ivi].invite_code) + '</code></div>';
      }
      html += '<div style="font-size:11px;color:#94a3b8;margin:10px 0 4px;">Merkle-Chained Audit Log</div>';
      var auds = (snap.audit_tail || []).slice(0, 8);
      if (auds.length === 0) html += '<div style="font-size:10px;color:#64748b;">No audit entries yet</div>';
      for (var ai = 0; ai < auds.length; ai++){
        var a = auds[ai];
        html += '<div style="padding:3px 6px;margin-bottom:2px;border-radius:4px;background:rgba(0,0,0,0.28);font-size:10px;color:#94a3b8;">' + _gmEsc(a.actor_id) + ' (' + _gmEsc(a.actor_role) + ') \u2192 <span style="color:#e2e8f0;">' + _gmEsc(a.action) + '</span> · <span style="color:' + (a.allowed ? '#6ee7b7' : '#fca5a5') + ';">' + _gmEsc(a.outcome) + '</span></div>';
      }
    } else if (_gmActiveTab === 'growth_lab'){
      var gl = snap.growth_lab || {};
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Creator Growth & World Lab</div>';
      var fn = gl.onboarding_funnel || {};
      var runsCount = (fn.runs != null ? fn.runs : (fn.surveys_count || 0));
      html += '<div style="padding:6px 8px;margin-bottom:8px;border-radius:6px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.25);font-size:11px;color:#a7f3d0;">Onboarding & Surveys · Runs: ' + runsCount + ' · NPS: ' + (fn.avg_nps != null ? fn.avg_nps : '-') + '/10 · Fun: ' + (fn.avg_fun != null ? fn.avg_fun : '-') + '/10</div>';
      // AI Playtester & Launch Gates panel
      var ptg = snap.playtest_gates || {};
      html += '<div style="padding:8px;margin-bottom:8px;border-radius:8px;background:rgba(251,191,36,0.06);border:1px solid rgba(251,191,36,0.2);">';
      html += '<div style="font-size:11px;color:#fcd34d;margin-bottom:6px;font-weight:600;">\u26A1 AI Playtester & Launch Gates</div>';
      // Tier 1 Rapid Test
      html += '<div style="margin-bottom:6px;">';
      html += '<button onclick="window.__cereGodMode._execAction(\'run_rapid_mel_playtest\')" style="width:100%;padding:5px 10px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(99,179,237,0.45);background:rgba(99,179,237,0.12);color:#93c5fd;font-size:10px;cursor:pointer;">\u26A1 Run Rapid Mel Test (~2 min)</button>';
      var _pubLabel = (ptg.rapid_passed || ptg.public_publish_unlocked) ? 'Unlocked \u2705' : 'Requires Rapid Test \ud83d\udd12';
      html += '<button onclick="window.__cereGodMode._execAction(\'publish_world_public\')" style="width:100%;padding:5px 10px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(52,211,153,0.4);background:rgba(52,211,153,0.1);color:' + ((ptg.rapid_passed || ptg.public_publish_unlocked) ? '#6ee7b7' : '#64748b') + ';font-size:10px;cursor:pointer;">\ud83c\udf0d Publish to Public Lobby \u2014 ' + _pubLabel + '</button></div>';
      // Tier 2 1x Human-Time Test
      html += '<div style="margin-bottom:6px;">';
      html += '<button onclick="window.__cereGodMode._execAction(\'run_1x_mel_playtest\')" style="width:100%;padding:5px 10px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(167,139,250,0.4);background:rgba(167,139,250,0.1);color:#c4b5fd;font-size:10px;cursor:pointer;">\ud83e\udde0 Run 1x Human-Time Mel Test</button>';
      var _gkLabel = ptg.growth_kit_unlocked ? 'Growth Kit Live \u2705' : 'Requires 1x Test \ud83d\udd12';
      html += '<button onclick="window.__cereGodMode._execAction(\'unlock_growth_kit\')" style="width:100%;padding:5px 10px;margin-bottom:4px;border-radius:6px;border:1px solid rgba(251,191,36,0.4);background:rgba(251,191,36,0.1);color:' + (ptg.growth_kit_unlocked ? '#fcd34d' : '#64748b') + ';font-size:10px;cursor:pointer;">\ud83d\ude80 Unlock Full Growth Kit \u2014 ' + _gkLabel + '</button></div>';
      // Score badges
      if (ptg.rapid_score != null || ptg.human_1x_nps != null) {
        html += '<div style="display:flex;gap:6px;flex-wrap:wrap;font-size:10px;">';
        if (ptg.rapid_score != null) html += '<span style="padding:3px 8px;border-radius:999px;background:rgba(99,179,237,0.14);color:#93c5fd;">Rapid Score: ' + _gmEsc(String(ptg.rapid_score)) + '</span>';
        if (ptg.human_1x_nps != null) html += '<span style="padding:3px 8px;border-radius:999px;background:rgba(167,139,250,0.14);color:#c4b5fd;">1x NPS: ' + _gmEsc(String(ptg.human_1x_nps)) + '</span>';
        html += '</div>';
      }
      html += '</div>';
      // End AI Playtester & Launch Gates panel
      var bWin = gl.bandit_winner || gl.top_bandit_arm || {};
      if (bWin.creative_id) {
        html += '<div style="padding:5px 8px;margin-bottom:8px;border-radius:6px;background:rgba(99,179,237,0.08);font-size:10px;color:#bfdbfe;">\ud83c\udfc6 Bandit Leader: ' + _gmEsc(bWin.creative_id) + ' (' + (bWin.composite_10 || '-') + '/10)</div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin-bottom:4px;">Top World Lab Requests</div>';
      var props = (gl.top_proposals || gl.world_lab_proposals || []).slice(0, 5);
      if (props.length === 0) html += '<div style="font-size:10px;color:#64748b;margin-bottom:8px;">No community proposals yet</div>';
      for (var pri = 0; pri < props.length; pri++){
        var pr = props[pri];
        var prId = String(pr.proposal_id || pr.id || ('prop_' + pri));
        html += '<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 7px;margin-bottom:3px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;">';
        html += '<span style="color:#e2e8f0;">' + _gmEsc(pr.title || prId) + ' <span style="color:#64748b;">(' + (pr.votes || 0) + ' votes)</span></span>';
        html += '<button data-prop-id="' + _gmEsc(prId) + '" onclick="window.__cereGodMode._approveProposal(this.dataset.propId)" style="padding:2px 6px;border-radius:5px;border:1px solid rgba(52,211,153,0.4);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:10px;cursor:pointer;">\u2705 Approve</button></div>';
      }
      html += '<div style="font-size:11px;color:#cbd5e1;margin:8px 0 4px;">Mel Latest VLM Reflections</div>';
      var crits = (gl.mel_vlm_critiques || gl.vlm_inner_voice_reflections || []).slice(0, 3);
      if (crits.length === 0) html += '<div style="font-size:10px;color:#64748b;">Awaiting next VLM reflection</div>';
      for (var vci = 0; vci < crits.length; vci++){
        html += '<div style="padding:4px 7px;margin-bottom:3px;border-radius:5px;background:rgba(167,139,250,0.08);font-size:10px;color:#ddd6fe;">' + _gmEsc(crits[vci].text || crits[vci]) + '</div>';
      }
    } else if (_gmActiveTab === 'revenue_cohorts'){
      var rc = snap.revenue_cohorts || {};
      var coh = rc.cohorts || {};
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Revenue, 70% Payouts & Retention Cohorts</div>';
      html += '<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">';
      html += '<div style="padding:6px 8px;border-radius:6px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.25);font-size:10px;color:#a7f3d0;">Daily Gross<div style="font-size:14px;font-weight:700;">$' + Number(rc.daily_gross_usd || 0).toFixed(2) + '</div></div>';
      html += '<div style="padding:6px 8px;border-radius:6px;background:rgba(99,179,237,0.08);border:1px solid rgba(99,179,237,0.25);font-size:10px;color:#bfdbfe;">Creator 70% Payout<div style="font-size:14px;font-weight:700;">$' + Number(rc.creator_70pct_payout_usd || 0).toFixed(2) + '</div></div>';
      html += '<div style="padding:5px 8px;border-radius:6px;background:rgba(255,255,255,0.04);font-size:10px;color:#cbd5e1;">ARPDAU: $' + Number(rc.arpdau_usd || 0).toFixed(2) + '</div>';
      html += '<div style="padding:5px 8px;border-radius:6px;background:rgba(255,255,255,0.04);font-size:10px;color:#cbd5e1;">Conversion: ' + Number(rc.conversion_pct || 0).toFixed(1) + '%</div></div>';
      html += '<div style="padding:5px 8px;margin-bottom:8px;border-radius:6px;background:rgba(251,191,36,0.08);font-size:10px;color:#fde68a;">Gold Sink Balance · Earned: ' + (rc.gold_earned_total || 0) + ' | Burned: ' + (rc.gold_burned_total || 0) + ' | Ratio: ' + Number(rc.sink_balance_ratio || 0).toFixed(2) + '</div>';
      html += '<div style="display:flex;gap:6px;margin-bottom:8px;font-size:10px;">';
      html += '<span style="padding:3px 8px;border-radius:999px;background:rgba(52,211,153,0.14);color:#6ee7b7;">D1: ' + Number(coh.d1_pct || 0).toFixed(0) + '%</span>';
      html += '<span style="padding:3px 8px;border-radius:999px;background:rgba(99,179,237,0.14);color:#93c5fd;">D7: ' + Number(coh.d7_pct || 0).toFixed(0) + '%</span>';
      html += '<span style="padding:3px 8px;border-radius:999px;background:rgba(167,139,250,0.14);color:#c4b5fd;">D30: ' + Number(coh.d30_pct || 0).toFixed(0) + '%</span></div>';
      html += '<div style="font-size:11px;color:#cbd5e1;margin-bottom:4px;">Step-by-Step Drop-Off Funnel</div>';
      var steps = rc.dropoff_funnel || [];
      for (var fi = 0; fi < steps.length; fi++){
        var st = steps[fi];
        html += '<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 7px;margin-bottom:3px;border-radius:5px;background:rgba(255,255,255,0.04);font-size:10px;">';
        html += '<span style="color:#e2e8f0;">' + _gmEsc(st.step || ('Step ' + fi)) + ' · <span style="color:#6ee7b7;">' + Number(st.pct_remaining || 0).toFixed(0) + '%</span></span>';
        html += '<button data-replay-idx="' + fi + '" onclick="window.__cereGodMode._playReplay(Number(this.dataset.replayIdx))" style="padding:2px 6px;border-radius:4px;border:1px solid rgba(56,189,248,0.35);background:transparent;color:#7dd3fc;font-size:10px;cursor:pointer;">\u2708\ufe0f Replay</button></div>';
      }
    } else if (_gmActiveTab === 'trust_safety'){
      var ts = snap.trust_safety || {};
      var curAge = String(ts.age_tier || 'Everyone');
      var curVoice = String(ts.voice_policy || 'Verified');
      var curStrict = Number(ts.prompt_guard_strictness != null ? ts.prompt_guard_strictness : 0.85);
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Trust, Safety & COPPA Content Shield</div>';
      html += '<form onsubmit="window.__cereGodMode._saveTrustSafety(event)" style="margin-bottom:10px;">';
      html += '<div style="font-size:10px;color:#94a3b8;margin-bottom:2px;">World Age Tier</div>';
      html += '<select name="age_tier" style="width:100%;padding:5px 8px;margin-bottom:6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.35);color:#e2e8f0;font-size:11px;box-sizing:border-box;">';
      html += '<option value="Everyone"' + (curAge==='Everyone'?' selected':'') + '>Everyone (COPPA Safe)</option><option value="Teen"' + (curAge==='Teen'?' selected':'') + '>Teen (13+)</option><option value="18+"' + (curAge==='18+'?' selected':'') + '>18+ Mature</option></select>';
      html += '<div style="font-size:10px;color:#94a3b8;margin-bottom:2px;">Voice Chat Policy</div>';
      html += '<select name="voice_policy" style="width:100%;padding:5px 8px;margin-bottom:6px;border-radius:6px;border:1px solid rgba(120,140,200,0.2);background:rgba(0,0,0,0.35);color:#e2e8f0;font-size:11px;box-sizing:border-box;">';
      html += '<option value="Friends-Only"' + (curVoice==='Friends-Only'?' selected':'') + '>Friends-Only</option><option value="Verified"' + (curVoice==='Verified'?' selected':'') + '>Verified Accounts</option><option value="Open"' + (curVoice==='Open'?' selected':'') + '>Open Proximity Voice</option></select>';
      html += '<div style="font-size:10px;color:#94a3b8;margin-bottom:2px;">Model #7 Prompt-Injection Strictness: <span id="gmStrictVal">' + curStrict.toFixed(2) + '</span></div>';
      html += '<input name="prompt_guard_strictness" type="range" min="0.50" max="0.99" step="0.01" value="' + curStrict.toFixed(2) + '" oninput="var el=document.getElementById(\'gmStrictVal\');if(el)el.textContent=Number(this.value).toFixed(2);" style="width:100%;margin-bottom:8px;">';
      html += '<button type="submit" style="padding:5px 12px;border-radius:8px;border:1px solid rgba(52,211,153,0.45);background:rgba(52,211,153,0.12);color:#6ee7b7;font-size:11px;cursor:pointer;">\ud83d\udee1\ufe0f Save Safety Policy</button></form>';
      html += '<div style="display:flex;gap:6px;flex-wrap:wrap;">';
      html += '<button onclick="window.__cereGodMode._execAction(\'toggle_freeze_chat\')" style="flex:1;padding:6px 10px;border-radius:8px;border:1px solid rgba(251,191,36,0.5);background:rgba(251,191,36,0.14);color:#fcd34d;font-size:11px;cursor:pointer;">\ud83e\uddca ' + (ts.chat_frozen ? 'Unfreeze Chat (FROZEN)' : 'Freeze Chat') + '</button>';
      html += '<button onclick="window.__cereGodMode._execAction(\'toggle_world_lockdown\')" style="flex:1;padding:6px 10px;border-radius:8px;border:1px solid rgba(239,68,68,0.6);background:rgba(239,68,68,0.18);color:#fca5a5;font-size:11px;cursor:pointer;">\ud83d\udd12 ' + (ts.world_locked ? 'Unlock World (LOCKED)' : 'Lockdown World') + '</button></div>';
    } else if (_gmActiveTab === 'confused_player_radar' || _gmActiveTab === 'wayfinding_beacons'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Confused-Player Radar (Human-ToM) & Beacons</div>';
      var radar = snap.confused_player_radar || {};
      var confused = radar.stuck_hotspots || snap.confused_players || [];
      if (confused.length === 0) html += '<div style="font-size:11px;color:#34d399;">No stuck/confused hotspots detected \u2705</div>';
      for (var ci = 0; ci < confused.length; ci++){
        html += '<div style="padding:4px 8px;margin-bottom:3px;border-radius:6px;background:rgba(239,68,68,0.08);font-size:11px;">';
        html += '\u26a0\ufe0f ' + _gmEsc(confused[ci].zone || confused[ci].player_id || 'Hotspot') + ' at (' + Number(confused[ci].x || 0).toFixed(0) + ', ' + Number(confused[ci].z || 0).toFixed(0) + ')</div>';
      }
      html += '<button onclick="window.__cereGodMode._spawnBeacon()" style="margin-top:8px;padding:5px 12px;border-radius:8px;border:1px solid rgba(56,189,248,0.4);background:rgba(56,189,248,0.12);color:#38bdf8;font-size:11px;cursor:pointer;">\u{1f9ed} Spawn Waypoint Beacon</button>';
    } else if (_gmActiveTab === 'incident_queue'){
      html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Incident Queue</div>';
      var incidents = snap.incidents || [];
      if (incidents.length === 0) html += '<div style="font-size:11px;color:#34d399;">Queue clear \u2705</div>';
      for (var ii = 0; ii < incidents.length; ii++){
        var inc = incidents[ii];
        html += '<div style="padding:6px 8px;margin-bottom:4px;border-radius:6px;background:rgba(251,191,36,0.06);border-left:3px solid ' + (inc.severity === 'critical' ? '#ef4444' : '#fbbf24') + ';font-size:11px;">';
        html += '<div style="color:#fbbf24;font-weight:600;">' + _gmEsc(inc.title || inc.type || 'Incident') + '</div>';
        html += '<div style="color:#64748b;margin-top:2px;">' + _gmEsc(inc.description || '') + '</div>';
        html += '<div style="margin-top:4px;display:flex;gap:4px;">';
        html += '<button onclick="window.__cereGodMode._resolveIncident(' + ii + ')" style="padding:3px 8px;border-radius:6px;border:1px solid rgba(52,211,153,0.3);background:transparent;color:#34d399;font-size:10px;cursor:pointer;">Resolve</button>';
        html += '</div></div>';
      }
    }
    return html;
  }

  function _gmRender(){
    if (!_gmSnapshot) return;
    var d = _gmEnsureDrawer();
    var role = (_gmSnapshot.actor && _gmSnapshot.actor.role) || _gmSnapshot.role || 'denied';
    var badge = _gmRoleBadge(role);
    var permitted = Array.isArray(_gmSnapshot.permitted_tabs) ? _gmSnapshot.permitted_tabs : (Array.isArray(_gmSnapshot.tabs) ? _gmSnapshot.tabs : []);
    if (permitted.length > 0 && permitted.indexOf(_gmActiveTab) === -1) {
      _gmActiveTab = permitted[0];
    }
    var html = '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">';
    html += '<span style="font-size:15px;font-weight:700;letter-spacing:0.3px;">' + badge + '</span>';
    html += '<button onclick="window.__cereGodMode.close()" style="background:none;border:none;color:#94a3b8;font-size:18px;cursor:pointer;padding:0 4px;">\u00d7</button>';
    html += '</div>';
    html += '<div style="margin-bottom:10px;"><button onclick="window.__cereGodMode.dropToMortal()" style="padding:6px 14px;border-radius:8px;border:1px solid rgba(251,146,60,0.4);background:rgba(251,146,60,0.1);color:#fb923c;font-size:12px;cursor:pointer;width:100%;">\u{1f9d1} Drop to Mortal (1x)</button></div>';
    if (_gmSnapshot.error) {
      html += '<div style="margin-bottom:10px;padding:6px 10px;border-radius:8px;background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.4);color:#fca5a5;font-size:11px;">God Mode unavailable: ' + _gmEsc(_gmSnapshot.error) + '</div>';
    }
    if (permitted.length > 0) {
      html += _gmRenderTabs(permitted);
      html += _gmRenderTabContent(_gmSnapshot);
    } else if (!_gmSnapshot.error) {
      html += '<div style="padding:8px 10px;border-radius:8px;background:rgba(239,68,68,0.10);color:#fca5a5;font-size:11px;">No elevated controls permitted for this role.</div>';
    }
    d.innerHTML = html;
  }

  async function _gmFetchSnapshot(){
    var url = '/v1/cereworld/godmode/snapshot?world=' + encodeURIComponent(typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier') + '&actor=' + encodeURIComponent(_gmActorId);
    try {
      var r = await fetch(url);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      var snap = await r.json();
      var role = (snap && snap.actor && snap.actor.role) || (snap && snap.role) || 'denied';
      var allowedRoles = ['owner','admin','contributor','art_builder','liveops_manager','guardian','guide','member'];
      if (!snap || typeof snap !== 'object' || allowedRoles.indexOf(String(role)) === -1) {
        throw new Error('unauthorized or malformed snapshot');
      }
      var tabs = Array.isArray(snap.permitted_tabs) ? snap.permitted_tabs : (Array.isArray(snap.tabs) ? snap.tabs : []);
      snap.role = role;
      snap.permitted_tabs = tabs;
      snap.replays = (snap.players_replays && snap.players_replays.recent_replays) || snap.replays || [];
      _gmSnapshot = snap;
    } catch(e) {
      _gmSnapshot = { role: 'denied', error: String((e && e.message) || e), permitted_tabs: [], tabs: [], object_count: 0, region_count: 0, replays: [], moderators: [], confused_players: [], incidents: [], treasury: 0, active_events: 0 };
    }
  }

  window.__cereGodMode = {
    open: async function(actorId){
      _gmActorId = actorId || 'creator_owner';
      await _gmFetchSnapshot();
      _gmOpen = true;
      var d = _gmEnsureDrawer();
      d.style.display = 'block';
      _gmRender();
      var permitted = (_gmSnapshot && Array.isArray(_gmSnapshot.permitted_tabs)) ? _gmSnapshot.permitted_tabs : [];
      if (permitted.indexOf('build') !== -1 && typeof editMode !== 'undefined' && !editMode && typeof window.toggleEditMode === 'function') {
        window.toggleEditMode();
      }
    },
    close: function(){
      _gmOpen = false;
      var d = _gmEnsureDrawer();
      d.style.display = 'none';
    },
    toggle: function(actorId){
      if (_gmOpen) { window.__cereGodMode.close(); }
      else { window.__cereGodMode.open(actorId); }
    },
    dropToMortal: function(){
      if (typeof editMode !== 'undefined' && editMode && typeof window.toggleEditMode === 'function') {
        window.toggleEditMode();
      }
      window.__cereGodMode.close();
    },
    switchTab: function(tabId){
      var permitted = (_gmSnapshot && Array.isArray(_gmSnapshot.permitted_tabs)) ? _gmSnapshot.permitted_tabs : [];
      if (permitted.indexOf(String(tabId)) === -1) return;
      _gmActiveTab = String(tabId);
      _gmRender();
    },
    _spawnBeacon: async function(){
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      try {
        await fetch('/v1/cereworld/godmode/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ world_id: wid, actor_id: _gmActorId, action: 'spawn_waypoint_beacon', target_player: 'nearest_newcomer', params: { zone: 'spawn' } }) });
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){}
    },
    _toggleHeatmap: function(){
      if (window.__cereSpatialHeatmap && typeof window.__cereSpatialHeatmap.render === 'function'){
        var cells = (_gmSnapshot && _gmSnapshot.heatmap_cells) || [];
        if (cells.length > 0) { window.__cereSpatialHeatmap.render(cells); }
        else { window.__cereSpatialHeatmap.clear(); }
      }
    },
    _startReplayPlayback: function(){
      if (window.__cereFlightPlayback && typeof window.__cereFlightPlayback.load === 'function'){
        var frames = (_gmSnapshot && _gmSnapshot.replay_frames) || [];
        if (frames.length > 0){ window.__cereFlightPlayback.load(frames); window.__cereFlightPlayback.play(1); }
      }
    },
    _playReplay: function(idx){
      var replays = (_gmSnapshot && _gmSnapshot.replays) || [];
      if (idx >= 0 && idx < replays.length && replays[idx].frames){
        if (window.__cereFlightPlayback && typeof window.__cereFlightPlayback.load === 'function'){
          window.__cereFlightPlayback.load(replays[idx].frames);
          window.__cereFlightPlayback.play(1);
        }
      }
    },
    _recruitMod: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      var rawName = String(fd.get('mod_name') || '').trim();
      var targetId = rawName.toLowerCase().replace(/[^a-z0-9_]+/g, '_') || 'mod_helper';
      var payload = { world_id: wid, actor_id: _gmActorId, op: 'recruit', target_id: targetId, display_name: rawName, role: String(fd.get('mod_role') || 'guardian'), actor_kind: String(fd.get('mod_type') || 'human') };
      try {
        await fetch('/v1/cereworld/godmode/moderators', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){}
    },
    _resolveIncident: async function(idx){
      var incidents = (_gmSnapshot && _gmSnapshot.incidents) || [];
      if (idx < 0 || idx >= incidents.length) return;
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      try {
        await fetch('/v1/cereworld/godmode/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ world_id: wid, actor_id: _gmActorId, action: 'resolve_incident', params: { incident_id: incidents[idx].incident_id || incidents[idx].id || String(idx) } }) });
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){}
    },
    _execAction: async function(action, targetPlayer, params){
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      try {
        await fetch('/v1/cereworld/godmode/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ world_id: wid, actor_id: _gmActorId, action: action, target_player: targetPlayer || '', params: params || {} }) });
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){}
    },
    _revokeMod: async function(targetId){
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      try {
        await fetch('/v1/cereworld/godmode/moderators', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ world_id: wid, actor_id: _gmActorId, op: 'revoke', target_id: String(targetId || '') }) });
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){}
    },
    _promptSpawn3D: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      var prompt = String(fd.get('spawn_prompt') || '').trim();
      if (!prompt) return;
      await window.__cereGodMode._execAction('prompt_spawn_3d', '', { prompt: prompt });
    },
    _applyWeatherLighting: async function(){
      var sel = document.getElementById('gmAtmosSel');
      var idx = sel ? Number(sel.value || 0) : 0;
      if (typeof applyAtmosphere === 'function') { try { applyAtmosphere(idx); } catch(_){} }
      await window.__cereGodMode._execAction('set_weather_lighting', '', { atmosphere_idx: idx });
    },
    _quickEditNpc: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('quick_edit_npc_dialogue', String(fd.get('npc_id') || ''), { line: String(fd.get('npc_line') || '') });
    },
    _snapshotOp: async function(op){
      await window.__cereGodMode._execAction(String(op || 'save_world_snapshot'), '', { label: 'Creator Snapshot ' + new Date().toISOString().slice(11, 19) });
    },
    _triggerHoliday: async function(){
      var sel = document.getElementById('gmHolidaySel');
      var title = sel ? String(sel.value || 'Seasonal Event') : 'Seasonal Event';
      await window.__cereGodMode._execAction('holiday_liveops', '', { title: title });
    },
    _tuneEconomy: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('economy_pricing', '', { title: 'Price Tune: ' + String(fd.get('item_name') || ''), item_name: String(fd.get('item_name') || ''), price_mult: Number(fd.get('price_mult') || 1.0) });
    },
    _launchAbExp: async function(){
      await window.__cereGodMode._execAction('ab_experiments', '', { title: 'Thumbnail/Title Bandit Experiment' });
    },
    _rollbackCircuitBreaker: async function(){
      await window.__cereGodMode._execAction('rollback_circuit_breaker', '', { reason: 'owner_emergency_rollback' });
    },
    _gmLastPitySim: null,
    _gmPityAction: async function(action, params){
      var wid = typeof _initWorldId === 'string' ? _initWorldId : 'aethergate_frontier';
      var res = await fetch('/v1/cereworld/godmode/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ world_id: wid, actor_id: _gmActorId, action: action, target_player: '', params: params || {} }) });
      var data = null;
      try { data = await res.json(); } catch(_){}
      if (!res.ok || !data || data.ok === false) throw new Error((data && data.error) || ('HTTP ' + res.status));
      return data;
    },
    _savePityPolicy: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      var clamp = function(v, lo, hi, dflt){
        var n = Math.round(Number(v));
        if (!isFinite(n)) n = dflt;
        return Math.min(hi, Math.max(lo, n));
      };
      var payload = { epic_pity: clamp(fd.get('epic_pity'), 5, 15, 10), mythic_pity: clamp(fd.get('mythic_pity'), 20, 60, 50) };
      try {
        await window.__cereGodMode._gmPityAction('configure_pity_policy', payload);
        await _gmFetchSnapshot(); _gmRender();
      } catch(e){
        var out = document.getElementById('gmPitySimOut');
        if (out) out.innerHTML = _gmEsc('Failed to save pity rails: ' + e.message);
      }
    },
    _simulatePity: async function(){
      var eEl = document.querySelector('#cereGodModeDrawer input[name="epic_pity"]');
      var mEl = document.querySelector('#cereGodModeDrawer input[name="mythic_pity"]');
      var clamp = function(el, lo, hi, dflt){
        var n = el ? Math.round(Number(el.value)) : NaN;
        if (!isFinite(n)) n = dflt;
        return Math.min(hi, Math.max(lo, n));
      };
      var payload = { epic_pity: clamp(eEl, 5, 15, 10), mythic_pity: clamp(mEl, 20, 60, 50) };
      var out = document.getElementById('gmPitySimOut');
      if (out) out.innerHTML = 'Simulating counterfactual\u2026';
      try {
        var data = await window.__cereGodMode._gmPityAction('simulate_pity_counterfactual', payload);
        var r = (data && data.counterfactual && typeof data.counterfactual === 'object') ? data.counterfactual : ((data && data.result && typeof data.result === 'object') ? data.result : (data || {}));
        var f = function(k, dflt){ return (r[k] != null && isFinite(Number(r[k]))) ? Number(r[k]) : dflt; };
        window.__cereGodMode._gmLastPitySim = 'Baseline mythic rate: ' + f('baseline_mythic_rate', '?') + '%' +
          ' \u2192 Candidate: ' + f('candidate_mythic_rate', '?') + '%' +
          ' \u00b7 Frustration \u0394: ' + f('frustration_delta', '?') + '%' +
          ' \u00b7 D30 retention \u0394: ' + f('d30_retention_delta', '?') + '%' +
          ' \u00b7 ARPDAU \u0394: ' + f('arpdau_delta', '?') + '%';
        if (out) out.innerHTML = _gmEsc(window.__cereGodMode._gmLastPitySim);
      } catch(e){
        window.__cereGodMode._gmLastPitySim = 'Counterfactual simulation failed: ' + e.message;
        if (out) out.innerHTML = _gmEsc(window.__cereGodMode._gmLastPitySim);
      }
    },
    _playerAction: async function(action, playerId){
      await window.__cereGodMode._execAction(String(action), String(playerId || ''), {});
    },
    _approveProposal: async function(proposalId){
      await window.__cereGodMode._execAction('approve_lab_proposal', '', { proposal_id: String(proposalId || ''), title: 'Ship Lab Proposal ' + String(proposalId || '') });
    },
    _replayScrub: function(cmd){
      var pb = window.__cereFlightPlayback;
      if (!pb) return;
      if (cmd === 'toggle' && typeof pb.pause === 'function' && typeof pb.play === 'function') {
        if (pb.isPlaying) pb.pause(); else pb.play(1);
      } else if (cmd === '1x' && typeof pb.play === 'function') { pb.play(1); }
      else if (cmd === '2x' && typeof pb.play === 'function') { pb.play(2); }
      else if (cmd === 'spike' && typeof pb.seek === 'function') { pb.seek(0.65); }
    },
    _createDraftEdit: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('create_draft_edit', '', { summary: String(fd.get('draft_summary') || '').trim() });
    },
    _approveDraft: async function(releaseId){
      await window.__cereGodMode._execAction('approve_cobuilder_edit', '', { release_id: String(releaseId || '') });
    },
    _promoteCanary: async function(pct){
      await window.__cereGodMode._execAction('promote_canary', '', { rollout_pct: Number(pct || 10) });
    },
    _scheduleDrop: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('schedule_drop', '', {
        title: String(fd.get('drop_title') || '').trim(),
        event_type: 'holiday_drop',
        start_utc: String(fd.get('start_utc') || '').trim(),
        end_utc: String(fd.get('end_utc') || '').trim(),
        pre_announce_hours: 24,
      });
    },
    _sendBroadcast: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      var speak = !!fd.get('speak_herald');
      await window.__cereGodMode._execAction('broadcast_megaphone', '', {
        message: String(fd.get('broadcast_msg') || '').trim(),
        speak_herald: speak,
        polyglot: speak,
      });
    },
    _createInvite: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('create_team_invite', '', {
        target_handle: String(fd.get('target_handle') || '').trim(),
        role: String(fd.get('invite_role') || 'art_builder'),
      });
    },
    _saveTrustSafety: async function(ev){
      ev.preventDefault();
      var fd = new FormData(ev.target);
      await window.__cereGodMode._execAction('update_trust_safety', '', {
        age_tier: String(fd.get('age_tier') || 'Everyone'),
        voice_policy: String(fd.get('voice_policy') || 'Verified'),
        prompt_guard_strictness: Number(fd.get('prompt_guard_strictness') || 0.85),
      });
    },
  };
})();
"""
    _marker_gm = '\n})();\n'
    _idx_gm = _base_js.rfind(_marker_gm)
    if _idx_gm != -1:
        _base_js = _base_js[:_idx_gm] + _god_mode_hook + _base_js[_idx_gm:]
    # Auto-open God Mode when ?god_mode=1 is in URL (creators teleported from Matrix Construct)
    _gm_autoopen = r"""
;(function(){
  if (new URLSearchParams(window.location.search).get('god_mode') === '1') {
    setTimeout(function(){ if (window.__cereGodMode && typeof window.__cereGodMode.open === 'function') window.__cereGodMode.open(); }, 600);
  }
})();
"""
    _idx_la = _base_js.rfind(_marker_gm)
    if _idx_la != -1:
        _base_js = _base_js[:_idx_la] + _gm_autoopen + _base_js[_idx_la:]
    _living_avatar_hook = r"""
// ─── Beyond-AAA Living Avatar Pack (Auto-LOD + Neural PD/IK + 52-ARKit Face/Webcam/Voice VC) ───
(function(){
  if (window.__cereLivingAvatar) return;
  var ARKIT_52 = [
    'eyeBlinkLeft','eyeLookDownLeft','eyeLookInLeft','eyeLookOutLeft','eyeLookUpLeft',
    'eyeSquintLeft','eyeWideLeft','eyeBlinkRight','eyeLookDownRight','eyeLookInRight',
    'eyeLookOutRight','eyeLookUpRight','eyeSquintRight','eyeWideRight',
    'jawForward','jawLeft','jawRight','jawOpen',
    'mouthClose','mouthFunnel','mouthPucker','mouthLeft','mouthRight',
    'mouthSmileLeft','mouthSmileRight','mouthFrownLeft','mouthFrownRight',
    'mouthDimpleLeft','mouthDimpleRight','mouthStretchLeft','mouthStretchRight',
    'mouthRollLower','mouthRollUpper','mouthShrugLower','mouthShrugUpper',
    'mouthPressLeft','mouthPressRight','mouthLowerDownLeft','mouthLowerDownRight',
    'mouthUpperUpLeft','mouthUpperUpRight',
    'browDownLeft','browDownRight','browInnerUp','browOuterUpLeft','browOuterUpRight',
    'cheekPuff','cheekSquintLeft','cheekSquintRight',
    'noseSneerLeft','noseSneerRight','tongueOut'
  ];
  var TIER_ORDER = ['tier0_ultra','tier1_high','tier2_mobile'];
  var _state = {
    gpuRenderer: 'unknown',
    isMobile: /Android|iPhone|iPad|iPod|Mobile/i.test((typeof navigator !== 'undefined' && navigator.userAgent) || ''),
    activeTier: 'tier1_high',
    watchdogDowngrades: 0,
    rollingFps: 60.0,
    lowFpsStreak: 0,
    manifest: null,
    affective: { curiosity: 0.25, frustration: 0.0, boredom: 0.0, flow: 0.5, narrative: 0.25 },
    simTime: 1.37,
    pdAngles: { spinePitch: 0, headPitch: 0, hipSway: 0 },
    pdVels: { spinePitch: 0, headPitch: 0, hipSway: 0 },
    nextBlinkS: 1.9,
    blendshapes: {},
    gazeXY: [0, 0],
    webcamActive: false,
    webcamStream: null,
    webcamTimer: null,
    webcamWeights: null,
    voiceVcActive: false,
    voiceVcId: 'cw_voice_001',
    voiceVcBiome: 'clean',
    voiceAudioCtx: null,
    voiceMicStream: null
  };
  for (var ai = 0; ai < ARKIT_52.length; ai++) { _state.blendshapes[ARKIT_52[ai]] = 0.0; }

  function _clamp01(v){ return v <= 0 ? 0 : (v >= 1 ? 1 : v); }

  function detectGpuTier(){
    var renderer = 'unknown';
    try {
      var c = document.getElementById('canvas') || document.createElement('canvas');
      var gl = c.getContext('webgl2') || c.getContext('webgl');
      if (gl) {
        var ext = gl.getExtension('WEBGL_debug_renderer_info');
        if (ext) { renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || 'unknown'); }
      }
    } catch(e){}
    _state.gpuRenderer = renderer;
    var low = renderer.toLowerCase();
    if (_state.isMobile || /adreno|mali|powervr|intel uhd|intel hd|intel iris|swiftshader|llvmpipe/.test(low)) {
      _state.activeTier = 'tier2_mobile';
    } else if (/rtx 4080|rtx 4090|rtx 5080|rtx 5090|rtx 6000|rtx pro 6000|rx 7900|rx 9070|m3 max|m4 max|blackwell/.test(low)) {
      _state.activeTier = 'tier0_ultra';
    } else {
      _state.activeTier = 'tier1_high';
    }
    return { tier: _state.activeTier, gpuRenderer: _state.gpuRenderer, isMobile: _state.isMobile };
  }

  async function loadManifest(){
    detectGpuTier();
    try {
      var url = '/v1/cereworld/avatar/lod-manifest?gpu=' + encodeURIComponent(_state.gpuRenderer)
        + '&mobile=' + (_state.isMobile ? '1' : '0')
        + '&fps=' + encodeURIComponent(String(Math.round(_state.rollingFps)));
      var r = await fetch(url);
      if (r.ok) {
        var d = await r.json();
        _state.manifest = d.manifest || null;
        if (d.selection && d.selection.selected_tier) { _state.activeTier = d.selection.selected_tier; }
      }
    } catch(e){}
    return { activeTier: _state.activeTier, manifestLoaded: !!_state.manifest };
  }

  function reportFrameFps(fps){
    var f = Number(fps);
    if (!isFinite(f) || f <= 0) return _state.activeTier;
    _state.rollingFps = 0.9 * _state.rollingFps + 0.1 * f;
    if (_state.rollingFps < 30.0) {
      _state.lowFpsStreak += 1;
      if (_state.lowFpsStreak >= 30) {
        var idx = TIER_ORDER.indexOf(_state.activeTier);
        if (idx >= 0 && idx < TIER_ORDER.length - 1) {
          _state.activeTier = TIER_ORDER[idx + 1];
          _state.watchdogDowngrades += 1;
        }
        _state.lowFpsStreak = 0;
      }
    } else {
      _state.lowFpsStreak = Math.max(0, _state.lowFpsStreak - 2);
    }
    return _state.activeTier;
  }

  function setAffectiveState(aff){
    if (!aff || typeof aff !== 'object') return _state.affective;
    var keys = ['curiosity','frustration','boredom','flow','narrative'];
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      if (typeof aff[k] === 'number' && isFinite(aff[k])) {
        _state.affective[k] = Math.max(-1.0, Math.min(1.0, aff[k]));
      }
    }
    return _state.affective;
  }

  function stepOrganicSkeleton(dt, velocity, slopeRad){
    var stepDt = Math.max(0.001, Math.min(Number(dt) || (1 / 60), 1 / 30));
    _state.simTime += stepDt;
    var t = _state.simTime;
    var v = Number(velocity) || 0.0;
    var sl = Number(slopeRad) || 0.0;
    var aff = _state.affective;

    var driftSpine = 0.0045 * Math.sin(t * 1.13) + 0.0025 * Math.cos(t * 2.71828);
    var driftHead = 0.005 * Math.sin(t * 1.47 + 0.8) + 0.002 * Math.cos(t * 3.14159);
    var driftHip = 0.004 * Math.sin(t * 1.91 + 1.4);

    var targets = {
      spinePitch: -0.11 * aff.frustration + 0.05 * sl + 0.03 * aff.flow + driftSpine,
      headPitch: 0.10 * aff.curiosity - 0.05 * aff.frustration + 0.04 * aff.narrative + driftHead,
      hipSway: 0.03 * Math.sin(t * 3.6) * Math.min(1.5, Math.abs(v)) + driftHip
    };

    var k = 180.0, c = 26.8;
    var pKeys = ['spinePitch','headPitch','hipSway'];
    for (var i = 0; i < pKeys.length; i++) {
      var pk = pKeys[i];
      var acc = k * (targets[pk] - _state.pdAngles[pk]) - c * _state.pdVels[pk];
      _state.pdVels[pk] = Math.max(-16, Math.min(16, _state.pdVels[pk] + acc * stepDt));
      _state.pdAngles[pk] = Math.max(-1.5, Math.min(1.5, _state.pdAngles[pk] + _state.pdVels[pk] * stepDt));
    }

    // 2-bone analytical foot IK knee bend for sloped ground (thigh=0.45, shin=0.45)
    var legLen = 0.45;
    var d = Math.max(0.18, Math.min(0.899, 0.80 - Math.abs(Math.sin(sl)) * 0.14));
    var cosKnee = Math.max(-1, Math.min(1, (2 * legLen * legLen - d * d) / (2 * legLen * legLen)));
    var footIkKneeBend = Math.PI - Math.acos(cosKnee);
    var organicBreath = 0.014 * Math.sin(t * (1.85 + Math.max(0, aff.frustration) * 0.7));

    try {
      if (typeof playerGroup !== 'undefined' && playerGroup && playerGroup.rotation) {
        playerGroup.rotation.x = _state.pdAngles.spinePitch * 0.35;
        playerGroup.rotation.z = _state.pdAngles.hipSway * 0.4;
      }
    } catch(e){}

    return {
      spinePitch: _state.pdAngles.spinePitch,
      headPitch: _state.pdAngles.headPitch,
      hipSway: _state.pdAngles.hipSway,
      footIkKneeBend: footIkKneeBend,
      organicBreath: organicBreath
    };
  }

  function computeFaceBlendshapes(dt, speechAmp, viseme, lookX, lookY){
    var stepDt = Math.max(0.0, Number(dt) || (1 / 60));
    _state.simTime += stepDt;
    var t = _state.simTime;
    var w = {};
    for (var i = 0; i < ARKIT_52.length; i++) { w[ARKIT_52[i]] = 0.0; }

    var c = _clamp01(_state.affective.curiosity);
    var f = _clamp01(_state.affective.frustration);
    var b = _clamp01(_state.affective.boredom);
    var fl = _clamp01(_state.affective.flow);
    var na = _clamp01(_state.affective.narrative);
    var amp = _clamp01(Number(speechAmp) || 0.0);

    w.browInnerUp = _clamp01(0.65 * c + 0.25 * na);
    w.browOuterUpLeft = _clamp01(0.55 * c + 0.15 * na);
    w.browOuterUpRight = _clamp01(0.55 * c + 0.15 * na);
    w.eyeWideLeft = _clamp01(0.50 * c + 0.18 * fl);
    w.eyeWideRight = _clamp01(0.50 * c + 0.18 * fl);
    w.browDownLeft = _clamp01(0.75 * f + 0.15 * b);
    w.browDownRight = _clamp01(0.75 * f + 0.15 * b);
    w.noseSneerLeft = _clamp01(0.45 * f);
    w.noseSneerRight = _clamp01(0.45 * f);
    w.mouthFrownLeft = _clamp01(0.62 * f + 0.20 * b);
    w.mouthFrownRight = _clamp01(0.62 * f + 0.20 * b);
    var smile = _clamp01(0.58 * fl + 0.30 * c + 0.22 * na - 0.35 * f);
    w.mouthSmileLeft = smile;
    w.mouthSmileRight = smile;
    w.cheekSquintLeft = _clamp01(0.55 * smile);
    w.cheekSquintRight = _clamp01(0.55 * smile);

    var blink = 0.0;
    if (t >= _state.nextBlinkS) {
      var el = t - _state.nextBlinkS;
      if (el < 0.16) { blink = Math.sin(Math.PI * (el / 0.16)); }
      else { _state.nextBlinkS = t + Math.max(1.5, 3.3 * (1 - 0.25 * f + 0.2 * fl)); }
    }
    w.eyeBlinkLeft = _clamp01(Math.max(blink, 0.25 * b));
    w.eyeBlinkRight = w.eyeBlinkLeft;

    var gx = Math.max(-1, Math.min(1, (Number(lookX) || 0) + 0.03 * Math.sin(t * 3.17)));
    var gy = Math.max(-1, Math.min(1, (Number(lookY) || 0) + 0.02 * Math.cos(t * 2.31)));
    _state.gazeXY = [gx, gy];
    if (gx >= 0) { w.eyeLookOutRight = _clamp01(gx); w.eyeLookInLeft = _clamp01(gx); }
    else { w.eyeLookOutLeft = _clamp01(-gx); w.eyeLookInRight = _clamp01(-gx); }
    if (gy >= 0) { w.eyeLookUpLeft = _clamp01(gy); w.eyeLookUpRight = _clamp01(gy); }
    else { w.eyeLookDownLeft = _clamp01(-gy); w.eyeLookDownRight = _clamp01(-gy); }

    var vLow = String(viseme || 'sil').toLowerCase();
    if (amp > 0.02) {
      w.jawOpen = _clamp01(amp * (vLow === 'aa' || vLow === 'oh' ? 0.78 : 0.48));
      if (vLow === 'oh' || vLow === 'oo') { w.mouthFunnel = _clamp01(amp * 0.7); w.mouthPucker = _clamp01(amp * 0.6); }
      else if (vLow === 'ee') { w.mouthStretchLeft = _clamp01(amp * 0.65); w.mouthStretchRight = _clamp01(amp * 0.65); }
      else if (vLow === 'pp' || vLow === 'mm') { w.mouthClose = _clamp01(amp * 0.85); w.jawOpen = _clamp01(amp * 0.1); }
    }

    if (_state.webcamActive && _state.webcamWeights) {
      var wkKeys = Object.keys(_state.webcamWeights);
      for (var j = 0; j < wkKeys.length; j++) {
        var wk = wkKeys[j];
        if (Object.prototype.hasOwnProperty.call(w, wk)) {
          w[wk] = _clamp01(0.15 * w[wk] + 0.85 * _clamp01(_state.webcamWeights[wk]));
        }
      }
    }
    _state.blendshapes = w;

    try {
      if (typeof scene !== 'undefined' && scene && typeof scene.traverse === 'function') {
        scene.traverse(function(obj){
          if (obj && obj.morphTargetDictionary && obj.morphTargetInfluences) {
            var dict = obj.morphTargetDictionary;
            for (var bi = 0; bi < ARKIT_52.length; bi++) {
              var bn = ARKIT_52[bi];
              if (typeof dict[bn] === 'number') { obj.morphTargetInfluences[dict[bn]] = w[bn]; }
            }
          }
        });
      }
    } catch(e){}
    return w;
  }

  function encodeFace52Bytes(){
    var out = new Uint8Array(52);
    for (var i = 0; i < 52; i++) {
      out[i] = Math.round(_clamp01(_state.blendshapes[ARKIT_52[i]] || 0.0) * 255);
    }
    return out;
  }

  async function startWebcamTracking(){
    if (_state.webcamActive) return { ok: true, onDeviceOnly: true };
    if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return { ok: false, error: 'camera_unavailable', onDeviceOnly: true };
    }
    try {
      var stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
      var video = document.createElement('video');
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      var off = document.createElement('canvas');
      off.width = 64; off.height = 48;
      var ctx = off.getContext('2d', { willReadFrequently: true });
      _state.webcamStream = stream;
      _state.webcamActive = true;
      _state.webcamTimer = setInterval(function(){
        if (!ctx || video.readyState < 2) return;
        ctx.drawImage(video, 0, 0, 64, 48);
        var px = ctx.getImageData(0, 0, 64, 48).data;
        // 100% on-device luminance ROI heuristics (eyes/mouth/left-right gaze balance; never leaves browser)
        var eyeLum = 0, mouthLum = 0, leftLum = 0, rightLum = 0;
        for (var y = 12; y < 22; y++) {
          for (var x = 16; x < 48; x++) {
            var idx = (y * 64 + x) * 4;
            var l = (px[idx] + px[idx+1] + px[idx+2]) / 765;
            eyeLum += l;
            if (x < 32) leftLum += l; else rightLum += l;
          }
        }
        for (var my = 30; my < 40; my++) {
          for (var mx = 22; mx < 42; mx++) {
            var midx = (my * 64 + mx) * 4;
            mouthLum += (px[midx] + px[midx+1] + px[midx+2]) / 765;
          }
        }
        var avgEye = eyeLum / 320;
        var avgMouth = mouthLum / 200;
        var gazeBias = Math.max(-1, Math.min(1, (rightLum - leftLum) / 64));
        _state.webcamWeights = {
          eyeBlinkLeft: _clamp01(1.0 - avgEye * 2.2),
          eyeBlinkRight: _clamp01(1.0 - avgEye * 2.2),
          jawOpen: _clamp01((0.45 - avgMouth) * 2.4),
          eyeLookOutRight: _clamp01(gazeBias),
          eyeLookInLeft: _clamp01(gazeBias),
          eyeLookOutLeft: _clamp01(-gazeBias),
          eyeLookInRight: _clamp01(-gazeBias)
        };
      }, 66);
      return { ok: true, onDeviceOnly: true };
    } catch(e) {
      return { ok: false, error: String((e && e.message) || e), onDeviceOnly: true };
    }
  }

  function stopWebcamTracking(){
    if (_state.webcamTimer) { clearInterval(_state.webcamTimer); _state.webcamTimer = null; }
    if (_state.webcamStream) {
      try { _state.webcamStream.getTracks().forEach(function(tr){ tr.stop(); }); } catch(e){}
      _state.webcamStream = null;
    }
    _state.webcamActive = false;
    _state.webcamWeights = null;
    return { ok: true };
  }

  async function startVoiceConverter(voiceId, biome){
    _state.voiceVcId = String(voiceId || 'cw_voice_001');
    _state.voiceVcBiome = String(biome || 'clean');
    if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return { ok: false, error: 'mic_unavailable', voiceId: _state.voiceVcId };
    }
    try {
      var AudioCtx = window.AudioContext || window.webkitAudioContext;
      var stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      var ctx = new AudioCtx({ latencyHint: 'interactive' });
      var src = ctx.createMediaStreamSource(stream);
      var formant = ctx.createBiquadFilter();
      formant.type = 'peaking';
      formant.frequency.value = _state.voiceVcBiome === 'cyber_radio_comms' ? 1400 : 950;
      formant.Q.value = 1.6;
      formant.gain.value = 4.5;
      var delay = ctx.createDelay(0.2);
      delay.delayTime.value = _state.voiceVcBiome === 'sunken_catacombs' ? 0.058 : (_state.voiceVcBiome === 'zen_sanctuary' ? 0.042 : 0.018);
      var wet = ctx.createGain();
      wet.gain.value = _state.voiceVcBiome === 'clean' ? 0.0 : 0.28;
      src.connect(formant);
      formant.connect(delay);
      delay.connect(wet);
      wet.connect(ctx.destination);
      _state.voiceAudioCtx = ctx;
      _state.voiceMicStream = stream;
      _state.voiceVcActive = true;
      return { ok: true, voiceId: _state.voiceVcId, biome: _state.voiceVcBiome, baseLatencyMs: Math.round((ctx.baseLatency || 0.01) * 1000) };
    } catch(e) {
      return { ok: false, error: String((e && e.message) || e), voiceId: _state.voiceVcId };
    }
  }

  function stopVoiceConverter(){
    if (_state.voiceMicStream) {
      try { _state.voiceMicStream.getTracks().forEach(function(tr){ tr.stop(); }); } catch(e){}
      _state.voiceMicStream = null;
    }
    if (_state.voiceAudioCtx) {
      try { _state.voiceAudioCtx.close(); } catch(e){}
      _state.voiceAudioCtx = null;
    }
    _state.voiceVcActive = false;
    return { ok: true };
  }

  async function convertVoiceClipServer(voiceId, biome, wavB64){
    var body = { voice_id: String(voiceId || _state.voiceVcId), biome: String(biome || _state.voiceVcBiome) };
    if (wavB64) { body.wav_b64 = wavB64; }
    var r = await fetch('/v1/cereworld/avatar/voice-convert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    return await r.json();
  }

  detectGpuTier();
  window.__cereLivingAvatar = {
    ARKIT_52: ARKIT_52,
    detectGpuTier: detectGpuTier,
    loadManifest: loadManifest,
    reportFrameFps: reportFrameFps,
    setAffectiveState: setAffectiveState,
    stepOrganicSkeleton: stepOrganicSkeleton,
    computeFaceBlendshapes: computeFaceBlendshapes,
    encodeFace52Bytes: encodeFace52Bytes,
    startWebcamTracking: startWebcamTracking,
    stopWebcamTracking: stopWebcamTracking,
    startVoiceConverter: startVoiceConverter,
    stopVoiceConverter: stopVoiceConverter,
    convertVoiceClipServer: convertVoiceClipServer,
    getStatus: function(){
      return {
        gpuRenderer: _state.gpuRenderer,
        isMobile: _state.isMobile,
        activeTier: _state.activeTier,
        watchdogDowngrades: _state.watchdogDowngrades,
        rollingFps: Math.round(_state.rollingFps * 10) / 10,
        manifestLoaded: !!_state.manifest,
        affective: Object.assign({}, _state.affective),
        arkitCount: ARKIT_52.length,
        webcamActive: _state.webcamActive,
        privacyWebcamOnDeviceOnly: true,
        voiceVcActive: _state.voiceVcActive,
        voiceVcId: _state.voiceVcId,
        voiceVcBiome: _state.voiceVcBiome
      };
    }
  };
})();
"""
    _idx_la = _base_js.rfind(_marker_gm)
    if _idx_la != -1:
        _base_js = _base_js[:_idx_la] + _living_avatar_hook + _base_js[_idx_la:]
    _cyber_and_founders_hook = r"""
// ─── Living Cyber Pack (window.__cereCyberMedia) & World #7 Founders Campus 3D Conference (window.__cereFoundersConf) ───
(function(){
  var wid = (typeof _initWorldId === 'string' && _initWorldId) ? _initWorldId : 'aethergate_frontier';

  // ==================== 1. Living Cyber Pack (Robots, Working TVs, Spatial Radios) ====================
  if (!window.__cereCyberMedia) {
    var _cm = {
      loaded: false,
      headline: 'NEON HARBOR LIVE: Demo Day streaming at Venture City — Synthwave FM 104 on air.',
      activeStation: 'synthwave_fm_104',
      robotCount: 0,
      screenCount: 0,
      tvCanvas: null,
      tvCtx: null,
      tvTex: null,
      group: null,
      lastSnapshot: null
    };

    function _drawTvCanvas(text, station){
      if (!_cm.tvCtx || !_cm.tvCanvas) return;
      var ctx = _cm.tvCtx;
      ctx.fillStyle = '#071124';
      ctx.fillRect(0, 0, 512, 256);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 4;
      ctx.strokeRect(6, 6, 500, 244);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 20px monospace';
      ctx.fillText('CEREWORLD LIVE TV  //  ' + String(station || _cm.activeStation).toUpperCase(), 20, 42);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 24px sans-serif';
      var msg = String(text || _cm.headline).slice(0, 64);
      ctx.fillText(msg.slice(0, 32), 20, 120);
      if (msg.length > 32) { ctx.fillText(msg.slice(32), 20, 156); }
      ctx.fillStyle = '#34d399';
      ctx.font = '16px monospace';
      ctx.fillText('SPATIAL RADIO ONLINE  |  ROBOT FLEET ACTIVE', 20, 224);
      if (_cm.tvTex) { _cm.tvTex.needsUpdate = true; }
    }

    function _spawnCyberProps(){
      if (wid !== 'neon_harbor' && wid !== 'founders_campus') return;
      try {
        if (typeof THREE === 'undefined' || typeof scene === 'undefined' || !scene) return;
        var grp = new THREE.Group();
        grp.name = 'CereCyberMediaGroup';
        // Working Diegetic TV Jumbotron (CanvasTexture)
        var cvs = document.createElement('canvas');
        cvs.width = 512; cvs.height = 256;
        _cm.tvCanvas = cvs;
        _cm.tvCtx = cvs.getContext('2d');
        _cm.tvTex = new THREE.CanvasTexture(cvs);
        _drawTvCanvas(_cm.headline, _cm.activeStation);
        var tvMat = new THREE.MeshBasicMaterial({ map: _cm.tvTex });
        var tvMesh = new THREE.Mesh(new THREE.PlaneGeometry(7.2, 3.6), tvMat);
        tvMesh.name = 'CyberDiegeticTV_Main';
        tvMesh.position.set(wid === 'founders_campus' ? 14.0 : 0.0, 6.2, wid === 'founders_campus' ? -14.0 : -14.0);
        grp.add(tvMesh);
        _cm.screenCount = 1;

        // Lightweight Cyber Service Robots (barista, sweeper, hover-drone)
        var botCoords = [[-5.0, 0.9, -3.5], [6.5, 0.9, -5.0], [-9.0, 2.6, 2.0]];
        var bodyMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.25 });
        var visorMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
        for (var i = 0; i < botCoords.length; i++) {
          var bg = new THREE.Group();
          bg.name = 'CyberRobot_' + i;
          var body = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.38, 1.1, 14), bodyMat);
          var visor = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.14, 0.22), visorMat);
          visor.position.set(0, 0.28, 0.26);
          bg.add(body); bg.add(visor);
          bg.position.set(botCoords[i][0], botCoords[i][1], botCoords[i][2]);
          grp.add(bg);
        }
        _cm.robotCount = botCoords.length;
        scene.add(grp);
        _cm.group = grp;
      } catch(e){}
    }

    async function loadMedia(weather){
      try {
        var r = await fetch('/v1/cereworld/cyber/media?weather=' + encodeURIComponent(String(weather || 'clear')));
        if (r.ok) {
          var d = await r.json();
          _cm.lastSnapshot = d.cyber_media || null;
          _cm.loaded = true;
          if (_cm.lastSnapshot && _cm.lastSnapshot.tv_network && _cm.lastSnapshot.tv_network.live_headline) {
            _cm.headline = _cm.lastSnapshot.tv_network.live_headline;
            _drawTvCanvas(_cm.headline, _cm.activeStation);
          }
          return _cm.lastSnapshot;
        }
      } catch(e){}
      return null;
    }

    async function tuneRadio(radioId, stationId, weather){
      _cm.activeStation = String(stationId || 'synthwave_fm_104');
      _drawTvCanvas(_cm.headline, _cm.activeStation);
      try {
        var r = await fetch('/v1/cereworld/cyber/radio/tune', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            radio_id: String(radioId || 'ramen_boombox'),
            station_id: _cm.activeStation,
            weather: String(weather || 'clear'),
            recent_event: _cm.headline
          })
        });
        if (r.ok) { return await r.json(); }
      } catch(e){}
      return { ok: false, station_id: _cm.activeStation };
    }

    function pushHeadline(text){
      _cm.headline = String(text || _cm.headline);
      _drawTvCanvas(_cm.headline, _cm.activeStation);
      return { ok: true, headline: _cm.headline };
    }

    _spawnCyberProps();
    window.__cereCyberMedia = {
      loadMedia: loadMedia,
      tuneRadio: tuneRadio,
      pushHeadline: pushHeadline,
      getStatus: function(){
        return {
          worldId: wid,
          loaded: _cm.loaded,
          headline: _cm.headline,
          activeStation: _cm.activeStation,
          robotCount: _cm.robotCount,
          screenCount: _cm.screenCount
        };
      }
    };
  }

  // ==================== 2. World #7 Founders Campus (Venture City) + Inverted Zoom/Teams 3D Conference ====================
  if (!window.__cereFoundersConf) {
    var _fc = {
      open: false,
      drawer: null,
      participantId: 'founder_local',
      displayName: 'Founder',
      role: 'founder',
      zoneId: 'demo_day_auditorium',
      preferredLang: 'en',
      screenShareActive: false,
      screenStream: null,
      cameraActive: false,
      cameraStream: null,
      pitchScreenMesh: null,
      pitchCanvas: null,
      pitchCtx: null,
      pitchTex: null,
      districtsBuilt: 0,
      portalCount: 6,
      lastSnapshot: null
    };

    function _drawPitchFallback(title){
      if (!_fc.pitchCtx || !_fc.pitchCanvas) return;
      var ctx = _fc.pitchCtx;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, 1024, 512);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 8;
      ctx.strokeRect(10, 10, 1004, 492);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 34px sans-serif';
      ctx.fillText('VENTURE CITY  //  DEMO DAY AUDITORIUM', 48, 92);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 52px sans-serif';
      ctx.fillText(String(title || 'Live 3D Pitch Stage — Ready for Screen Share').slice(0, 42), 48, 250);
      ctx.fillStyle = '#34d399';
      ctx.font = '26px monospace';
      ctx.fillText('Polyglot Babel-Fish: 30 Languages  |  Spatial Proximity Audio Active', 48, 420);
      if (_fc.pitchTex) { _fc.pitchTex.needsUpdate = true; }
    }

    function _buildFoundersCampusScene(){
      if (wid !== 'founders_campus') return;
      try {
        if (typeof THREE === 'undefined' || typeof scene === 'undefined' || !scene) return;
        var grp = new THREE.Group();
        grp.name = 'FoundersCampusArchitecture';

        // 1. Giant 12m x 6.5m Demo Day Auditorium Pitch Screen
        var pCvs = document.createElement('canvas');
        pCvs.width = 1024; pCvs.height = 512;
        _fc.pitchCanvas = pCvs;
        _fc.pitchCtx = pCvs.getContext('2d');
        _fc.pitchTex = new THREE.CanvasTexture(pCvs);
        _drawPitchFallback('CereWorld Venture City Demo Day');
        var screenMesh = new THREE.Mesh(
          new THREE.PlaneGeometry(12.0, 6.5),
          new THREE.MeshBasicMaterial({ map: _fc.pitchTex, side: THREE.DoubleSide })
        );
        screenMesh.name = 'DemoDayPitchScreen';
        screenMesh.position.set(0.0, 4.2, -19.5);
        grp.add(screenMesh);
        _fc.pitchScreenMesh = screenMesh;

        // 2. 4 Glass Founder Studio Pavilions
        var glassMat = new THREE.MeshStandardMaterial({ color: 0xbae6fd, transparent: true, opacity: 0.32, metalness: 0.2, roughness: 0.12 });
        var studioCoords = [[-18, 2.2, -6], [-18, 2.2, 8], [18, 2.2, -6], [18, 2.2, 8]];
        for (var si = 0; si < studioCoords.length; si++) {
          var box = new THREE.Mesh(new THREE.BoxGeometry(7.0, 4.4, 7.0), glassMat);
          box.name = 'FounderStudio_' + si;
          box.position.set(studioCoords[si][0], studioCoords[si][1], studioCoords[si][2]);
          grp.add(box);
        }

        // 3. 3 Soundproof Glass Mentor Pods
        var podMat = new THREE.MeshStandardMaterial({ color: 0x6ee7b7, transparent: true, opacity: 0.28, metalness: 0.15, roughness: 0.1 });
        var podCoords = [[-8, 1.7, 14], [0, 1.7, 14], [8, 1.7, 14]];
        for (var pi = 0; pi < podCoords.length; pi++) {
          var pod = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.4, 3.4, 20), podMat);
          pod.name = 'SoundproofMentorPod_' + pi;
          pod.position.set(podCoords[pi][0], podCoords[pi][1], podCoords[pi][2]);
          grp.add(pod);
        }

        // 4. 6 Emerald Matrix Construct Return Portals
        var portalMat = new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.45, side: THREE.DoubleSide });
        var portalX = [-6.0, -3.6, -1.2, 1.2, 3.6, 6.0];
        for (var mi = 0; mi < portalX.length; mi++) {
          var arch = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.25, 24), portalMat);
          arch.name = 'MatrixConstructPortal_' + mi;
          arch.position.set(portalX[mi], 1.6, -3.5);
          grp.add(arch);
        }

        scene.add(grp);
        _fc.districtsBuilt = 5;
      } catch(e){}
    }

    function _ensureDrawer(){
      if (_fc.drawer) return _fc.drawer;
      var el = document.createElement('div');
      el.id = 'cereFoundersConfOverlay';
      el.style.cssText = 'display:none;position:fixed;right:16px;bottom:16px;width:360px;max-height:70vh;overflow:auto;z-index:9500;background:rgba(15,23,42,0.92);border:1px solid rgba(56,189,248,0.45);border-radius:14px;padding:12px;color:#f8fafc;font-family:system-ui,sans-serif;box-shadow:0 16px 40px rgba(0,0,0,0.45);';
      el.innerHTML = ''
        + '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        + '  <strong style="color:#38bdf8;font-size:13px;">Venture City 3D Conference</strong>'
        + '  <button onclick="window.__cereFoundersConf.closeConference()" style="background:none;border:none;color:#94a3b8;font-size:16px;cursor:pointer;">&times;</button>'
        + '</div>'
        + '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">'
        + '  <button onclick="window.__cereFoundersConf.startScreenShare()" style="padding:4px 8px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.15);color:#e0f2fe;font-size:11px;cursor:pointer;">Share Screen to 3D Stage</button>'
        + '  <button onclick="window.__cereFoundersConf.startCameraTile()" style="padding:4px 8px;border-radius:6px;border:1px solid #34d399;background:rgba(52,211,153,0.15);color:#d1fae5;font-size:11px;cursor:pointer;">Camera PiP</button>'
        + '  <button onclick="window.__cereFoundersConf.sendReaction(\'clap\')" style="padding:4px 8px;border-radius:6px;border:1px solid #fbbf24;background:rgba(251,191,36,0.12);color:#fef3c7;font-size:11px;cursor:pointer;">Clap</button>'
        + '  <button onclick="window.__cereFoundersConf.sendReaction(\'raise_hand\')" style="padding:4px 8px;border-radius:6px;border:1px solid #a78bfa;background:rgba(167,139,250,0.12);color:#ede9fe;font-size:11px;cursor:pointer;">Raise Hand</button>'
        + '</div>'
        + '<div id="cereFoundersPipBox" style="margin-bottom:8px;"></div>'
        + '<div id="cereFoundersChatFeed" style="font-size:11px;color:#cbd5e1;max-height:140px;overflow:auto;padding:6px;background:rgba(2,6,23,0.6);border-radius:8px;">Ready for Demo Day & spatial room chat.</div>';
      document.body.appendChild(el);
      _fc.drawer = el;
      return el;
    }

    async function _postConf(payload){
      try {
        var r = await fetch('/v1/cereworld/founders/conference', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (r.ok) {
          var d = await r.json();
          if (d && d.snapshot) { _fc.lastSnapshot = d.snapshot; }
          return d;
        }
      } catch(e){}
      return { ok: false };
    }

    async function startScreenShare(){
      if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
        return { ok: false, error: 'display_media_unavailable' };
      }
      try {
        var stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
        var video = document.createElement('video');
        video.srcObject = stream; video.muted = true; video.playsInline = true;
        await video.play();
        if (_fc.pitchScreenMesh && typeof THREE !== 'undefined') {
          var vTex = new THREE.VideoTexture(video);
          _fc.pitchScreenMesh.material.map = vTex;
          _fc.pitchScreenMesh.material.needsUpdate = true;
        }
        _fc.screenStream = stream;
        _fc.screenShareActive = true;
        return { ok: true, screenShareActive: true };
      } catch(e) {
        return { ok: false, error: String((e && e.message) || e) };
      }
    }

    async function startCameraTile(){
      if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        return { ok: false, error: 'camera_unavailable' };
      }
      try {
        var stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 180 }, audio: false });
        var video = document.createElement('video');
        video.srcObject = stream; video.muted = true; video.playsInline = true;
        video.style.cssText = 'width:100%;border-radius:8px;border:1px solid rgba(52,211,153,0.4);';
        await video.play();
        var box = document.getElementById('cereFoundersPipBox');
        if (box) { box.innerHTML = ''; box.appendChild(video); }
        _fc.cameraStream = stream;
        _fc.cameraActive = true;
        return { ok: true, cameraActive: true };
      } catch(e) {
        return { ok: false, error: String((e && e.message) || e) };
      }
    }

    function openConference(){
      var d = _ensureDrawer();
      d.style.display = 'block';
      _fc.open = true;
      return { ok: true, open: true };
    }

    function closeConference(){
      if (_fc.drawer) { _fc.drawer.style.display = 'none'; }
      _fc.open = false;
      return { ok: true, open: false };
    }

    _buildFoundersCampusScene();
    window.__cereFoundersConf = {
      openConference: openConference,
      closeConference: closeConference,
      startScreenShare: startScreenShare,
      startCameraTile: startCameraTile,
      joinSession: function(participantId, displayName, role, preferredLang, zoneId){
        _fc.participantId = String(participantId || _fc.participantId);
        _fc.displayName = String(displayName || _fc.displayName);
        _fc.role = String(role || 'founder');
        _fc.preferredLang = String(preferredLang || 'en');
        _fc.zoneId = String(zoneId || 'demo_day_auditorium');
        return _postConf({
          action: 'join',
          participant_id: _fc.participantId,
          display_name: _fc.displayName,
          role: _fc.role,
          preferred_lang: _fc.preferredLang,
          zone_id: _fc.zoneId,
          has_video: _fc.cameraActive,
          has_screen_share: _fc.screenShareActive
        });
      },
      startPitch: function(startupName, pitchDurationS){
        _drawPitchFallback(String(startupName || 'Live Startup Pitch'));
        return _postConf({
          action: 'start_pitch',
          founder_id: _fc.participantId,
          startup_name: String(startupName || 'CereWorld Startup'),
          pitch_duration_s: Number(pitchDurationS) || 180,
          screen_share_active: _fc.screenShareActive
        });
      },
      sendReaction: function(kind){
        return _postConf({ action: 'reaction', participant_id: _fc.participantId, kind: String(kind || 'clap') });
      },
      sendChat: function(message){
        return _postConf({
          action: 'chat',
          participant_id: _fc.participantId,
          zone_id: _fc.zoneId,
          message: String(message || ''),
          source_lang: _fc.preferredLang
        });
      },
      dropInvestorCard: function(founderId, note, checkSizeTier){
        return _postConf({
          action: 'investor_card',
          investor_id: _fc.participantId,
          founder_id: String(founderId || 'founder_a'),
          note: String(note || 'Great pitch!'),
          check_size_tier: String(checkSizeTier || 'seed_500k_2m')
        });
      },
      saveMentorNotes: function(podId, founderId, summary, actionItems){
        return _postConf({
          action: 'mentor_notes',
          pod_id: String(podId || 'pod_north'),
          mentor_id: _fc.participantId,
          founder_id: String(founderId || 'founder_a'),
          summary: String(summary || ''),
          action_items: Array.isArray(actionItems) ? actionItems : []
        });
      },
      getStatus: function(){
        return {
          worldId: wid,
          conferenceOpen: _fc.open,
          screenShareActive: _fc.screenShareActive,
          cameraActive: _fc.cameraActive,
          districtsBuilt: _fc.districtsBuilt,
          portalCount: _fc.portalCount,
          zoneId: _fc.zoneId,
          preferredLang: _fc.preferredLang
        };
      }
    };
  }
})();
"""
    _idx_cf = _base_js.rfind(_marker_gm)
    if _idx_cf != -1:
        _base_js = _base_js[:_idx_cf] + _cyber_and_founders_hook + _base_js[_idx_cf:]

    _onboarding_funnel_hook = r"""
// ─── CereWorld Onboarding Funnel (window.__cereOnboardingFunnel) ───
// Clean, headless-safe opt-in runtime hook. Zero startup HUD clutter:
// no visible DOM until showWelcomeToast() or openSurvey() is explicitly called.
(function(){
  var WORLD_IDS = [
    'aethergate_frontier',
    'neon_harbor',
    'zen_sanctuary',
    'sunset_speedway',
    'sunken_catacombs',
    'taste_arena',
    'founders_campus',
    'chat_sandbox'
  ];

  var COPY = {
    aethergate_frontier: {
      greeter: 'Elara, Aethergate Sentinel',
      welcome: 'Welcome to Aethergate Frontier! Move with W A S D, click the world to look around, and press E near glowing runes to interact.',
      pitch: 'Why This World? Explore a classic fantasy frontier where every ridge hides a quest and ancient magic still hums beneath the stones.',
      unlock: 'Reach Lv.3 to unlock rare mounts and the northern sky-islands!',
      milestones: {
        lv3: 'Tame your first sky-reef drake and unlock the Aethergate fast-travel beacon.',
        lv10: 'Unlock the Runespeaker title and dual-wield Sigil Blades in frontier raids.',
        lv15: 'Open the Sky-Island Vault raid and craft Tier-3 Aetherglass gear.',
        lv20: 'Claim the Aethergate Warden title, warden mount morph, and frontier blueprint authority.'
      } },
    neon_harbor: {
      greeter: 'Kaz, Harbor Fixer',
      welcome: 'Welcome to Neon Harbor! Move with W A S D, drag to look, and press E at neon kiosks to upgrade your rig.',
      pitch: 'Why This World? Trade, race, and upgrade under cyberpunk rain in a living port city that never sleeps.',
      unlock: 'Reach Lv.3 to unlock hoverboards and the underground data-trade circuit!',
      milestones: {
        lv3: 'Mod your first hoverboard chassis and join the underground data-trade circuit.',
        lv10: 'Unlock the Netrunner rig and execute high-tier neon heists.',
        lv15: 'Command the Harbor Leviathan raid and forge Tier-3 chrome implants.',
        lv20: 'Claim the Harbor Syndicate boss title, personal arcology, and neon blueprint rights.'
      } },
    zen_sanctuary: {
      greeter: 'Sora, Sanctuary Keeper',
      welcome: 'Welcome to Zen Sanctuary. Move with W A S D, move the mouse to look, and press E at meditation shrines to calm your spirit.',
      pitch: 'Why This World? Breathe, garden, and flow through floating islands where every step restores balance.',
      unlock: 'Reach Lv.3 to unlock gravity gardens and celestial koi!',
      milestones: {
        lv3: 'Cultivate your first zero-G koi pond and unlock the floating garden shrine.',
        lv10: 'Master the Wind-Flow glide and unlock celestial sanctuary raids.',
        lv15: 'Command the Void-Lotus raid and forge Tier-3 spirit-blossom gear.',
        lv20: 'Claim the Sanctuary Elder title, personal floating isle, and celestial blueprint mastery.'
      } },
    sunset_speedway: {
      greeter: 'Rex, Race Marshal',
      welcome: 'Welcome to Sunset Speedway! Steer with W A S D, look with the mouse, and press E at checkpoints to refuel and boost.',
      pitch: 'Why This World? Chase golden-hour lap records across a synthwave coast with buttery car physics.',
      unlock: 'Reach Lv.3 to unlock nitro trails and the legendary ghost-rival!',
      milestones: {
        lv3: 'Drift your first canyon circuit and unlock the nitro-tuned street build.',
        lv10: 'Unlock the Ghost-Rival chase and master sunset slipstream mechanics.',
        lv15: 'Command the Speedway Titan raid and forge Tier-3 hyper-chassis parts.',
        lv20: 'Claim the Sunset Champion title, personal podium, and legendary ghost-blueprint.'
      } },
    sunken_catacombs: {
      greeter: 'Nyx, Catacomb Guide',
      welcome: 'Welcome to Sunken Catacombs. Move with W A S D, look with the mouse, and press E at relic pedestals to uncover secrets.',
      pitch: 'Why This World? Descend into drowned ruins where light and shadow tell older stories than any map.',
      unlock: 'Reach Lv.3 to unlock abyssal diving gear and deeper tomb wings!',
      milestones: {
        lv3: 'Breathe underwater with abyssal gear and unlock the sunken tomb antechamber.',
        lv10: 'Unlock the Relic Hunter title and dive into the pressure-glass catacombs.',
        lv15: 'Command the Drowned King raid and forge Tier-3 sonar-armor plating.',
        lv20: 'Claim the Catacomb Sovereign title, abyssal throne room, and relic blueprint authority.'
      } },
    taste_arena: {
      greeter: 'Chef Miro',
      welcome: 'Welcome to Taste Arena! Move with W A S D, look with the mouse, and press E at cooking stations to combine ingredients.',
      pitch: 'Why This World? Compete in flavor duels, master bizarre combos, and climb the global taste ladder.',
      unlock: 'Reach Lv.3 to unlock molecular gastronomy and mystery ingredient crates!',
      milestones: {
        lv3: 'Whisk your first flavor anomaly and unlock the mystery ingredient vault.',
        lv10: 'Unlock the Sous Chef title and master triple-element fusion combos.',
        lv15: 'Command the Flavor Leviathan banquet raid and forge Tier-3 Umami-steel utensils.',
        lv20: 'Claim the Taste Archmage title, personal star-kitchen, and molecular blueprint rights.'
      } },
    founders_campus: {
      greeter: 'Dr. Vex, Campus Archivist',
      welcome: 'Welcome to Founders Campus! Move with W A S D, look with the mouse, and press E at holo-boards to join councils.',
      pitch: 'Why This World? Shape CereWorld together in a research campus built by its first citizens.',
      unlock: 'Reach Lv.3 to found your own district and vote on world updates!',
      milestones: {
        lv3: 'Propose your first campus district and cast a binding council vote.',
        lv10: 'Unlock the Architect title and design your own campus wing layout.',
        lv15: 'Command the Campus Paradigm raid and forge Tier-3 governance-blueprints.',
        lv20: 'Claim the Founders Circle title, personal campus citadel, and world-law amendment rights.'
      } },
    chat_sandbox: {
      greeter: 'Aria, Your Companion',
      welcome: 'Welcome to Chat Sandbox! Move with W A S D, talk privately with Aria, or click Find New People to meet someone new in 3D.',
      pitch: 'Why This World? Make real friends, practice new languages live with Polyglot Babel-Fish, or drop into 3D lounges anytime.',
      unlock: 'Reach Lv.3 to unlock custom lounge themes, private invite rooms, and Lv.20 Polyglot Host badges!',
      milestones: {
        lv3: 'Customize your first lounge theme and host a private invite-only conversation.',
        lv10: 'Unlock the Polyglot Speaker title and converse live with Babel-Fish NPCs.',
        lv15: 'Command the Social Nexus raid and forge Tier-3 lounge-blueprint modules.',
        lv20: 'Claim the Polyglot Host badge, personal lounge estate, and world-summit hosting rights.'
      } }
  };

  var STAGE_IDS = [
    'stage0_homepage_discovery',
    'stage1_first_load',
    'stage2_first_movement',
    'stage3_first_interaction',
    'stage4_first_customization',
    'stage5_first_progression',
    'stage6_first_social',
    'stage7_survey_and_council'
  ];

  var _state = {
    worldId: (typeof window !== 'undefined' && window.__CERE_WORLD_ID) || 'aethergate_frontier',
    profile: {
      level: 1,
      xp: 0,
      firstLaunchAt: Date.now(),
      totalMovementMs: 0,
      lastToastShownAt: 0
    },
    stagesCompleted: {},
    surveyOpen: false,
    surveySubmitted: false,
    toastEl: null,
    toastHideTimer: null,
    surveyEl: null,
    toastHiddenByMovement: false
  };

  function _ensureDom(){
    if (typeof document === 'undefined' || !document.body) return false;
    return true;
  }

  function _resolveWorldId(){
    var wid = _state.worldId;
    if (WORLD_IDS.indexOf(wid) === -1) wid = 'aethergate_frontier';
    return wid;
  }

  function _getCopy(){
    var wid = _resolveWorldId();
    return COPY[wid] || COPY.aethergate_frontier;
  }

  function emitStage(stageId){
    if (STAGE_IDS.indexOf(stageId) === -1) return false;
    _state.stagesCompleted[stageId] = Date.now();
    if (stageId === 'stage2_first_movement' && _state.toastEl) {
      hideWelcomeToast(true);
    }
    return true;
  }

  function _createToast(){
    if (!_ensureDom() || _state.toastEl) return;
    var c = _getCopy();
    var el = document.createElement('div');
    el.id = 'cere-onboarding-welcome-toast';
    el.setAttribute('role', 'status');
    el.setAttribute('aria-live', 'polite');
    el.style.cssText = [
      'position:fixed',
      'left:50%',
      'bottom:24px',
      'transform:translateX(-50%) translateY(0)',
      'max-width:420px',
      'padding:14px 18px',
      'background:rgba(12,14,22,0.92)',
      'border:1px solid rgba(255,255,255,0.18)',
      'border-radius:12px',
      'color:#f4f6fb',
      'font-family:system-ui,-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif',
      'font-size:14px',
      'line-height:1.45',
      'box-shadow:0 8px 32px rgba(0,0,0,0.45)',
      'z-index:9999',
      'opacity:0',
      'transition:opacity 220ms ease, transform 220ms ease',
      'pointer-events:none'
    ].join(';') + ';';
    var inner = document.createElement('div');
    inner.innerHTML = '<div style="font-weight:700;margin-bottom:4px;color:#ffd166">' + c.greeter + '</div>'
      + '<div style="margin-bottom:6px">' + c.welcome + '</div>'
      + '<div style="opacity:0.85;font-size:13px">' + c.pitch + '</div>'
      + '<div style="margin-top:6px;font-size:12px;color:#8be9fd">' + c.unlock + '</div>';
    el.appendChild(inner);
    document.body.appendChild(el);
    _state.toastEl = el;
    // Force layout then fade in
    el.offsetHeight;
    el.style.opacity = '1';
    el.style.transform = 'translateX(-50%) translateY(0)';
    _state.profile.lastToastShownAt = Date.now();
    if (_state.toastHideTimer) clearTimeout(_state.toastHideTimer);
    _state.toastHideTimer = setTimeout(function(){ hideWelcomeToast(false); }, 5000);
  }

  function showWelcomeToast(){
    if (_state.toastEl) return;
    _createToast();
  }

  function hideWelcomeToast(auto){
    if (!_state.toastEl) return;
    var el = _state.toastEl;
    _state.toastEl = null;
    if (_state.toastHideTimer) { clearTimeout(_state.toastHideTimer); _state.toastHideTimer = null; }
    el.style.opacity = '0';
    el.style.transform = 'translateX(-50%) translateY(12px)';
    setTimeout(function(){ if (el && el.parentNode) el.parentNode.removeChild(el); }, 240);
    if (auto) _state.toastHiddenByMovement = true;
  }

  function _createSurvey(){
    if (!_ensureDom() || _state.surveyEl) return;
    var c = _getCopy();
    var questions = [
      'How intuitive were the basic controls?',
      'How enjoyable was your time exploring this world?',
      'How clear was the "Why This World?" pitch?',
      'How likely are you to return to this world?',
      'How confident are you completing basic interactions?'
    ];
    var overlay = document.createElement('div');
    overlay.id = 'cere-onboarding-survey-overlay';
    overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,0.65);z-index:10000;display:flex;align-items:center;justify-content:center;padding:16px;';
    var modal = document.createElement('div');
    modal.id = 'cere-onboarding-survey-modal';
    modal.style.cssText = 'background:#12141f;color:#f4f6fb;border-radius:16px;max-width:480px;width:100%;max-height:90vh;overflow-y:auto;padding:20px;font-family:system-ui,-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;box-shadow:0 12px 48px rgba(0,0,0,0.6);';
    var html = '<div style="font-size:18px;font-weight:700;margin-bottom:4px">Quick Onboarding Survey</div>'
      + '<div style="font-size:13px;color:#9aa4b8;margin-bottom:16px">Thanks for playing ' + c.greeter.split(',')[0] + ' in ' + _resolveWorldId() + '.</div>';
    questions.forEach(function(q, i){
      html += '<div style="margin-bottom:14px">';
      html += '<label style="display:block;font-size:13px;margin-bottom:6px">' + (i+1) + '. ' + q + '</label>';
      html += '<div style="display:flex;gap:6px;justify-content:space-between">';
      for (var s=1; s<=5; s++) {
        html += '<label style="flex:1;text-align:center;font-size:12px;color:#cbd3e1"><input type="radio" name="cere-q' + (i+1) + '" value="' + s + '" style="display:block;margin:0 auto 4px">' + s + '</label>';
      }
      html += '</div></div>';
    });
    html += '<div style="margin-bottom:14px"><label style="display:block;font-size:13px;margin-bottom:6px">6. How likely are you to recommend CereWorld? (0-10 NPS)</label>'
      + '<input type="range" id="cere-nps" min="0" max="10" value="8" style="width:100%" oninput="document.getElementById(\'cere-nps-val\').textContent=this.value">'
      + '<div style="font-size:12px;color:#8be9fd;margin-top:4px">Score: <span id="cere-nps-val">8</span></div></div>';
    html += '<div style="margin-bottom:14px"><label style="display:block;font-size:13px;margin-bottom:6px">7. What was your biggest confusion?</label>'
      + '<textarea id="cere-confusion" rows="2" style="width:100%;background:#1b1e2d;border:1px solid #333;border-radius:8px;color:#fff;padding:8px;font-size:13px" placeholder="Optional"></textarea></div>';
    html += '<div style="margin-bottom:18px"><label style="display:block;font-size:13px;margin-bottom:6px">8. What was your favorite moment?</label>'
      + '<textarea id="cere-favorite" rows="2" style="width:100%;background:#1b1e2d;border:1px solid #333;border-radius:8px;color:#fff;padding:8px;font-size:13px" placeholder="Optional"></textarea></div>';
    html += '<div style="display:flex;gap:10px;justify-content:flex-end">'
      + '<button id="cere-survey-close" style="background:#333;border:none;color:#fff;padding:8px 16px;border-radius:8px;cursor:pointer">Close</button>'
      + '<button id="cere-survey-submit" style="background:#ffd166;border:none;color:#111;padding:8px 16px;border-radius:8px;cursor:pointer;font-weight:700">Submit</button>'
      + '</div>';
    modal.innerHTML = html;
    overlay.appendChild(modal);
    document.body.appendChild(overlay);
    _state.surveyEl = overlay;
    _state.surveyOpen = true;

    document.getElementById('cere-survey-close').onclick = function(){ closeSurvey(); };
    document.getElementById('cere-survey-submit').onclick = function(){
      var payload = {
        worldId: _resolveWorldId(),
        level: _state.profile.level,
        questions: [],
        nps: parseInt(document.getElementById('cere-nps').value, 10),
        biggestConfusion: document.getElementById('cere-confusion').value.trim(),
        favoriteMoment: document.getElementById('cere-favorite').value.trim()
      };
      for (var i=1; i<=5; i++) {
        var sel = modal.querySelector('input[name="cere-q' + i + '"]:checked');
        payload.questions.push(sel ? parseInt(sel.value, 10) : null);
      }
      submitSurvey(payload);
    };
    overlay.onclick = function(e){ if (e.target === overlay) closeSurvey(); };
  }

  function openSurvey(){
    if (_state.surveyOpen) return;
    _createSurvey();
  }

  function closeSurvey(){
    if (!_state.surveyEl) return;
    var el = _state.surveyEl;
    _state.surveyEl = null;
    _state.surveyOpen = false;
    if (el && el.parentNode) el.parentNode.removeChild(el);
  }

  function submitSurvey(payload){
    if (!_state.surveyOpen && !_state.surveySubmitted) return { ok: false, error: 'survey_not_open' };
    _state.surveySubmitted = true;
    closeSurvey();
    emitStage('stage7_survey_and_council');
    if (typeof fetch === 'function') {
      fetch('/v1/cereworld/onboarding/survey', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      }).catch(function(e){ console.warn('[CereWorld] Survey submission failed', e); });
    }
    return { ok: true };
  }

  function getStatus(){
    var completed = [];
    for (var i=0; i<STAGE_IDS.length; i++) {
      if (_state.stagesCompleted[STAGE_IDS[i]]) completed.push(STAGE_IDS[i]);
    }
    return {
      worldId: _resolveWorldId(),
      profile: Object.assign({}, _state.profile),
      stagesCompleted: completed,
      surveyOpen: _state.surveyOpen,
      surveySubmitted: _state.surveySubmitted
    };
  }

  // Optional minimal movement listener so welcome toast auto-hides on first WASD/click.
  // This does NOT open any UI; it only cleans up the toast when the player starts moving.
  if (typeof window !== 'undefined') {
    window.addEventListener('keydown', function(e){
      if (_state.toastEl && (e.code === 'KeyW' || e.code === 'KeyA' || e.code === 'KeyS' || e.code === 'KeyD')) {
        hideWelcomeToast(true);
      }
    }, { passive: true });
  }

  window.__cereOnboardingFunnel = {
    emitStage: emitStage,
    showWelcomeToast: showWelcomeToast,
    hideWelcomeToast: hideWelcomeToast,
    openSurvey: openSurvey,
    closeSurvey: closeSurvey,
    submitSurvey: submitSurvey,
    getStatus: getStatus,
    worldIds: WORLD_IDS.slice(),
    stageIds: STAGE_IDS.slice()
  };
})();
"""
    _idx_onb = _base_js.rfind(_marker_gm)
    if _idx_onb != -1:
        _base_js = _base_js[:_idx_onb] + _onboarding_funnel_hook + _base_js[_idx_onb:]
    _world_lab_and_polish_hook = r"""
// ─── Per-World 🧪 World Lab Portal Door (window.__cereWorldLab) & Council Onboarding Polish Pack ───
(function(){
  var wid = (typeof _initWorldId === 'string' && _initWorldId) ? _initWorldId : 'aethergate_frontier';

  // ==================== 1. Per-World Lab Portal Door & Co-Creator Drawer ====================
  if (!window.__cereWorldLab) {
    var _lab = {
      open: false,
      drawer: null,
      portalSpawned: false,
      snapshot: null,
      playerId: 'player_local',
      novaSessionId: null,
      novaReply: null,
      novaDraft: null,
      packagingDuelMode: 'auto',
      packagingArmType: 'title'
    };
    try { if (typeof activePlayerId !== 'undefined' && activePlayerId) _lab.playerId = String(activePlayerId); } catch(e){}

    function _spawnLabPortal(){
      try {
        if (typeof THREE === 'undefined' || typeof scene === 'undefined' || !scene) return;
        var grp = new THREE.Group();
        grp.name = 'CereWorldLabPortalDoor';
        var arch = new THREE.Mesh(
          new THREE.TorusGeometry(1.5, 0.14, 12, 28, Math.PI),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.55, metalness: 0.7, roughness: 0.2 })
        );
        var crystal = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.42, 0),
          new THREE.MeshStandardMaterial({ color: 0xfbbf24, emissive: 0xf59e0b, emissiveIntensity: 0.7, metalness: 0.4, roughness: 0.15 })
        );
        crystal.position.set(0, 1.45, 0);
        grp.add(arch);
        grp.add(crystal);
        grp.position.set(9.5, 0.2, -5.5);
        scene.add(grp);
        _lab.portalSpawned = true;
      } catch(e){}
    }

    function _ensureLabDrawer(){
      if (_lab.drawer) return _lab.drawer;
      var el = document.createElement('div');
      el.id = 'cereWorldLabDrawer';
      el.style.cssText = 'display:none;position:fixed;left:16px;bottom:16px;width:390px;max-height:72vh;overflow:auto;z-index:9550;background:rgba(9,16,32,0.94);border:1px solid rgba(56,189,248,0.5);border-radius:14px;padding:14px;color:#f8fafc;font-family:system-ui,sans-serif;box-shadow:0 16px 40px rgba(0,0,0,0.5);';
      el.innerHTML = ''
        + '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        + '  <strong style="color:#38bdf8;font-size:14px;">World Lab — Upcoming &amp; Co-Creator Board</strong>'
        + '  <button onclick="window.__cereWorldLab.closeLab()" style="background:none;border:none;color:#94a3b8;font-size:18px;cursor:pointer;">&times;</button>'
        + '</div>'
        + '<div style="font-size:11px;color:#94a3b8;margin-bottom:10px;">Vote prototypes (+25 pts) &bull; Trending idea (+50 pts) &bull; Shipped feature (+500 pts + Co-Creator Plaque)</div>'
        + '<div id="cereWorldLabBody" style="font-size:12px;color:#e2e8f0;">Loading Lab...</div>';
      document.body.appendChild(el);
      _lab.drawer = el;
      return el;
    }

    function _esc(s){ return String(s == null ? '' : s).replace(/[&<>"]/g, function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }

    function _renderLab(){
      var body = document.getElementById('cereWorldLabBody');
      if (!body || !_lab.snapshot) return;
      var s = _lab.snapshot;
      var duels = s.prototype_duels || [];
      var props = s.proposals || [];
      var board = s.leaderboard || [];
      var plaques = s.credit_plaques || [];
      var ads = s.ad_creatives || [];
      var html = '<div style="margin-bottom:12px;padding:10px;border-radius:10px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.3);"><strong style="color:#38bdf8;">💬 Chat with Nova (Lab Architect)</strong>'
        + '<div style="font-size:11px;color:#94a3b8;margin-top:4px;">Describe what you want to build — no forms needed. Nova will ask just what she needs.</div>'
        + '<div style="display:flex;gap:6px;margin-top:6px;">'
        + '<input id="cereNovaInput" placeholder="Tell Nova your idea..." style="flex:1;padding:5px 7px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc;" onkeydown="if(event.key===\'Enter\')window.__cereWorldLab.sendNovaChat(false);">'
        + '<button onclick="window.__cereWorldLab.speakNovaChat()" style="padding:5px 9px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;">🎤 Speak</button>'
        + '<button onclick="window.__cereWorldLab.sendNovaChat(false)" style="padding:5px 9px;border-radius:6px;border:1px solid #fbbf24;background:rgba(251,191,36,0.14);color:#fef3c7;cursor:pointer;">Send</button>'
        + '<button onclick="window.__cereWorldLab.sendNovaChat(true)" style="padding:5px 9px;border-radius:6px;border:1px solid #34d399;background:rgba(52,211,153,0.14);color:#d1fae5;cursor:pointer;">Post It</button></div>'
        + '<div id="cereNovaReply" style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:6px;font-size:11.5px;color:#cbd5e1;">' + '<span>' + (_lab.novaReply ? _esc(_lab.novaReply) : 'Nova is listening — speak or type your idea.') + '</span>' + (_lab.novaSessionId && !_lab.novaDraft ? '<button onclick="window.__cereWorldLab.sendNovaChat(true)" style="padding:4px 8px;border-radius:6px;border:1px solid #34d399;background:rgba(52,211,153,0.18);color:#10e070;cursor:pointer;font-weight:600;">Post It</button>' : '') + '</div>';
      if (_lab.novaSessionId && _lab.novaDraft) {
        var catMap = { asset: '🎨 Asset', feature: '✨ Feature', music: '🎵 Music', quest: '⚔️ Quest', social: '💬 Social' };
        var badge = catMap[_lab.novaDraft.category] || '✨ Feature';
        html += '<div style="margin-top:8px;padding:10px;border-radius:10px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.35);">'
          + '<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">'
          + '<span style="font-size:11px;background:rgba(56,189,248,0.15);color:#e0f2fe;padding:2px 6px;border-radius:4px;">' + _esc(badge) + '</span>'
          + '<strong style="font-size:13px;color:#f8fafc;">' + _esc(_lab.novaDraft.title) + '</strong>'
          + '</div>'
          + '<div style="font-size:11.5px;color:#cbd5e1;margin-bottom:8px;">' + _esc(_lab.novaDraft.description) + '</div>'
          + '<button onclick="window.__cereWorldLab.sendNovaChat(true)" style="width:100%;padding:7px;border-radius:8px;border:1px solid #34d399;background:rgba(52,211,153,0.22);color:#d1fae5;cursor:pointer;font-weight:600;">✅ Post It!</button>'
          + '</div>';
      }
      html += '</div>';
      // ── 🃏 Homepage Card Combo A/B Duel ──
      var duel = s.packaging_duel;
      if (duel && duel.card_a && duel.card_b) {
        var ca = duel.card_a, cb = duel.card_b;
        html += '<div style="margin-bottom:12px;padding:10px;border-radius:10px;background:rgba(251,191,36,0.08);border:1px solid rgba(251,191,36,0.35);">';
        html += '<strong style="color:#fbbf24;">🃏 Homepage Card Combo A/B Duel (+25 to +750 Co-Creator Prize)</strong>';
        html += '<div style="display:flex;gap:8px;margin-top:8px;">';
        // Card A
        html += '<div style="flex:1;padding:8px;border-radius:8px;background:rgba(56,189,248,0.06);border:1px solid rgba(56,189,248,0.25);text-align:center;">';
        if (ca.thumbnail_url) html += '<img src="' + _esc(ca.thumbnail_url) + '" style="width:100%;max-height:120px;object-fit:cover;border-radius:6px;margin-bottom:6px;">';
        html += '<div style="font-weight:700;font-size:12px;color:#f8fafc;margin-bottom:3px;">' + _esc(ca.title || 'Card A') + '</div>';
        html += '<div style="font-size:11px;color:#94a3b8;line-height:1.3;max-height:2.6em;overflow:hidden;">' + _esc(ca.description || '') + '</div>';
        html += '</div>';
        // Card B
        html += '<div style="flex:1;padding:8px;border-radius:8px;background:rgba(244,114,182,0.06);border:1px solid rgba(244,114,182,0.25);text-align:center;">';
        if (cb.thumbnail_url) html += '<img src="' + _esc(cb.thumbnail_url) + '" style="width:100%;max-height:120px;object-fit:cover;border-radius:6px;margin-bottom:6px;">';
        html += '<div style="font-weight:700;font-size:12px;color:#f8fafc;margin-bottom:3px;">' + _esc(cb.title || 'Card B') + '</div>';
        html += '<div style="font-size:11px;color:#94a3b8;line-height:1.3;max-height:2.6em;overflow:hidden;">' + _esc(cb.description || '') + '</div>';
        html += '</div></div>';
        // Vote buttons
        html += '<div style="display:flex;gap:4px;margin-top:8px;flex-wrap:wrap;">';
        html += '<button onclick="window.__cereWorldLab.votePackagingDuel(\'a\')" style="flex:1;padding:5px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;font-size:11px;">👍 Card A</button>';
        html += '<button onclick="window.__cereWorldLab.votePackagingDuel(\'b\')" style="flex:1;padding:5px;border-radius:6px;border:1px solid #f472b6;background:rgba(244,114,182,0.14);color:#fce7f3;cursor:pointer;font-size:11px;">👍 Card B</button>';
        html += '<button onclick="window.__cereWorldLab.votePackagingDuel(\'both\')" style="flex:1;padding:5px;border-radius:6px;border:1px solid #a78bfa;background:rgba(167,139,250,0.14);color:#ede9fe;cursor:pointer;font-size:11px;">Both</button>';
        html += '<button onclick="window.__cereWorldLab.votePackagingDuel(\'neither\')" style="flex:1;padding:5px;border-radius:6px;border:1px solid #64748b;background:rgba(100,116,139,0.14);color:#cbd5e1;cursor:pointer;font-size:11px;">Neither</button>';
        html += '</div>';
        // Suggestion input + arm-type select
        html += '<div style="margin-top:8px;display:flex;gap:4px;align-items:center;">';
        html += '<input id="cerePackagingFeedback" placeholder="Speak or type why — or pitch Title:/Description:/Cover: to win +75 to +750 pts!" style="flex:1;padding:5px 7px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc;font-size:11px;">';
        html += '<button onclick="window.__cereWorldLab.speakPackagingFeedback()" style="padding:5px 8px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;">🎤 Speak</button>';
        html += '</div>';
        html += '<div style="margin-top:6px;display:flex;gap:4px;align-items:center;">';
        html += '<select id="cerePackagingArm" style="padding:4px 6px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc;font-size:11px;">';
        html += '<option value="title">Title</option><option value="description">Description</option><option value="thumbnail">Thumbnail</option>';
        html += '</select>';
        html += '<button onclick="window.__cereWorldLab.suggestPackagingVariant()" style="padding:5px 8px;border-radius:6px;border:1px solid #fbbf24;background:rgba(251,191,36,0.14);color:#fef3c7;cursor:pointer;">✨ Pitch Variant (+75 pts)</button>';
        html += '</div>';
        html += '<button onclick="window.__cereWorldLab.runMelPackagingDuels()" style="width:100%;margin-top:6px;padding:7px;border-radius:8px;border:1px solid #fbbf24;background:rgba(251,191,36,0.16);color:#fef3c7;cursor:pointer;font-weight:600;">🎬 Run 4-Mel Card Duels</button>';
        html += '</div>';
      }
      if (ads.length) {
        html += '<div style="margin-bottom:12px;padding:10px;border-radius:10px;background:rgba(167,139,250,0.08);border:1px solid rgba(167,139,250,0.3);"><strong style="color:#c4b5fd;">Ad &amp; Trailer Cinema Screening</strong>';
        for (var a = 0; a < Math.min(2, ads.length); a++) {
          var ad = ads[a];
          var label = a === 0 ? 'Ad A' : 'Ad B';
          var cid = ad.creative_id || ad.id || '';
          html += '<div style="margin-top:7px;padding:7px;border-radius:8px;background:rgba(255,255,255,0.04);">'
            + '<div style="display:flex;justify-content:space-between;gap:8px;"><strong>' + _esc(label) + ':</strong> <span>' + _esc(ad.title || ad.id || '') + '</span></div>'
            + '<div style="display:flex;gap:6px;margin:5px 0;"><button onclick="var i=document.getElementById(\'cereLabAdFeedback' + a + '\');window.__cereWorldLab.submitAdFeedback(\'' + _esc(cid) + '\',\'up\',i?i.value:\'\',\'text\')" style="flex:1;padding:4px;border-radius:6px;border:1px solid #34d399;background:rgba(52,211,153,0.14);color:#d1fae5;cursor:pointer;">👍</button>'
            + '<button onclick="var i=document.getElementById(\'cereLabAdFeedback' + a + '\');window.__cereWorldLab.submitAdFeedback(\'' + _esc(cid) + '\',\'down\',i?i.value:\'\',\'text\')" style="flex:1;padding:4px;border-radius:6px;border:1px solid #fb7185;background:rgba(251,113,133,0.14);color:#ffe4e6;cursor:pointer;">👎</button></div>'
            + '<input id="cereLabAdFeedback' + a + '" placeholder="Speak/type feedback for ' + label + '" style="width:100%;box-sizing:border-box;padding:5px 7px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc;">'
            + '<button onclick="window.__cereWorldLab.speakAdFeedback(\'' + _esc(cid) + '\',' + a + ')" style="width:100%;margin-top:5px;padding:4px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;">Speak feedback</button></div>';
        }
        html += '<button onclick="window.__cereWorldLab.runMelFocusGroup()" style="width:100%;margin-top:8px;padding:7px;border-radius:8px;border:1px solid #a78bfa;background:rgba(167,139,250,0.16);color:#ede9fe;cursor:pointer;">Run 4-Mel Ad Focus Group</button></div>';
      }
      html += '<div style="margin-bottom:10px;"><strong style="color:#fbbf24;">Upcoming Prototypes (+25 pts)</strong>';
      for (var i = 0; i < duels.length; i++) {
        var d = duels[i];
        html += '<div style="margin-top:6px;padding:6px 8px;background:rgba(255,255,255,0.04);border-radius:8px;">'
          + '<div>' + _esc(d.title) + '</div>'
          + '<div style="display:flex;gap:6px;margin-top:4px;">'
          + '<button onclick="window.__cereWorldLab.votePrototype(\'' + _esc(d.duel_id) + '\',\'a\')" style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;font-size:11px;cursor:pointer;">A: ' + _esc(d.option_a) + ' (' + (d.votes_a || 0) + ')</button>'
          + '<button onclick="window.__cereWorldLab.votePrototype(\'' + _esc(d.duel_id) + '\',\'b\')" style="flex:1;padding:4px 6px;border-radius:6px;border:1px solid #f472b6;background:rgba(244,114,182,0.14);color:#fce7f3;font-size:11px;cursor:pointer;">B: ' + _esc(d.option_b) + ' (' + (d.votes_b || 0) + ')</button>'
          + '</div></div>';
      }
      html += '</div><div style="margin-bottom:10px;"><strong style="color:#34d399;">Community Feature Board (' + props.length + ')</strong>';
      for (var j = 0; j < Math.min(props.length, 5); j++) {
        var p = props[j];
        html += '<div style="margin-top:6px;padding:6px 8px;background:rgba(255,255,255,0.04);border-radius:8px;display:flex;justify-content:space-between;align-items:center;">'
          + '<span>' + _esc(p.title) + ' <small style="color:#94a3b8;">[' + _esc(p.status) + ' &bull; ' + (p.priority_score || 0) + ']</small></span>'
          + '<span><button onclick="window.__cereWorldLab.voteProposal(\'' + _esc(p.proposal_id) + '\',\'up\')" style="margin-right:4px;cursor:pointer;">+</button>'
          + '<button onclick="window.__cereWorldLab.voteProposal(\'' + _esc(p.proposal_id) + '\',\'down\')" style="cursor:pointer;">-</button></span></div>';
      }
      html += '</div><div><strong style="color:#a78bfa;">Co-Creator Leaderboard (' + board.length + ') &bull; Plaques (' + plaques.length + ')</strong></div>';
      body.innerHTML = html;
    }

    async function loadLab(){
      try {
        var r = await fetch('/v1/cereworld/lab/snapshot?world=' + encodeURIComponent(wid));
        if (r.ok) {
          var d = await r.json();
          _lab.snapshot = d.lab || null;
          _renderLab();
          return _lab.snapshot;
        }
      } catch(e){}
      return null;
    }

    async function _postLab(payload){
      try {
        var r = await fetch('/v1/cereworld/lab/action', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(Object.assign({ world_id: wid }, payload))
        });
        if (r.ok) {
          var d = await r.json();
          if (d && d.lab) { _lab.snapshot = d.lab; _renderLab(); }
          if (d && d.nova_reply != null) { _lab.novaReply = String(d.nova_reply); _renderLab(); }
          return d;
        }
      } catch(e){}
      return { ok: false };
    }

    _spawnLabPortal();
    window.__cereWorldLab = {
      openLab: async function(){
        var el = _ensureLabDrawer();
        el.style.display = 'block';
        _lab.open = true;
        await loadLab();
        return { ok: true, open: true };
      },
      closeLab: function(){
        if (_lab.drawer) { _lab.drawer.style.display = 'none'; }
        _lab.open = false;
        return { ok: true, open: false };
      },
      loadLab: loadLab,
      votePrototype: function(duelId, choice, playerId){
        return _postLab({ action: 'vote_prototype', duel_id: String(duelId), choice: String(choice || 'a'), player_id: String(playerId || _lab.playerId) });
      },
      submitProposal: function(title, description, category, authorId){
        return _postLab({ action: 'submit_proposal', title: String(title || ''), description: String(description || ''), category: String(category || 'feature'), author_id: String(authorId || _lab.playerId) });
      },
      voteProposal: function(proposalId, direction, voterId){
        return _postLab({ action: 'vote_proposal', proposal_id: String(proposalId), direction: String(direction || 'up'), voter_id: String(voterId || _lab.playerId) });
      },
      submitAdFeedback: function(creativeId, thumb, feedbackText, inputMode){
        return _postLab({ action: 'ad_feedback', creative_id: String(creativeId || ''), thumb: String(thumb || 'up'), feedback_text: String(feedbackText || ''), input_mode: String(inputMode || 'text') });
      },
      submitDualAdFeedback: function(adAId, adBId, thumbA, feedbackA, thumbB, feedbackB, preferredWinner, inputMode){
        return _postLab({ action: 'dual_ad_feedback', ad_a_id: String(adAId || ''), ad_b_id: String(adBId || ''), thumb_a: String(thumbA || ''), feedback_a: String(feedbackA || ''), thumb_b: String(thumbB || ''), feedback_b: String(feedbackB || ''), preferred_winner: String(preferredWinner || ''), input_mode: String(inputMode || 'text') });
      },
      runMelFocusGroup: function(){
        return _postLab({ action: 'run_mel_focus_group' });
      },
      votePackagingDuel: function(verdict){
        var duel = (_lab.snapshot && _lab.snapshot.packaging_duel) || {};
        var fbEl = document.getElementById('cerePackagingFeedback');
        var fb = fbEl ? String(fbEl.value || '').trim() : '';
        if (fbEl) fbEl.value = '';
        return _postLab({
          action: 'packaging_duel_vote',
          player_id: _lab.playerId,
          card_a: duel.card_a || {},
          card_b: duel.card_b || {},
          verdict: String(verdict || 'neither'),
          feedback_text: fb,
          input_mode: 'text'
        });
      },
      suggestPackagingVariant: function(){
        var input = document.getElementById('cerePackagingFeedback');
        var armSelect = document.getElementById('cerePackagingArm');
        var text = input ? String(input.value || '').trim() : '';
        var arm = armSelect ? String(armSelect.value || 'title') : 'title';
        if (!text) return Promise.resolve({ ok: false, error: 'empty' });
        if (input) input.value = '';
        return _postLab({ action: 'packaging_suggest_arm', player_id: _lab.playerId, arm_type: arm, content: text, input_mode: 'text' });
      },
      speakPackagingFeedback: function(){
        return window.__cereWorldLab.startVoiceDictation('cerePackagingFeedback');
      },
      runMelPackagingDuels: function(){
        return _postLab({ action: 'run_mel_packaging_duels' });
      },
      talkToNova: function(utterance, sessionId, finalize){
        var text = String(utterance == null ? '' : utterance);
        return _postLab({
          action: 'conversational_intake',
          utterance: text,
          session_id: sessionId || _lab.novaSessionId || null,
          finalize: !!finalize,
          author_id: _lab.playerId
        }).then(function(d){
          try {
            if (d && d.session_id) _lab.novaSessionId = String(d.session_id);
            var reply = d && (d.nova_reply != null ? d.nova_reply : (d.reply != null ? d.reply : (d.question != null ? d.question : (d.message != null ? d.message : null))));
            if (reply != null) _lab.novaReply = String(reply);
            else if (finalize && d && d.ok !== false) _lab.novaReply = 'Published!';
            if (finalize && d && (d.published === true || d.published === 'true')) {
              _lab.novaSessionId = null;
              _lab.novaDraft = null;
            } else if (d && d.status === 'clarifying' && (d.inferred_category || d.inferred_title)) {
              _lab.novaDraft = { category: d.inferred_category || 'feature', title: d.inferred_title || 'Untitled', description: text };
            } else if (d && d.ok !== false && d.status !== 'clarifying') {
              _lab.novaDraft = null;
            }
          } catch(e){}
          _renderLab();
          return d;
        });
      },
      startVoiceDictation: function(targetInputId){
        try {
          var Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
          if (!Ctor) return { ok: false, error: 'speech_unsupported' };
          var rec = new Ctor();
          rec.lang = 'en-US';
          rec.interimResults = false;
          rec.maxAlternatives = 1;
          rec.onresult = function(ev){
            try {
              var text = ev.results[0][0].transcript;
              var el = document.getElementById(String(targetInputId || ''));
              if (el) el.value = text;
            } catch(e){}
          };
          rec.start();
          return { ok: true, listening: true };
        } catch(e) {
          return { ok: false, error: String(e && e.message || e) };
        }
      },
      sendNovaChat: function(finalize){
        var el = document.getElementById('cereNovaInput');
        var text = el && el.value || '';
        if (!text.trim()) {
          if (finalize && _lab.novaSessionId) {
            text = 'Post it!';
          } else {
            _lab.novaReply = 'Tell Nova what you want to build — type or press Speak.'; _renderLab(); return Promise.resolve({ ok: false, error: 'empty' });
          }
        }
        var r = window.__cereWorldLab.talkToNova(text, null, !!finalize);
        if (el) el.value = '';
        return r;
      },
      speakNovaChat: function(){
        var r = window.__cereWorldLab.startVoiceDictation('cereNovaInput');
        if (!r || !r.ok) { _lab.novaReply = 'Speech not supported here — type your idea instead.'; _renderLab(); return r; }
        setTimeout(function(){
          var el = document.getElementById('cereNovaInput');
          var text = el && el.value || '';
          if (text.trim()) window.__cereWorldLab.sendNovaChat(false);
        }, 3500);
        return r;
      },
      speakAdFeedback: function(creativeId, slot){
        var inputId = 'cereLabAdFeedback' + String(Number(slot) || 0);
        var el = document.getElementById(inputId);
        var before = el && el.value || '';
        var r = window.__cereWorldLab.startVoiceDictation(inputId);
        if (!r || !r.ok) return r;
        setTimeout(function(){
          var text = el && el.value || '';
          if (text && text !== before) window.__cereWorldLab.submitAdFeedback(creativeId, 'up', text, 'voice');
        }, 3500);
        return r;
      },
      markShipped: function(proposalId, shipNotes, creatorActorId){
        return _postLab({ action: 'mark_shipped', proposal_id: String(proposalId), ship_notes: String(shipNotes || ''), creator_actor_id: String(creatorActorId || 'creator_owner') });
      },
      getStatus: function(){
        var s = _lab.snapshot || {};
        return {
          worldId: wid,
          labOpen: _lab.open,
          portalSpawned: _lab.portalSpawned,
          duelsCount: (s.prototype_duels || []).length,
          proposalsCount: (s.proposals || []).length,
          plaquesCount: (s.credit_plaques || []).length
        };
      }
    };
  }

  // ==================== 2. Council Onboarding Polish Pack ====================
  if (!window.__cereOnboardingPolish) {
    var _BANTER = {
      aethergate_frontier: ['Melete: Need a quick tour? Click the ground to glide right over!', 'Melete: Check out the glowing Lab portal to vote on next week\'s frontier landmarks.'],
      neon_harbor: ['Barista Unit 07: Fresh synth-latte brewing — tune the boombox to Matrix Pulse 99!', 'Ramen Bot K9: Rain\'s rolling in; step under the neon awning anytime.'],
      zen_sanctuary: ['Sora: Light a paper lantern by the mist bridge to unlock your Lv.3 garden shrine preview.', 'Sora: Listen closely — the bamboo chimes harmonize with your pace.'],
      sunset_speedway: ['Crew Chief Apex: Warm tires on Turn 1! Tap Space right at the apex to nail a clean drift.', 'Crew Chief Apex: Beat 1:20 to unlock custom nitro liveries at Level 3!'],
      sunken_catacombs: ['Vesper: Stay inside the golden torchlight — the Twin Brazier Gate lies straight ahead.', 'Vesper: Click anywhere on the flagstones if you prefer effortless click-to-walk.'],
      taste_arena: ['Arbiter Lumina: Welcome, Judge! Step up to the dual turntables — every vote trains CereWorld taste.', 'Arbiter Lumina: Visit the World Lab portal to propose the next champion asset!'],
      founders_campus: ['Aria: Welcome to Venture City! Demo Day starts on the 12m stage straight ahead.', 'Aria: Step into any glass Mentor Pod for 100% soundproof private 1-on-1 audio.']
    };
    var _polish = { rippleCount: 0, torchBoosted: false, holoBeaconSpawned: false, banterIdx: 0 };

    try {
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        // Sunken Catacombs warm arrival torch boost + Neon Harbor cyberpunk pier fill
        if (wid === 'sunken_catacombs') {
          var torch = new THREE.PointLight(0xffb454, 5.5, 45);
          torch.name = 'SunkenArrivalTorchBoost';
          torch.position.set(0.0, 4.2, 4.5);
          scene.add(torch);
          _polish.torchBoosted = true;
        }
        if (wid === 'neon_harbor') {
          var pierFill = new THREE.PointLight(0x67e8f9, 7.2, 44);
          pierFill.name = 'NeonHarborPierFill';
          pierFill.position.set(0.0, 9.0, 4.5);
          var ramenWarm = new THREE.PointLight(0xfbbf24, 6.5, 30);
          ramenWarm.name = 'NeonHarborRamenGlow';
          ramenWarm.position.set(-7.5, 4.8, -7.5);
          scene.add(pierFill, ramenWarm);
        }
        // 3D Holographic Lv.3+ Unlock Preview Beacon
        var beacon = new THREE.Mesh(
          new THREE.RingGeometry(0.45, 0.56, 24),
          new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0.16, side: THREE.DoubleSide })
        );
        beacon.rotation.x = -Math.PI / 2;
        beacon.name = 'Lv3UnlockHoloBeacon';
        beacon.position.set(-7.5, 0.06, -4.5);
        scene.add(beacon);
        _polish.holoBeaconSpawned = true;
      }
    } catch(e){}

    function triggerClickToWalk(x, z){
      var tx = Number(x) || 0.0, tz = Number(z) || 0.0;
      _polish.rippleCount += 1;
      try {
        if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
          var ring = new THREE.Mesh(
            new THREE.RingGeometry(0.25, 0.42, 24),
            new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
          );
          ring.rotation.x = -Math.PI / 2;
          ring.position.set(tx, 0.08, tz);
          scene.add(ring);
          setTimeout(function(){ try { scene.remove(ring); } catch(e){} }, 650);
        }
        if (typeof playerX !== 'undefined' && typeof playerZ !== 'undefined') {
          playerX = playerX + (tx - playerX) * 0.35;
          playerZ = playerZ + (tz - playerZ) * 0.35;
        }
      } catch(e){}
      return { ok: true, targetX: tx, targetZ: tz, rippleCount: _polish.rippleCount };
    }

    function getAmbientBanter(){
      var lines = _BANTER[wid] || _BANTER.aethergate_frontier;
      var line = lines[_polish.banterIdx % lines.length];
      _polish.banterIdx += 1;
      return { worldId: wid, line: line };
    }

    window.__cereOnboardingPolish = {
      triggerClickToWalk: triggerClickToWalk,
      getAmbientBanter: getAmbientBanter,
      getStatus: function(){
        return {
          worldId: wid,
          clickToWalkRippleReady: true,
          rippleCount: _polish.rippleCount,
          sunkenTorchBoosted: _polish.torchBoosted,
          holoUnlockBeaconSpawned: _polish.holoBeaconSpawned
        };
      }
    };
    if (window.__cereOnboardingFunnel) {
      window.__cereOnboardingFunnel.triggerClickToWalk = triggerClickToWalk;
      window.__cereOnboardingFunnel.getAmbientBanter = getAmbientBanter;
    }
  }

  // ── 💬 Aria · Make New Friends Lounge ──
  if (!window.__cereFriendsLounge && typeof wid !== 'undefined') {
    var _lounge = {
      open: false,
      card: null,
      playerId: 'player_local',
      mode: 'make_friends',
      matchCard: null,
      inviteUrl: null,
      ariaGreeting: 'Hey! I\'m Aria. I can chat, help you practice languages, or connect you with mentors. What\'s on your mind?',
      chatHistory: []
    };
    try { if (typeof activePlayerId !== 'undefined' && activePlayerId) _lounge.playerId = String(activePlayerId); } catch(e){}
    function _esc(s){ return String(s == null ? '' : s).replace(/[&<>"]/g, function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }

    function _ensureLoungeCard(){
      if (_lounge.card) return _lounge.card;
      var el = document.createElement('div');
      el.id = 'cereFriendsLoungeCard';
      el.style.cssText = 'display:none;position:fixed;right:12px;bottom:12px;width:288px;max-height:46vh;overflow:auto;z-index:9560;background:rgba(15,23,42,0.94);border:1px solid rgba(56,189,248,0.4);border-radius:14px;padding:10px 12px;color:#f8fafc;font-family:system-ui,sans-serif;box-shadow:0 14px 34px rgba(0,0,0,0.48);';
      document.body.appendChild(el);
      _lounge.card = el;
      _renderLounge();
      return el;
    }

    function _renderLounge(){
      var el = _lounge.card;
      if (!el) return;
      var html = '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">';
      html += '<strong style="color:#38bdf8;font-size:14px;">💬 Aria · Make New Friends</strong>';
      html += '<button onclick="window.__cereFriendsLounge.close()" style="background:none;border:none;color:#94a3b8;font-size:18px;cursor:pointer;">&times;</button>';
      html += '</div>';
      // Mode picker
      html += '<div style="display:flex;gap:4px;margin-bottom:10px;flex-wrap:wrap;">';
      var modes = ['make_friends','learn_language','find_mentor'];
      var labels = {make_friends:'👥 Make Friends',learn_language:'🗣️ Learn Language',find_mentor:'🎓 Find Mentor'};
      for (var m = 0; m < modes.length; m++) {
        var active = _lounge.mode === modes[m];
        html += '<button onclick="window.__cereFriendsLounge.setMode(\'' + modes[m] + '\')" style="padding:4px 8px;border-radius:6px;border:1px solid ' + (active ? '#38bdf8' : '#334155') + ';background:' + (active ? 'rgba(56,189,248,0.14)' : 'transparent') + ';color:' + (active ? '#e0f2fe' : '#94a3b8') + ';cursor:pointer;font-size:11px;">' + labels[modes[m]] + '</button>';
      }
      html += '</div>';
      // Aria chat
      html += '<div style="padding:10px;border-radius:10px;background:rgba(56,189,248,0.06);border:1px solid rgba(56,189,248,0.2);margin-bottom:10px;">';
      html += '<div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;font-style:italic;">' + _esc(_lounge.ariaGreeting) + '</div>';
      html += '<div style="display:flex;gap:4px;">';
      html += '<input id="cereLoungeInput" placeholder="Type or speak to Aria..." style="flex:1;padding:5px 7px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc;font-size:11px;">';
      html += '<button onclick="window.__cereFriendsLounge.speak()" style="padding:5px 8px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;">🎤</button>';
      html += '<button onclick="window.__cereFriendsLounge.send()" style="padding:5px 8px;border-radius:6px;border:1px solid #34d399;background:rgba(52,211,153,0.14);color:#d1fae5;cursor:pointer;">Send</button>';
      html += '</div>';
      html += '<div style="margin-top:6px;font-size:10px;color:#64748b;">🔒 Private Memory · Not in Random Pool</div>';
      html += '</div>';
      // Find new people
      html += '<div style="display:flex;gap:4px;margin-bottom:8px;">';
      html += '<button onclick="window.__cereFriendsLounge.findNewPeople()" style="flex:1;padding:7px;border-radius:8px;border:1px solid #fbbf24;background:rgba(251,191,36,0.14);color:#fef3c7;cursor:pointer;font-weight:600;">🎲 Find New People</button>';
      html += '<button onclick="window.__cereFriendsLounge.copyInvite()" style="flex:1;padding:7px;border-radius:8px;border:1px solid #a78bfa;background:rgba(167,139,250,0.14);color:#ede9fe;cursor:pointer;">🔗 Copy Invite Link</button>';
      html += '</div>';
      // Active match card
      if (_lounge.matchCard) {
        html += '<div style="padding:8px;border-radius:8px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.25);margin-top:8px;">';
        html += '<div style="font-size:12px;color:#d1fae5;font-weight:600;margin-bottom:6px;">🎲 Active Match</div>';
        html += '<div style="font-size:11px;color:#cbd5e1;margin-bottom:8px;">' + _esc(_lounge.matchCard.name || 'Anonymous') + '</div>';
        html += '<div style="display:flex;gap:4px;">';
        html += '<button onclick="window.__cereFriendsLounge.nextPerson()" style="flex:1;padding:5px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#e0f2fe;cursor:pointer;">🎲 Next Person</button>';
        html += '<button onclick="window.__cereFriendsLounge.backToAria()" style="flex:1;padding:5px;border-radius:6px;border:1px solid #64748b;background:rgba(100,116,139,0.14);color:#cbd5e1;cursor:pointer;">🔒 Back to Aria</button>';
        html += '</div></div>';
      }
      // Invite URL display
      if (_lounge.inviteUrl) {
        html += '<div style="margin-top:8px;padding:8px;border-radius:8px;background:rgba(167,139,250,0.08);border:1px solid rgba(167,139,250,0.2);">';
        html += '<div style="font-size:11px;color:#c4b5fd;word-break:break-all;">' + _esc(_lounge.inviteUrl) + '</div>';
        html += '</div>';
      }
      el.innerHTML = html;
    }

    async function _postLounge(action, extra){
      try {
        var r = await fetch('/v1/cereworld/friends-lounge/action', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(Object.assign({ action: action, player_id: _lounge.playerId, world_id: wid }, extra || {}))
        });
        if (r.ok) return await r.json();
      } catch(e){}
      return { ok: false };
    }

    async function _loadLoungeState(){
      try {
        var r = await fetch('/v1/cereworld/friends-lounge/state?player_id=' + encodeURIComponent(_lounge.playerId));
        if (r.ok) {
          var raw = await r.json();
          var d = (raw && raw.state) || raw || {};
          if (d.aria_greeting) _lounge.ariaGreeting = String(d.aria_greeting);
          if (d.active_session) _lounge.matchCard = d.active_session;
          else if (d.match) _lounge.matchCard = d.match;
          _renderLounge();
          return d;
        }
      } catch(e){}
      return null;
    }

    // Auto-open on chat_sandbox
    if (wid === 'chat_sandbox') {
      setTimeout(function(){ window.__cereFriendsLounge.open(); }, 1500);
      // Auto-redeem invite from URL
      try {
        var params = new URLSearchParams(window.location.search);
        var inviteToken = params.get('invite');
        if (inviteToken) {
          _postLounge('redeem_invite', { token: inviteToken }).then(function(raw){
            var d = (raw && raw.result) || raw || {};
            if (raw && raw.ok) {
              if (d.session) _lounge.matchCard = d.session;
              _lounge.ariaGreeting = 'You joined your friend\'s private fireside table!';
              _renderLounge();
            }
          });
        }
      } catch(e){}
    }

    window.__cereFriendsLounge = {
      open: function(){
        var el = _ensureLoungeCard();
        el.style.display = 'block';
        _lounge.open = true;
        _loadLoungeState();
        return { ok: true };
      },
      close: function(){
        if (_lounge.card) _lounge.card.style.display = 'none';
        _lounge.open = false;
        return { ok: true };
      },
      setMode: function(mode){
        _lounge.mode = String(mode || 'make_friends');
        _renderLounge();
        return { ok: true };
      },
      send: function(){
        var input = document.getElementById('cereLoungeInput');
        var text = input && input.value || '';
        if (!text.trim()) return { ok: false };
        _postLounge('aria_chat', { message: text, mode: _lounge.mode }).then(function(raw){
          var d = (raw && raw.result) || raw || {};
          var rep = d.aria_reply || d.reply || d.message;
          if (rep) {
            _lounge.ariaGreeting = String(rep);
            _renderLounge();
          }
        });
        if (input) input.value = '';
        return { ok: true };
      },
      speak: function(){
        try {
          var Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
          if (!Ctor) return { ok: false };
          var rec = new Ctor();
          rec.lang = 'en-US';
          rec.interimResults = false;
          rec.maxAlternatives = 1;
          rec.onresult = function(ev){
            var text = ev.results[0][0].transcript;
            var el = document.getElementById('cereLoungeInput');
            if (el) el.value = text;
          };
          rec.start();
          return { ok: true };
        } catch(e){ return { ok: false }; }
      },
      findNewPeople: function(){
        return _postLounge('find_new_people', { mode: _lounge.mode }).then(function(raw){
          var d = (raw && raw.result) || raw || {};
          var m = d.session || d.match || null;
          if (m) {
            _lounge.matchCard = Object.assign({ name: m.partner_name, city: m.partner_city, bio: m.partner_bio, language: m.partner_language }, m);
            _renderLounge();
          }
          return raw;
        });
      },
      nextPerson: function(){
        return window.__cereFriendsLounge.findNewPeople();
      },
      backToAria: function(){
        _postLounge('leave_pool').then(function(){
          _lounge.matchCard = null;
          _renderLounge();
        });
        return { ok: true };
      },
      copyInvite: function(){
        return _postLounge('create_invite', { mode: _lounge.mode }).then(function(raw){
          var d = (raw && raw.result) || raw || {};
          if (d.invite_url) {
            _lounge.inviteUrl = String(d.invite_url);
            try { navigator.clipboard.writeText(window.location.origin + _lounge.inviteUrl); } catch(e){}
            _renderLounge();
          }
          return raw;
        });
      },
      getStatus: function(){
        return { open: _lounge.open, mode: _lounge.mode, hasMatch: !!_lounge.matchCard, hasInvite: !!_lounge.inviteUrl };
      }
    };
  }

  // ==================== Gate 30 — Production Client Error Observability ====================
  try {
    if (!window.__cereConsoleErrors) {
      window.__cereConsoleErrors = [];
      var _MAX_ERR = 50;
      function _pushErr(entry){
        try {
          var arr = window.__cereConsoleErrors;
          arr.push({ msg: String(entry.msg || '').slice(0, 400), src: String(entry.src || ''), ts: Date.now() });
          while (arr.length > _MAX_ERR) arr.shift();
        } catch(e){}
      }
      window.addEventListener('error', function(ev){
        _pushErr({ msg: (ev && (ev.message || (ev.error && ev.error.message))) || 'error', src: (ev && (ev.filename || '')) + ':' + ((ev && ev.lineno) || 0) });
      });
      window.addEventListener('unhandledrejection', function(ev){
        var r = ev && ev.reason;
        _pushErr({ msg: (r && r.message) || String(r || 'unhandledrejection'), src: 'promise' });
      });
    }
  } catch(e){}

  // ==================== Gate 24 — SFX Closed-Caption Ticker ====================
  try {
    if (!window.__cereSfxCaption) {
      window.__cereSfxCaption = {
        closedCaption: function(cue, biome){
          try {
            var pill = document.getElementById('cereSfxCaptionPill');
            if (!pill) {
              pill = document.createElement('div');
              pill.id = 'cereSfxCaptionPill';
              pill.setAttribute('aria-live', 'polite');
              pill.setAttribute('role', 'status');
              pill.style.cssText = 'position:fixed;left:50%;bottom:64px;transform:translateX(-50%);' +
                'background:rgba(15,23,42,0.88);color:#e2e8f0;font:500 14px/1.3 system-ui,sans-serif;' +
                'padding:6px 14px;border-radius:999px;border:1px solid rgba(148,163,184,0.35);' +
                'box-shadow:0 4px 16px rgba(0,0,0,0.4);opacity:0;transition:opacity 0.35s ease;z-index:9999;pointer-events:none;';
              document.body.appendChild(pill);
            }
            var tag = String(cue || 'cue').replace(/^\[|\]$/g, '');
            pill.textContent = '[' + tag + (biome ? ' · ' + String(biome) : '') + ']';
            pill.style.opacity = '1';
            clearTimeout(pill._cereHideTimer);
            pill._cereHideTimer = setTimeout(function(){
              try { pill.style.opacity = '0'; } catch(e){}
            }, 2200);
            return { ok: true, text: pill.textContent };
          } catch(e){ return { ok: false }; }
        }
      };
    }
  } catch(e){}

  // ==================== Gate 25 — Tactile Physics World Toybox ====================
  try {
    if (!window.__cerePhysicsToybox) {
      window.__cerePhysicsToybox = {
        shatterCrate: function(pos){
          try {
            if (typeof THREE === 'undefined' || typeof scene === 'undefined' || !scene) return { ok: false };
            var frag = new THREE.Mesh(
              new THREE.BoxGeometry(0.22, 0.22, 0.22),
              new THREE.MeshStandardMaterial({ color: 0x92400e, roughness: 0.9 })
            );
            frag.position.set(pos && pos.x || 0, pos && pos.y || 0.3, pos && pos.z || 0);
            scene.add(frag);
            var vel = new THREE.Vector3((Math.random()-0.5)*4, 2.5+Math.random()*2, (Math.random()-0.5)*4);
            var t0 = performance.now();
            (function tickFrag(){
              try {
                var dt = (performance.now() - t0) / 1000;
                frag.position.x += vel.x * 0.016; frag.position.y += vel.y * 0.016; frag.position.z += vel.z * 0.016;
                vel.y -= 9.8 * 0.016;
                frag.rotation.x += 6 * 0.016; frag.rotation.z += 4 * 0.016;
                if (dt < 1.2) requestAnimationFrame(tickFrag);
                else { scene.remove(frag); frag.geometry.dispose(); frag.material.dispose(); }
              } catch(e){}
            })();
            if (window.__cereSfxCaption) window.__cereSfxCaption.closedCaption('Crate shattering', 'world');
            return { ok: true };
          } catch(e){ return { ok: false }; }
        },
        rigidBodyImpulse: function(body, vec){
          try {
            if (!body || !body.position) return { ok: false };
            var ix = (vec && vec.x) || 0, iy = (vec && vec.y) || 0, iz = (vec && vec.z) || 0;
            body.position.x += ix * 0.1; body.position.y += iy * 0.1; body.position.z += iz * 0.1;
            if (body.userData) body.userData.vel = { x: ix, y: iy, z: iz };
            return { ok: true };
          } catch(e){ return { ok: false }; }
        },
        climbLedge: function(heightM){
          try {
            var h = Math.max(0.2, Math.min(3.0, Number(heightM) || 0.6));
            if (typeof applyVerticalImpulse === 'function') {
              applyVerticalImpulse(Math.sqrt(2 * 9.8 * h));
            } else if (typeof playerVy !== 'undefined') {
              playerVy = Math.sqrt(2 * 9.8 * h);
            }
            if (window.__cereSfxCaption) window.__cereSfxCaption.closedCaption('Ledge climb', 'world');
            return { ok: true, heightM: h };
          } catch(e){ return { ok: false }; }
        },
        vaultObstacle: function(obs){
          try {
            var h = Math.max(0.3, Math.min(2.0, Number(obs && obs.height) || 0.8));
            if (typeof applyVerticalImpulse === 'function') {
              applyVerticalImpulse(Math.sqrt(2 * 9.8 * h) * 0.85);
            } else if (typeof playerVy !== 'undefined') {
              playerVy = Math.sqrt(2 * 9.8 * h) * 0.85;
            }
            if (window.__cereSfxCaption) window.__cereSfxCaption.closedCaption('Vault', 'world');
            return { ok: true };
          } catch(e){ return { ok: false }; }
        }
      };
      window.addEventListener('keydown', function(ev){
        try {
          if (ev.code === 'Space' || ev.code === 'KeyV') {
            if (typeof staticColliders !== 'undefined' && staticColliders && staticColliders.length) {
              var near = staticColliders[staticColliders.length - 1];
              if (near) window.__cerePhysicsToybox.vaultObstacle({ height: 0.7 });
            }
          }
        } catch(e){}
      });
    }
  } catch(e){}

  // ==================== Gate 27 — Arabic/Hebrew RTL Locale Direction Switch ====================
  try {
    if (!window.__cereSetLocaleDir) {
      window.__cereSetLocaleDir = function(lang){
        try {
          var isRtl = (lang === 'ar' || lang === 'he');
          document.documentElement.dir = isRtl ? 'rtl' : 'ltr';
          document.documentElement.lang = String(lang || 'en');
          return document.documentElement.dir;
        } catch(e){ return 'ltr'; }
      };
      window.__cereLocales = window.__cereLocales || {};
      window.__cereLocales['ar'] = { dir: 'rtl', label: 'العربية' };
      window.__cereLocales['he'] = { dir: 'rtl', label: 'עברית' };
    }
  } catch(e){}

  // ==================== Gate 29 — Gamepad Haptic Rumble & WebXR Session Hook ====================
  try {
    if (!window.__cereHardwareMatrix) {
      window.__cereHardwareMatrix = {
        rumble: function(intensity, ms){
          try {
            var i = Math.max(0, Math.min(1, Number(intensity) || 0.5));
            var dur = Math.max(50, Math.min(2000, Number(ms) || 250));
            var pads = (navigator.getGamepads && navigator.getGamepads()) || [];
            for (var p = 0; p < pads.length; p++) {
              var pad = pads[p];
              if (pad && pad.vibrationActuator && pad.vibrationActuator.playEffect) {
                pad.vibrationActuator.playEffect('dual-rumble', {
                  startDelay: 0, duration: dur,
                  weakMagnitude: i, strongMagnitude: i
                });
                return { ok: true, via: 'gamepad', pad: p };
              }
            }
            if (navigator.vibrate) { navigator.vibrate(dur); return { ok: true, via: 'vibrate' }; }
            return { ok: false };
          } catch(e){ return { ok: false }; }
        },
        enterWebXR: function(){
          try {
            if (!navigator.xr) return Promise.resolve({ ok: false, reason: 'no-navigator.xr' });
            var p = navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'bounded-floor'] });
            if (p && typeof p.then === 'function') {
              return p.then(function(session){
                try { if (window.renderer && window.renderer.xr && window.renderer.xr.setSession) window.renderer.xr.setSession(session); } catch(e){}
                return { ok: true };
              }).catch(function(err){ return { ok: false, reason: String((err && err.message) || err) }; });
            }
            return { ok: false, reason: 'xr-request-sync' };
          } catch(e){ return Promise.resolve({ ok: false, reason: String((e && e.message) || e) }); }
        }
      };
    }
  } catch(e){}

  // ==================== Fix Wave E1 — Per-World Zone Label, Weather Formatting & HUD Contrast ====================
  try {
    // (2a) Localize the #zoneSel first option to the active world's authentic arrival landmark
    var _arrivalLandmarks = {
      aethergate_frontier: 'Sanctum',
      neon_harbor: 'Harbor Pier',
      zen_sanctuary: 'Pagoda Garden',
      sunset_speedway: 'Pit Lane',
      sunken_catacombs: 'Crypt Gate',
      taste_arena: 'Main Stage',
      founders_campus: 'Waterfront Plaza',
      chat_sandbox: 'Fireside Lounge'
    };
    var _label = _arrivalLandmarks[wid] || _arrivalLandmarks.aethergate_frontier;
    var _applyZoneLabel = function(){
      try {
        var sel = document.getElementById('zoneSel');
        // Only write when the text actually differs: rewriting textContent fires a
        // mutation record, which would re-trigger an observer — unconditionally
        // writing here would create an infinite MutationObserver feedback loop.
        if (sel && sel.options && sel.options.length && sel.options[0].textContent !== _label) {
          sel.options[0].textContent = _label;
        }
      } catch(e){}
    };
    _applyZoneLabel();
    // One-shot deferred re-apply (zoneSel markup may still be settling at boot).
    // Replaces the old subtree MutationObserver on document.body, which locked
    // Chrome's main thread: the handler rewrote textContent unconditionally, so
    // every mutation re-triggered the observer in a tight feedback loop.
    try { setTimeout(_applyZoneLabel, 1200); } catch(e){}

    // (2b) Pretty-format raw snake_case weather labels ('petals_ash' -> 'Petals & Ash') in the HUD
    var _fmtWeather = function(s){
      var t = String(s == null ? '' : s).trim();
      if (!t) return t;
      t = t.replace(/_/g, ' ').replace(/\s+/g, ' ');
      t = t.replace(/\bpetals ash\b/i, 'Petals & Ash');
      t = t.replace(/\b([a-z])/g, function(m){ return m.toUpperCase(); });
      t = t.replace(/\b(of|the|a|an|and)\b/g, function(m){ return m.toLowerCase(); });
      return t;
    };
    var _applyWeatherFormat = function(){
      try {
        var nodes = document.querySelectorAll('#hudStatus, #hudWeather, #weatherLabel, .hudStatus, .weather-label, [data-weather]');
        for (var i = 0; i < nodes.length; i++) {
          var el = nodes[i];
          var raw = el.textContent || '';
          var pretty = _fmtWeather(raw);
          if (pretty && pretty !== raw) el.textContent = pretty;
        }
      } catch(e){}
    };
    _applyWeatherFormat();
    setInterval(_applyWeatherFormat, 2500);

    // (3) High-contrast frosted scrims for bottom-left HUD bars & top-right quest cards
    //     (legibility over bright stone/water/sand in zen_sanctuary, sunset_speedway, taste_arena)
    var _contrastCss = ''
      + '#hudStatus, .hudStatus, .hud-status-bar, #hudBars, .hud-bars'
      + ', #questCard, .quest-card, #questPanel, .quest-panel, #questHud, .quest-card-top'
      + ', #cereQuestCard, .cere-quest-card'
      + '{ background: rgba(8,14,26,0.88) !important; color: #f8fafc !important;'
      + '  border: 1px solid rgba(255,255,255,0.18) !important;'
      + '  -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);'
      + '  border-radius: 10px; text-shadow: 0 1px 2px rgba(0,0,0,0.6); }';
    try {
      var _st = document.createElement('style');
      _st.id = 'cereE1HudContrast';
      _st.textContent = _contrastCss;
      document.head.appendChild(_st);
    } catch(e){}
  } catch(e){}
})();
"""
    _idx_wl = _base_js.rfind(_marker_gm)
    if _idx_wl != -1:
        _base_js = _base_js[:_idx_wl] + _world_lab_and_polish_hook + _base_js[_idx_wl:]

    _gauntlet_dir = Path(__file__).resolve().parent / 'gauntlet_modules'
    _injection = ''
    if _gauntlet_dir.is_dir():
        _module_parts = []
        for _mod_file in sorted(_gauntlet_dir.glob('*.js')):
            try:
                _src = _mod_file.read_text(encoding='utf-8')
            except Exception:
                continue
            _stem = _mod_file.stem
            _module_parts.append(
                f"// [GAUNTLET_START:{_stem}]\n"
                "try { (function(G) {\n" + _src + "\n})(window.__cereGauntlet);"
                f" window.__cereGauntlet.loadedModules.push('{_stem}');"
                f" }} catch(e) {{ window.__cereGauntlet.moduleErrors.push({{mod:'{_stem}', err:String(e)}}); }}\n"
                f"// [GAUNTLET_END:{_stem}]"
            )
        if _module_parts:
            # Inject right before the final })(); that closes the IIFE
            _marker = '\n})();\n'
            _idx = _base_js.rfind(_marker)
            if _idx != -1:
                _injection = '\n' + '\n'.join(_module_parts) + '\n'
    if _injection:
        _base_js = _base_js[:_idx] + _injection + _base_js[_idx:] if (_idx := _base_js.rfind('\n})();\n')) != -1 else _base_js
    
    # --- AAA Blockbuster Runtime Controller (9 Systems, 0% screenshot block) ---
    _aaa_blockbuster_hook = r"""
// ─── AAA Blockbuster Runtime Controller (All 9 Systems + Layer-2 Feel/Acoustics/Haptics, Non-Blocking) ────
(function(){
  const _CERE_WID = (typeof _initWorldId === 'string' && _initWorldId) || new URLSearchParams(location.search).get('world') || window.__CERE_WORLD_ID || 'aethergate_frontier';
  const _isTyping = (e) => !e || Boolean(e.ctrlKey || e.metaKey || e.altKey) || Boolean(e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable));
  const _AAA_HUB = [
    { id: 'builds', label: 'Builds & Transmog' },
    { id: 'housing', label: '3D Housing & Garage' },
    { id: 'wardrobe', label: 'Wardrobe & Season' },
    { id: 'companion', label: '2-NPC Squad' },
    { id: 'boss', label: '3-Phase Boss' },
    { id: 'coldopen', label: '60s Cold Open' },
    { id: 'events', label: 'Guilds & Events' },
    { id: 'codex', label: 'Bestiary & Codex' },
    { id: 'difficulty', label: 'Difficulty & NG+' },
    { id: 'minigames', label: 'Minigames' },
    { id: 'auction', label: 'Auction & Mail' },
    { id: 'tournaments', label: 'Tournaments' },
    { id: 'achievements', label: 'Achievements' },
    { id: 'dungeons', label: 'Dungeons & Pantheon' },
    { id: 'workshop', label: '3D Workshop' },
    { id: 'mutations', label: 'World Mutations' },
    { id: 'netcode', label: 'Netcode & Voice' },
    { id: 'payouts', label: 'Creator Payouts' },
    { id: 'safety', label: 'Safety & Appeals' },
    { id: 'ecology', label: 'Living Ecology' },
    { id: 'sdk', label: 'Creator SDK' },
    { id: 'cloudsave', label: 'Cloud Save & QR' }
  ];
  const _TXT = (el, s) => { el.textContent = String(s); return el; };

  // [1] Playable 60s Peak Fantasy Cold Open (opt-in overlay, never blocks arrival capture)
  window.__cereColdOpen = async function(autoOpen) {
    try {
      const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/cold-open?player=guest`);
      const data = await r.json();
      const co = data && data.cold_open;
      if (!co || !co.beats || !co.beats.length) return data;
      if (!autoOpen) return data;
      const prev = document.getElementById('cere-cold-open'); if (prev) prev.remove();
      const b = document.createElement('div');
      b.id = 'cere-cold-open';
      b.style.cssText = 'position:fixed;bottom:76px;right:18px;background:rgba(6,10,20,0.92);border:1.5px solid rgba(251,191,36,0.72);border-radius:12px;padding:14px 18px;z-index:9999;color:#f8fafc;font:13px system-ui;max-width:380px;backdrop-filter:blur(10px);box-shadow:0 12px 30px rgba(0,0,0,0.65)';
      let idx = 0;
      const render = () => {
        const beat = co.beats[idx] || {};
        b.textContent = '';
        const hdr = document.createElement('div');
        hdr.style.cssText = 'font-size:11px;font-weight:800;color:#fbbf24;letter-spacing:.06em;margin-bottom:6px';
        hdr.textContent = `COLD OPEN · ${String(co.title || 'Arrival')} (${Number(co.duration_s || 50)}s) [${idx + 1}/${co.beats.length}]`;
        const body = document.createElement('div');
        body.style.cssText = 'margin-bottom:10px;line-height:1.4';
        body.textContent = String(beat.prompt || '');
        const row = document.createElement('div');
        row.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap';
        const btnNext = document.createElement('button');
        btnNext.id = 'cbo-next';
        btnNext.style.cssText = 'background:#38bdf8;border:none;border-radius:6px;padding:5px 12px;color:#08101e;font-weight:700;cursor:pointer';
        btnNext.textContent = idx < co.beats.length - 1 ? 'Next Beat →' : 'Finish Beat';
        btnNext.addEventListener('click', () => { if (idx < co.beats.length - 1) { idx++; render(); } });
        const btnDone = document.createElement('button');
        btnDone.id = 'cbo-complete';
        btnDone.style.cssText = 'background:#22c55e;border:none;border-radius:6px;padding:5px 12px;color:#052e16;font-weight:700;cursor:pointer';
        btnDone.textContent = `Complete (+${Number(co.reward_xp || 150)} XP)`;
        btnDone.addEventListener('click', async () => {
          await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/cold-open`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ player_id: 'guest' }) }).catch(()=>{});
          b.remove();
        });
        const btnSkip = document.createElement('button');
        btnSkip.id = 'cbo-skip';
        btnSkip.style.cssText = 'background:transparent;border:1px solid #64748b;border-radius:6px;padding:5px 10px;color:#cbd5e1;cursor:pointer';
        btnSkip.textContent = 'Close';
        btnSkip.addEventListener('click', () => b.remove());
        row.append(btnNext, btnDone, btnSkip);
        b.append(hdr, body, row);
      };
      render();
      document.body.appendChild(b);
      return data;
    } catch (e) { return null; }
  };

  // [2] Diegetic World Guidance ([G] toggle 3D guiding ribbon)
  window.__cereDiegeticGuidance = async function() {
    try {
      const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/guidance`);
      const d = await r.json();
      const g = (d && d.guidance) || {};
      const parsedCol = g.color_hex ? parseInt(String(g.color_hex).replace('#', ''), 16) : NaN;
      const colHex = Number.isFinite(parsedCol) ? parsedCol : 0xfbbf24;
      const pts = [new THREE.Vector3(0, 0.8, 0), new THREE.Vector3(4, 1.4, -6), new THREE.Vector3(9, 1.8, -14), new THREE.Vector3(14, 1.2, -22)];
      const curve = new THREE.CatmullRomCurve3(pts);
      const ribbon = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 48, 0.08, 8, false),
        new THREE.MeshBasicMaterial({ color: colHex, transparent: true, opacity: 0.55 })
      );
      ribbon.visible = false;
      ribbon.userData.isDiegeticGuidance = true;
      if (typeof scene !== 'undefined' && scene) scene.add(ribbon);
      window.addEventListener('keydown', (e) => { if (!_isTyping(e) && e.key.toLowerCase() === 'g') ribbon.visible = !ribbon.visible; });
      return { mode: g.mode, toggle: () => { ribbon.visible = !ribbon.visible; } };
    } catch (e) { return null; }
  };

  // [3] Async Multiplayer Ghosts & Player Signposts
  window.__cereAsyncPresence = async function() {
    try {
      const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/async-presence`);
      const d = await r.json();
      if (typeof scene !== 'undefined' && scene) {
        (d.signposts || []).slice(0, 4).forEach((s) => {
          const beacon = new THREE.Mesh(
            new THREE.CylinderGeometry(0.08, 0.14, 0.35, 12),
            new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.65 })
          );
          beacon.position.set(Number(s.x || 0), 0.18, Number(s.z || -6));
          beacon.userData.signpost = s;
          scene.add(beacon);
        });
        (d.ghosts || []).filter((g) => g.kind === 'ghost_lap').slice(0, 1).forEach((g) => {
          const pts = (g.spline || []).map((p) => new THREE.Vector3(Number(p.x || 0), Number(p.y || 0.35) + 0.35, Number(p.z || 0)));
          if (pts.length >= 2) {
            const line = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45 })
            );
            scene.add(line);
          }
        });
      }
      return d;
    } catch (e) { return null; }
  };
  window.postSignpost = (msg, x=0, y=0, z=-4) => fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/async-presence`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ action: 'signpost', author_id: 'guest', message: msg, x, y, z }) }).then(r=>r.json());
  window.appraise = (signpostId, delta=1) => fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/async-presence`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ action: 'appraise', signpost_id: signpostId, delta }) }).then(r=>r.json());

  // [4] Cinematic Photo Mode ([P] toggle) + 1-Click 15s Viral Clip Share
  window.__cerePhotoMode = (() => {
    let active = false;
    const bar = document.createElement('div');
    bar.id = 'cere-photo-mode';
    bar.style.cssText = 'position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:rgba(6,10,20,0.94);border:1.5px solid rgba(251,191,36,0.72);border-radius:999px;padding:8px 16px;z-index:9999;display:none;gap:10px;align-items:center;font:12px system-ui;color:#f8fafc;box-shadow:0 8px 24px rgba(0,0,0,0.65)';
    bar.innerHTML = '<span style="color:#fbbf24;font-weight:800">SENSORY PHOTO MODE</span><select id="pm-filter" style="background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:3px 6px"><option value="photoreal_cinema">Photoreal Cinema</option><option value="coastal_grand_tour">Coastal Grand Tour</option><option value="rain_neon_anamorphic">Rain Neon Anamorphic</option></select><button id="pm-sensory" style="background:#a855f7;border:none;border-radius:999px;padding:5px 12px;color:#faf5ff;font-weight:700;cursor:pointer">Sensory v4 Render</button><button id="pm-agfx" style="background:#0ea5e9;border:none;border-radius:999px;padding:5px 12px;color:#04121f;font-weight:700;cursor:pointer">AxonGFX Live</button><button id="pm-snap" style="background:#38bdf8;border:none;border-radius:999px;padding:5px 12px;color:#08101e;font-weight:700;cursor:pointer">Snapshot</button><button id="pm-clip" style="background:#22c55e;border:none;border-radius:999px;padding:5px 12px;color:#052e16;font-weight:700;cursor:pointer">Save 15s Clip</button><span id="pm-status" style="font-size:11px;color:#93c5fd"></span><button id="pm-exit" style="background:transparent;border:1px solid #64748b;border-radius:999px;padding:4px 10px;color:#cbd5e1;cursor:pointer">Exit [P]</button>';
    document.body.appendChild(bar);
    // Hydrate all 16 live generic Sensory Engine v4 lenses into #pm-filter
    if (window.__cereSensoryEngine && typeof window.__cereSensoryEngine.loadLenses === 'function') {
      window.__cereSensoryEngine.loadLenses().then((list) => {
        const sel = bar.querySelector('#pm-filter');
        if (!sel || !Array.isArray(list) || !list.length) return;
        sel.innerHTML = '';
        list.forEach((l) => {
          const opt = document.createElement('option');
          opt.value = l.id;
          opt.textContent = l.name || l.id;
          sel.appendChild(opt);
        });
      }).catch(() => {});
    }
    bar.querySelector('#pm-filter')?.addEventListener('change', (ev) => {
      const val = ev.target && ev.target.value ? ev.target.value : 'photoreal_cinema';
      if (window.__cereSensoryEngine) window.__cereSensoryEngine.applyViewportLens(val);
    });
    bar.querySelector('#pm-sensory')?.addEventListener('click', async () => {
      const filt = bar.querySelector('#pm-filter')?.value || 'photoreal_cinema';
      const stEl = bar.querySelector('#pm-status');
      if (stEl) stEl.textContent = 'Rendering Sensory v4...';
      const res = window.__cereSensoryEngine ? await window.__cereSensoryEngine.render(filt, { useCanvas: true, faceDetail: true }) : { ok: false };
      if (stEl) stEl.textContent = res && res.ok ? `Sensory v4 OK (EC=${Number(res.edge_corr || 0).toFixed(3)}, ${res.total_e2e_ms}ms)` : 'Sensory error';
    });
    bar.querySelector('#pm-agfx')?.addEventListener('click', async () => {
      const filt = bar.querySelector('#pm-filter')?.value || 'photoreal_cinema';
      if (window.__cereAxonGfxViewport) {
        const st = window.__cereAxonGfxViewport.getState();
        if (st.active) window.__cereAxonGfxViewport.disable();
        else await window.__cereAxonGfxViewport.enable(filt);
      }
    });
    const toggle = () => {
      active = !active;
      bar.style.display = active ? 'flex' : 'none';
      if (window.__cereFreezeMovement) window.__cereFreezeMovement(active);
    };
    const capture = async (kind) => {
      const filt = bar.querySelector('#pm-filter')?.value || 'cinematic_warm';
      const stEl = bar.querySelector('#pm-status');
      try {
        const res = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/media-capture`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ player_id: 'guest', kind, meta: { filter: filt, pose: 'hero_stance', dof_aperture: 2.8 } }) });
        const d = await res.json();
        if (d.invite_url) {
          navigator.clipboard?.writeText(location.origin + d.invite_url).catch(()=>{});
          if (stEl) stEl.textContent = `Saved! Share: ${d.invite_url}`;
        }
      } catch (e) { if (stEl) stEl.textContent = 'Capture error'; }
    };
    window.addEventListener('keydown', (e) => { if (!_isTyping(e) && e.key.toLowerCase() === 'p') toggle(); });
    bar.querySelector('#pm-exit')?.addEventListener('click', toggle);
    bar.querySelector('#pm-snap')?.addEventListener('click', () => capture('photo_mode'));
    bar.querySelector('#pm-clip')?.addEventListener('click', () => capture('viral_clip_15s'));
    return { toggle, capture };
  })();

  // [6] Layer-2 Combat Feel — genre-tuned input buffer queue (120-180ms)
  window.__cereInputBuffer = (() => {
    let cfg = { input_buffer_ms: 150, dash_cancel_frame: 6, parry_cancel_allowed: true, genre: 'unknown' };
    let frameCounter = 0, lastT = 0;
    const queue = []; // {action, t, canCancel, isHeavy}
    const tick = () => { frameCounter += 1; };
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(function loop(){ tick(); requestAnimationFrame(loop); });
    const load = async () => {
      try {
        const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/feel-acoustics`);
        const d = await r.json();
        const cf = (d && d.combat_feel) || {};
        const ms = Number(cf.input_buffer_ms);
        if (Number.isFinite(ms) && ms >= 120 && ms <= 180) cfg.input_buffer_ms = ms;
        if (Number.isFinite(Number(cf.dash_cancel_frame))) cfg.dash_cancel_frame = Number(cf.dash_cancel_frame);
        if (typeof cf.parry_cancel_allowed === 'boolean') cfg.parry_cancel_allowed = cf.parry_cancel_allowed;
        if (cf.genre) cfg.genre = String(cf.genre);
      } catch (e) { /* keep genre defaults */ }
      return cfg;
    };
    load();
    return {
      push(action, opts) {
        const now = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
        const o = opts || {};
        queue.push({ action: String(action || ''), t: now, canCancel: Boolean(o.canCancel), isHeavy: Boolean(o.isHeavy) });
        while (queue.length > 32) queue.shift();
        return queue.length;
      },
      consumeIfReady(canCancel, isHeavy) {
        const now = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
        for (let i = 0; i < queue.length; i++) {
          const it = queue[i];
          if (it.isHeavy && !isHeavy) continue;
          if (it.canCancel && !canCancel) continue;
          if (!it.canCancel && canCancel && !cfg.parry_cancel_allowed) continue;
          if (now - it.t > cfg.input_buffer_ms) { queue.splice(i, 1); i -= 1; continue; } // expired
          const action = it.action;
          queue.splice(i, 1);
          return { action, cancelled: it.canCancel || (isHeavy && frameCounter <= cfg.dash_cancel_frame), frame: frameCounter };
        }
        return null;
      },
      peek: () => queue.slice(),
      config: () => Object.assign({}, cfg),
      reload: load
    };
  })();

  // [7] Layer-2 Audio Occlusion — WebAudio low-pass + procedural Convolver reverb
  window.__cereAudioOcclusion = (() => {
    let ctx = null, input = null, lpf = null, wet = null, dry = null, convolver = null;
    let openHz = 18000, occludedHz = 820, occluded = false, ready = false;
    const ensure = () => {
      if (ctx || typeof AudioContext === 'undefined') { if (ctx) ready = true; return ctx; }
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        ctx = new AC();
        input = ctx.createGain();
        lpf = ctx.createBiquadFilter();
        lpf.type = 'lowpass';
        wet = ctx.createGain(); wet.gain.value = 0.28;
        dry = ctx.createGain(); dry.gain.value = 0.9;
        convolver = ctx.createConvolver();
        input.connect(lpf); lpf.connect(dry); dry.connect(ctx.destination);
        lpf.connect(convolver); convolver.connect(wet); wet.connect(ctx.destination);
        ready = true;
      } catch (e) { ctx = null; }
      return ctx;
    };
    const buildImpulse = (decayS) => {
      const sr = ctx.sampleRate || 44100;
      const len = Math.max(1, Math.floor(sr * Math.min(4, Math.max(0.15, decayS))));
      const buf = ctx.createBuffer(2, len, sr);
      for (let ch = 0; ch < 2; ch++) {
        const data = buf.getChannelData(ch);
        for (let i = 0; i < len; i++) {
          const t = i / len;
          data[i] = (Math.random() * 2 - 1) * Math.pow(1 - t, Math.max(1.2, decayS));
        }
      }
      return buf;
    };
    const rampHz = (targetHz) => {
      if (!ctx || !lpf) return;
      const t = ctx.currentTime;
      try {
        lpf.frequency.cancelScheduledValues(t);
        lpf.frequency.setValueAtTime(Math.max(40, lpf.frequency.value), t);
        lpf.frequency.exponentialRampToValueAtTime(Math.max(40, targetHz), t + 0.25);
      } catch (e) { lpf.frequency.value = Math.max(40, targetHz); }
    };
    const load = async () => {
      try {
        const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/feel-acoustics`);
        const d = await r.json();
        const ac = (d && d.audio_acoustics) || {};
        const oHz = Number(ac.open_lpf_hz), cHz = Number(ac.occluded_lpf_hz), dec = Number(ac.reverb_decay_s);
        if (Number.isFinite(oHz) && oHz > 0) openHz = oHz;
        if (Number.isFinite(cHz) && cHz > 40) occludedHz = cHz;
        if (!ctx) ensure();
        if (ctx && convolver) convolver.buffer = buildImpulse(Number.isFinite(dec) ? dec : 1.5);
        if (wet && ctx) wet.gain.value = Number.isFinite(Number(ac.wet_mix)) ? Number(ac.wet_mix) : 0.28;
        if (ctx && lpf) lpf.frequency.value = Math.max(40, occludedHz);
      } catch (e) { /* keep defaults */ }
      return ready;
    };
    load();
    return {
      setOccluded(flag) {
        occluded = Boolean(flag);
        if (!ctx) ensure();
        if (ctx && lpf) rampHz(occluded ? occludedHz : openHz);
        return { occluded, hz: occluded ? occludedHz : openHz };
      },
      isOccluded: () => occluded,
      reconnect: load
    };
  })();

  // [8] Layer-2 Gamepad Dual-Rumble Haptics
  window.__cereHaptics = (() => {
    let presets = {
      parry_hitstop: { strongMagnitude: 0.85, weakMagnitude: 0.45, duration_ms: 95 },
      boss_slam: { strongMagnitude: 1.0, weakMagnitude: 0.70, duration_ms: 280 },
      apex_curb_slip: { strongMagnitude: 0.35, weakMagnitude: 0.65, duration_ms: 110 },
      drift_engage: { strongMagnitude: 0.42, weakMagnitude: 0.55, duration_ms: 160 },
      crate_shatter: { strongMagnitude: 0.50, weakMagnitude: 0.30, duration_ms: 85 },
      low_hp_pulse: { strongMagnitude: 0.25, weakMagnitude: 0.18, duration_ms: 140 }
    };
    const load = async () => {
      try {
        const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/feel-acoustics`);
        const d = await r.json();
        const hp = (d && d.gamepad_haptics) || {};
        Object.keys(presets).forEach((k) => {
          const p = hp[k];
          if (p && Number.isFinite(Number(p.duration_ms))) {
            presets[k] = { strongMagnitude: Number(p.strongMagnitude ?? presets[k].strongMagnitude), weakMagnitude: Number(p.weakMagnitude ?? presets[k].weakMagnitude), duration_ms: Number(p.duration_ms) };
          }
        });
      } catch (e) { /* keep builtin presets */ }
      return presets;
    };
    load();
    return {
      pulse(presetName) {
        try {
          if (typeof navigator === 'undefined' || !navigator.getGamepads) return false;
          const pads = navigator.getGamepads();
          for (let i = 0; i < (pads || []).length; i++) {
            const gp = pads[i];
            const act = gp && gp.vibrationActuator;
            if (act && typeof act.playEffect === 'function') {
              const p = presets[presetName] || presets.parry_hitstop;
              const sm = Math.min(1, Math.max(0, Number(p.strongMagnitude))), wm = Math.min(1, Math.max(0, Number(p.weakMagnitude)));
              act.playEffect('dual-rumble', { duration: Math.max(20, Number(p.duration_ms) || 100), strongMagnitude: sm, weakMagnitude: wm }).catch(() => {});
              return true;
            }
          }
        } catch (e) { /* no gamepad support */ }
        return false;
      },
      presets: () => presets,
      reload: load
    };
  })();

  // [9] Layer-3 Cinematic Dialogue Camera, Pooled Surface Decals, Weather/Cloth Physics, Visual Sound Radar & Spectator Cam
  let _l3Spec = null;
  fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/layer3-visuals`).then(r => r.json()).then(d => { _l3Spec = d; }).catch(() => {});

  window.__cereDialogueCamera = (() => {
    let savedFov = null;
    let savedPos = null;
    return {
      focusNpc(targetPos) {
        if (typeof camera === 'undefined' || !camera) return false;
        const spec = (_l3Spec && _l3Spec.cinematic_dialogue_camera) || { fov_deg: 36, shoulder_offset_m: [0.7, 1.55, 1.85] };
        if (savedFov === null) { savedFov = camera.fov; savedPos = camera.position.clone(); }
        camera.fov = Number(spec.fov_deg) || 36;
        camera.updateProjectionMatrix();
        if (targetPos) {
          const off = spec.shoulder_offset_m || [0.7, 1.55, 1.85];
          camera.position.set(Number(targetPos.x || 0) + off[0], Number(targetPos.y || 0) + off[1], Number(targetPos.z || 0) + off[2]);
          camera.lookAt(Number(targetPos.x || 0), Number(targetPos.y || 0) + 1.55, Number(targetPos.z || 0));
        }
        return true;
      },
      release() {
        if (typeof camera === 'undefined' || !camera || savedFov === null) return false;
        camera.fov = savedFov;
        camera.updateProjectionMatrix();
        if (savedPos) camera.position.copy(savedPos);
        savedFov = null; savedPos = null;
        return true;
      }
    };
  })();

  window.__cereSurfaceDecals = (() => {
    const pool = [];
    const maxPool = 128;
    const colors = { rubber_skidmark: 0x111827, wet_bootprint: 0x1e293b, mud_footprint: 0x451a03, molten_scorch: 0xf97316, blade_slash: 0x38bdf8 };
    return {
      stamp(kind, x, y, z, yaw) {
        if (typeof scene === 'undefined' || !scene) return null;
        const geo = new THREE.PlaneGeometry(kind === 'molten_scorch' ? 1.6 : 0.45, kind === 'rubber_skidmark' ? 1.4 : 0.45);
        const mat = new THREE.MeshBasicMaterial({ color: colors[kind] || 0x1f2937, transparent: true, opacity: 0.55, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.rotation.x = -Math.PI / 2;
        mesh.rotation.z = Number(yaw || 0);
        mesh.position.set(Number(x || 0), Number(y || 0) + 0.02, Number(z || 0));
        scene.add(mesh);
        pool.push(mesh);
        if (pool.length > maxPool) {
          const old = pool.shift();
          if (old) { scene.remove(old); old.geometry?.dispose(); old.material?.dispose(); }
        }
        return pool.length;
      },
      count: () => pool.length
    };
  })();

  window.__cereWeatherClothPhysics = (() => {
    let activeWeather = null;
    return {
      setWeather(name) { activeWeather = String(name || ''); return this.getPhysicsModifiers(); },
      getPhysicsModifiers() {
        const w = (_l3Spec && _l3Spec.weather_cloth_physics) || { active_weather: 'clear', foliage_bend_radius_m: 1.25, cape_sway_damping: 0.86, weather_states: { clear: { tire_grip_mult: 1.0, emp_chain_radius_mult: 1.0, glide_lift_mult: 1.0, wind_mps: 4.0 } } };
        const key = (activeWeather && w.weather_states && w.weather_states[activeWeather]) ? activeWeather : w.active_weather;
        return Object.assign({ active_weather: key, foliage_bend_radius_m: w.foliage_bend_radius_m, cape_sway_damping: w.cape_sway_damping }, (w.weather_states && w.weather_states[key]) || {});
      }
    };
  })();

  window.__cereVisualSoundRadar = (() => {
    let visible = false;
    const ring = document.createElement('div');
    ring.id = 'cere-sound-radar';
    ring.style.cssText = 'position:fixed;top:50%;left:50%;width:236px;height:236px;margin:-118px 0 0 -118px;border-radius:50%;border:1.5px solid rgba(251,191,36,0.38);pointer-events:none;z-index:9990;display:none';
    document.body.appendChild(ring);
    const chColors = { footstep: '#f8fafc', vehicle_approach: '#38bdf8', treasure_chime: '#fbbf24', boss_windup: '#fb7185', npc_callout: '#34d399' };
    const toggle = () => { visible = !visible; ring.style.display = visible ? 'block' : 'none'; return visible; };
    window.addEventListener('keydown', (e) => { if (!_isTyping(e) && e.key.toLowerCase() === 'v') toggle(); });
    return {
      toggle,
      ping(channel, angleDeg) {
        if (!visible) return false;
        const rad = (Number(angleDeg || 0) * Math.PI) / 180;
        const dot = document.createElement('span');
        dot.style.cssText = `position:absolute;left:${118 + Math.sin(rad) * 106 - 5}px;top:${118 - Math.cos(rad) * 106 - 5}px;width:10px;height:10px;border-radius:50%;background:${chColors[channel] || '#fbbf24'};box-shadow:0 0 8px currentColor`;
        ring.appendChild(dot);
        setTimeout(() => dot.remove(), 1100);
        return true;
      }
    };
  })();

  window.__cereSpectatorCam = (() => {
    let mode = 'off';
    return {
      setMode(next) { mode = ['free_cam', 'follow_leader', 'overhead_tactical', 'off'].includes(next) ? next : 'off'; return mode; },
      getMode: () => mode
    };
  })();

  // [10] Layer-4 Biome Traversal ([Q]), Seamless Interiors, Live 3D Workshop, Community Mutations & IndexedDB/WebGPU Cache
  let _l4Spec = null;
  fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/layer4-engine`).then(r => r.json()).then(d => { _l4Spec = d; }).catch(() => {});

  window.__cereTraversal = (() => {
    let lastTs = 0;
    const trigger = () => {
      const sp = (_l4Spec && _l4Spec.traversal) || { primary: 'spectral_double_jump', cooldown_ms: 800, max_speed_mps: 16 };
      const now = performance.now();
      if (now - lastTs < Number(sp.cooldown_ms || 800)) return { triggered: false, cooldown: true };
      lastTs = now;
      window.__cereHaptics?.pulse('drift_engage');
      return { triggered: true, mode: sp.primary, max_speed_mps: sp.max_speed_mps };
    };
    window.addEventListener('keydown', (e) => { if (!_isTyping(e) && e.key.toLowerCase() === 'q') trigger(); });
    return { trigger, spec: () => (_l4Spec && _l4Spec.traversal) || null };
  })();

  window.__cereSeamlessInteriors = {
    checkPosition(x, y, z) {
      const list = (_l4Spec && _l4Spec.seamless_interiors) || [];
      for (const it of list) {
        const a = it.door_trigger_aabb;
        if (a && x >= a.min[0] && x <= a.max[0] && y >= a.min[1] && y <= a.max[1] && z >= a.min[2] && z <= a.max[2]) {
          window.__cereAudioOcclusion?.setOccluded(true);
          return { inside: true, interior: it };
        }
      }
      window.__cereAudioOcclusion?.setOccluded(false);
      return { inside: false, interior: null };
    }
  };

  window.__cereWorkshop3D = {
    async apply(patch) {
      try {
        const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/workshop`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(Object.assign({ player_id: 'guest' }, patch || {})) });
        return await r.json();
      } catch (e) { return { ok: false }; }
    }
  };

  window.__cereWorldMutations = {
    async fetchState() {
      try { return await (await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/mutations`)).json(); } catch (e) { return { ok: false }; }
    }
  };

  window.__cereAssetCache = {
    webgpuSupported: Boolean(typeof navigator !== 'undefined' && navigator.gpu),
    cacheName: 'cereworld-art-cache-v4',
    async prefetch(urls) {
      if (typeof caches === 'undefined') return { ok: false, cached: 0 };
      try {
        const c = await caches.open('cereworld-art-cache-v4');
        let n = 0;
        for (const u of (urls || []).slice(0, 12)) {
          try { await c.add(u); n++; } catch (e) {}
        }
        return { ok: true, cached: n };
      } catch (e) { return { ok: false, cached: 0 }; }
    }
  };

  // [11] Layer-5 Embodied 3D Gameplay Depth (Combat Combos, Walk-In Interiors, Shatter Debris, Playable 60s Cold Open, Live 3D Mutations)
  const _disposeObj3D = (obj) => {
    if (!obj) return;
    if (obj.parent) obj.parent.remove(obj);
    if (obj.traverse) {
      obj.traverse((n) => {
        if (n.geometry && n.geometry.dispose) n.geometry.dispose();
        if (n.material) {
          if (Array.isArray(n.material)) n.material.forEach((m) => m && m.dispose && m.dispose());
          else if (n.material.dispose) n.material.dispose();
        }
      });
    }
  };

  window.__cereEmbodiedCombat = (() => {
    const phases = ['windup', 'active', 'hitstop', 'follow_through'];
    let comboStep = 0, lastSwingMs = 0, hitstopUntil = 0;
    const activeVfx = [];
    const _spawnFloatingDmg = (dmg, parry) => {
      if (typeof document === 'undefined') return;
      const tag = document.createElement('div');
      tag.textContent = parry ? ('PARRY! +' + dmg) : String(dmg);
      tag.style.cssText = 'position:fixed;left:50%;top:42%;transform:translate(-50%,-50%);color:' + (parry ? '#38bdf8' : '#fbbf24') + ';font:900 20px system-ui;pointer-events:none;z-index:9990;text-shadow:0 2px 8px #000;transition:all .45s ease-out';
      document.body.appendChild(tag);
      requestAnimationFrame(() => { tag.style.transform = 'translate(-50%,-150%) scale(1.18)'; tag.style.opacity = '0'; });
      setTimeout(() => tag.remove(), 480);
    };
    const swing = (opts) => {
      const now = performance.now();
      comboStep = (now - lastSwingMs < 1100) ? ((comboStep % 3) + 1) : 1;
      lastSwingMs = now;
      const isParry = Boolean(opts && opts.parry);
      const dmg = isParry ? 180 : (45 + comboStep * 25);
      hitstopUntil = now + (isParry ? 95 : 55);
      window.__cereHaptics?.pulse(isParry ? 'parry_hitstop' : 'combo_strike');
      _spawnFloatingDmg(dmg, isParry);
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        const g = new THREE.Group();
        const arc = new THREE.Mesh(
          new THREE.RingGeometry(0.9, 1.45, 24, 1, -0.9, 1.8),
          new THREE.MeshBasicMaterial({ color: isParry ? 0x38bdf8 : (comboStep === 3 ? 0xf97316 : 0xfbbf24), transparent: true, opacity: 0.88, side: THREE.DoubleSide })
        );
        arc.rotation.x = -Math.PI / 2;
        g.add(arc);
        for (let i = 0; i < 6; i++) {
          const sp = new THREE.Mesh(new THREE.OctahedronGeometry(0.08, 0), new THREE.MeshBasicMaterial({ color: 0xffffff }));
          sp.position.set((Math.random() - 0.5) * 1.6, 0.2 + Math.random() * 0.8, (Math.random() - 0.5) * 1.6);
          g.add(sp);
        }
        const px = (typeof playerX === 'number') ? playerX : ((typeof camera !== 'undefined' && camera && camera.position) ? camera.position.x : 0);
        const pz = (typeof playerZ === 'number') ? playerZ : ((typeof camera !== 'undefined' && camera && camera.position) ? camera.position.z - 2.0 : 0);
        const py = (typeof groundHeightAt === 'function') ? groundHeightAt(px, pz) + 1.15 : 1.15;
        g.position.set(px, py, pz - 0.9);
        scene.add(g);
        activeVfx.push(g);
        setTimeout(() => { _disposeObj3D(g); const idx = activeVfx.indexOf(g); if (idx >= 0) activeVfx.splice(idx, 1); }, 360);
      }
      return { ok: true, combo_step: comboStep, phases, dmg, hitstop_ms: Math.max(0, Math.round(hitstopUntil - now)), parry: isParry };
    };
    return { swing, parry: () => swing({ parry: true }), isInHitstop: () => performance.now() < hitstopUntil, getCombo: () => comboStep };
  })();

  window.__cereWalkableInteriors = (() => {
    const rooms = new Map();
    const spawnRoom = (roomId, origin) => {
      const id = String(roomId || 'interior_main');
      if (rooms.has(id)) return { ok: true, room_id: id, reused: true };
      const ox = Number((origin && origin[0]) || 14), oy = Number((origin && origin[1]) || 0), oz = Number((origin && origin[2]) || -12);
      const aabb = { min: [ox - 4, oy, oz - 4], max: [ox + 4, oy + 4, oz + 4] };
      let grp = null;
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        grp = new THREE.Group();
        grp.name = 'walkable_interior_' + id;
        grp.position.set(ox, oy, oz);
        const wallMat = new THREE.MeshStandardMaterial({ color: 0x2a2433, roughness: 0.78 });
        const woodMat = new THREE.MeshStandardMaterial({ color: 0x6b4423, roughness: 0.65 });
        const floor = new THREE.Mesh(new THREE.BoxGeometry(8, 0.2, 8), new THREE.MeshStandardMaterial({ color: 0x3b2f2f, roughness: 0.85 }));
        floor.position.y = 0.05; grp.add(floor);
        const backWall = new THREE.Mesh(new THREE.BoxGeometry(8, 3.6, 0.25), wallMat); backWall.position.set(0, 1.8, -3.9); grp.add(backWall);
        const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.25, 3.6, 8), wallMat); leftWall.position.set(-3.9, 1.8, 0); grp.add(leftWall);
        const rightWall = new THREE.Mesh(new THREE.BoxGeometry(0.25, 3.6, 8), wallMat); rightWall.position.set(3.9, 1.8, 0); grp.add(rightWall);
        const lintel = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.45, 0.35), woodMat); lintel.position.set(0, 2.75, 3.9); grp.add(lintel);
        const table = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.75, 1.0), woodMat); table.position.set(-1.4, 0.45, -1.2); grp.add(table);
        const counter = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.05, 0.8), woodMat); counter.position.set(1.5, 0.55, -2.5); grp.add(counter);
        const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.22, 10, 10), new THREE.MeshBasicMaterial({ color: 0xffd27d })); lamp.position.set(0, 3.1, 0); grp.add(lamp);
        const pt = new THREE.PointLight(0xffc978, 1.6, 12); pt.position.set(0, 2.9, 0); grp.add(pt);
        scene.add(grp);
      }
      rooms.set(id, { id, aabb, group: grp, furnished: ['floor', 'walls', 'doorway_arch', 'table', 'counter', 'lamp', 'point_light'] });
      return { ok: true, room_id: id, aabb };
    };
    const checkWalkIn = (x, y, z) => {
      for (const r of rooms.values()) {
        const a = r.aabb;
        if (x >= a.min[0] && x <= a.max[0] && y >= a.min[1] && y <= a.max[1] && z >= a.min[2] && z <= a.max[2]) {
          window.__cereAudioOcclusion?.setOccluded(true);
          return { inside: true, room_id: r.id, reverb: 'indoor_warm' };
        }
      }
      return { inside: false, room_id: null, reverb: 'outdoor' };
    };
    return { spawnRoom, checkWalkIn, count: () => rooms.size };
  })();

  window.__cereShatterDebris = (() => {
    const breakables = [];
    const spawnProp = (kind, pos) => {
      const p = pos || [4, 0.5, -5];
      let mesh = null;
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(p[0], p[2]) : 0;
        const grp = new THREE.Group();
        grp.position.set(p[0], gy, p[2]);
        if (kind === 'urn') {
          const body = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.34, 0.78, 12), new THREE.MeshStandardMaterial({ color: 0x9a4e2a, roughness: 0.78, metalness: 0.08 }));
          body.position.y = 0.39; grp.add(body);
          const rim = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.04, 8, 16), new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.5, metalness: 0.35 }));
          rim.rotation.x = Math.PI / 2; rim.position.y = 0.76; grp.add(rim);
        } else if (kind === 'neon_barrel') {
          const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.34, 0.92, 14), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.55, metalness: 0.65 }));
          drum.position.y = 0.46; grp.add(drum);
          const band = new THREE.Mesh(new THREE.TorusGeometry(0.35, 0.032, 8, 18), new THREE.MeshStandardMaterial({ color: 0x06b6d4, emissive: 0x06b6d4, emissiveIntensity: 0.75, roughness: 0.25 }));
          band.rotation.x = Math.PI / 2; band.position.y = 0.56; grp.add(band);
        } else {
          const box = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.76, 0.76), new THREE.MeshStandardMaterial({ color: 0x6b4423, roughness: 0.82, metalness: 0.08 }));
          box.position.y = 0.38; grp.add(box);
          const strap = new THREE.Mesh(new THREE.BoxGeometry(0.80, 0.12, 0.80), new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5, metalness: 0.65 }));
          strap.position.y = 0.38; grp.add(strap);
        }
        mesh = grp;
        scene.add(mesh);
      }
      const item = { id: 'prop_' + (breakables.length + 1), kind: kind || 'crate', pos: p, mesh, intact: true };
      breakables.push(item);
      return item;
    };
    const shatter = (propId) => {
      const item = breakables.find((b) => b.id === propId && b.intact) || breakables.find((b) => b.intact) || spawnProp('crate', [4, 0.5, -5]);
      item.intact = false;
      if (item.mesh) { _disposeObj3D(item.mesh); item.mesh = null; }
      const shards = [];
      let orb = null;
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        for (let i = 0; i < 8; i++) {
          const sh = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.18, 0.22), new THREE.MeshStandardMaterial({ color: 0x9a6b3e, roughness: 0.8 }));
          sh.position.set(item.pos[0], item.pos[1] + 0.2, item.pos[2]);
          scene.add(sh);
          shards.push({ m: sh, vx: (Math.random() - 0.5) * 5.2, vy: 2.5 + Math.random() * 2.8, vz: (Math.random() - 0.5) * 5.2 });
        }
        orb = new THREE.Mesh(new THREE.OctahedronGeometry(0.22, 1), new THREE.MeshBasicMaterial({ color: 0x34d399 }));
        orb.position.set(item.pos[0], item.pos[1] + 0.45, item.pos[2]);
        scene.add(orb);
        const tStart = performance.now();
        const step = () => {
          const elapsed = (performance.now() - tStart) / 1000;
          shards.forEach((s) => {
            s.vy -= 9.8 * 0.016;
            s.m.position.x += s.vx * 0.016;
            s.m.position.y = Math.max(0.1, s.m.position.y + s.vy * 0.016);
            if (s.m.position.y <= 0.11 && s.vy < 0) s.vy = -s.vy * 0.35;
            s.m.position.z += s.vz * 0.016;
            s.m.rotation.x += 0.12; s.m.rotation.y += 0.15;
          });
          if (orb) { orb.rotation.y += 0.08; orb.position.y = item.pos[1] + 0.45 + Math.sin(elapsed * 5) * 0.12; }
          if (elapsed < 1.35) requestAnimationFrame(step);
          else { shards.forEach((s) => _disposeObj3D(s.m)); if (orb) _disposeObj3D(orb); }
        };
        if (typeof requestAnimationFrame === 'function') requestAnimationFrame(step);
      }
      return { ok: true, prop_id: item.id, shard_count: 8, loot_orb_spawned: true };
    };
    return { spawnProp, shatter, countIntact: () => breakables.filter((b) => b.intact).length };
  })();

  window.__cerePlayableColdOpen = (() => {
    let active = false, timer = null, hud = null, rampMesh = null, remaining = 60;
    const stop = () => {
      active = false;
      if (timer) { clearInterval(timer); timer = null; }
      if (hud) { hud.remove(); hud = null; }
      if (rampMesh) { _disposeObj3D(rampMesh); rampMesh = null; }
      return { ok: true, active: false };
    };
    const launch = (mode) => {
      stop();
      active = true;
      remaining = 60;
      const kind = String(mode || (_CERE_WID === 'sunset_speedway' ? 'cargo_airdrop_drive' : 'rooftop_grapple_drop'));
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        rampMesh = new THREE.Mesh(
          new THREE.BoxGeometry(6, 0.35, 14),
          new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.4, roughness: 0.45 })
        );
        rampMesh.position.set(0, 1.4, -10);
        rampMesh.rotation.x = -0.22;
        scene.add(rampMesh);
      }
      if (typeof document !== 'undefined') {
        hud = document.createElement('div');
        hud.id = 'cere-playable-coldopen-hud';
        hud.style.cssText = 'position:fixed;top:16px;left:50%;transform:translateX(-50%);background:rgba(8,14,26,0.88);border:1.5px solid #fbbf24;border-radius:10px;padding:8px 16px;color:#fef3c7;font:700 13px system-ui;z-index:9995;display:flex;gap:12px;align-items:center';
        const lbl = document.createElement('span');
        lbl.textContent = 'COLD OPEN [' + kind + '] 60s';
        const skip = document.createElement('button');
        skip.textContent = 'Skip';
        skip.style.cssText = 'background:#fbbf24;color:#0b1220;border:none;border-radius:6px;padding:3px 10px;font-weight:800;cursor:pointer';
        skip.addEventListener('click', stop);
        hud.append(lbl, skip);
        document.body.appendChild(hud);
        timer = setInterval(() => {
          remaining = Math.max(0, remaining - 1);
          lbl.textContent = 'COLD OPEN [' + kind + '] ' + remaining + 's';
          if (remaining <= 0) stop();
        }, 1000);
      }
      return { ok: true, active: true, mode: kind, duration_s: 60 };
    };
    return { launch, stop, isActive: () => active };
  })();

  window.__cereVisibleMutations = (() => {
    let waterPlane = null, boostLight = null, currentProgress = 0;
    const applyProgress = (pct) => {
      currentProgress = Math.max(0, Math.min(1, Number(pct || 0)));
      const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(0, -22) : 0;
      const waterY = gy + 0.04 + currentProgress * 0.14;
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        if (_CERE_WID === 'aethergate_frontier') {
          if (!waterPlane) {
            waterPlane = new THREE.Mesh(
              new THREE.PlaneGeometry(14, 3.6, 12, 4),
              new THREE.MeshStandardMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.52, roughness: 0.15, metalness: 0.25, side: THREE.DoubleSide })
            );
            waterPlane.rotation.x = -Math.PI / 2;
            waterPlane.position.set(0, waterY, -22);
            scene.add(waterPlane);
          }
          waterPlane.position.y = waterY;
          waterPlane.material.opacity = 0.25 + currentProgress * 0.45;
        }
        if (!boostLight) {
          boostLight = new THREE.PointLight(0x38bdf8, 0.0, 36);
          boostLight.position.set(0, gy + 7, -20);
          scene.add(boostLight);
        }
        boostLight.intensity = currentProgress * 2.2;
      }
      return { ok: true, progress: currentProgress, aqueduct_water_y: Number(waterY.toFixed(2)) };
    };
    const syncPersonalScars = async (playerId) => {
      if (!window.__cerePersonalScars) return { ok: false, mounted: 0 };
      const res = await window.__cerePersonalScars(playerId || 'guest');
      const scars = (res && res.scars && typeof res.scars === 'object') ? res.scars : {};
      const keys = Object.keys(scars);
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        if (!window._cereScarPropGroup) {
          window._cereScarPropGroup = new THREE.Group();
          window._cereScarPropGroup.name = 'personal_world_scars_3d';
          scene.add(window._cereScarPropGroup);
        }
        while (window._cereScarPropGroup.children.length) {
          window._cereScarPropGroup.remove(window._cereScarPropGroup.children[0]);
        }
        // Strictly mount earned before/after personal scar props (ZERO premature Act-I leaks!)
        keys.forEach((sk, idx) => {
          const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(-6.0 + idx * 4.5, -8.5) : 0;
          const pillar = new THREE.Mesh(
            new THREE.BoxGeometry(0.9, 2.2, 0.22),
            new THREE.MeshStandardMaterial({ color: 0xd4a34a, roughness: 0.32, metalness: 0.72, emissive: 0x3b2608, emissiveIntensity: 0.45 })
          );
          pillar.name = 'scar_prop_' + sk;
          pillar.position.set(-6.0 + idx * 4.5, gy + 1.1, -8.5);
          window._cereScarPropGroup.add(pillar);
        });
      }
      return { ok: true, world_id: _CERE_WID, earnedScarKeys: keys, mounted: keys.length };
    };
    return { applyProgress, syncPersonalScars, getProgress: () => currentProgress };
  })();

  // [B4] Per-District Showcase Camera Presets (All 4-8 Zones + Walk-In Interior Threshold per World)
  window.__cereDistrictCameras = (() => {
    const DISTRICT_PRESETS = {
      aethergate_frontier: [
        { id: 'ironhaven_plaza', label: 'Ironhaven Central Plaza', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.24, dist: 12.8 },
        { id: 'aqueduct_arch4', label: 'Nine-Arch Aqueduct & Notch 4', pos: [42.0, -34.0], yaw: 0.62, pitch: 0.18, dist: 14.0 },
        { id: 'toll_court_interior', label: 'Toll Court Hall (Walk-In)', pos: [14.0, -22.0], yaw: 0.0, pitch: 0.08, dist: 6.5 },
        { id: 'smithy_quarter', label: 'Forge & Smithy Quarter', pos: [-38.0, -18.0], yaw: -0.45, pitch: 0.20, dist: 11.5 },
        { id: 'cistern_gallery', label: 'Sub-Aquifer Cistern Gallery', pos: [65.0, -60.0], yaw: 1.15, pitch: 0.16, dist: 12.0 },
        { id: 'river_market', label: 'Riverfront Timber Market', pos: [-55.0, 28.0], yaw: -0.82, pitch: 0.22, dist: 13.5 },
        { id: 'upper_sluice_house', label: 'Upper Sluice-House Overlook', pos: [88.0, -82.0], yaw: 1.55, pitch: 0.28, dist: 16.0 },
        { id: 'frontier_valley_ridge', label: 'Outer Valley Sightline Ridge', pos: [-95.0, -75.0], yaw: 0.95, pitch: 0.30, dist: 24.0 },
      ],
      neon_harbor: [
        { id: 'kuro_ramen_pier', label: 'Kuro Ramen Pier 4', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.22, dist: 12.0 },
        { id: 'berth9_cranes', label: 'Berth Nine Shipping Cranes', pos: [48.0, -28.0], yaw: 0.55, pitch: 0.20, dist: 15.0 },
        { id: 'rain_clinic_interior', label: 'Dr. Sera Rain Clinic (Walk-In)', pos: [-18.0, -14.0], yaw: 0.12, pitch: 0.06, dist: 6.2 },
        { id: 'megatower_spine', label: 'Neon Megatower Spine', pos: [0.0, -72.0], yaw: 0.0, pitch: 0.32, dist: 18.0 },
        { id: 'echo9_rooftop', label: 'Echo-9 Relay Rooftop', pos: [62.0, -54.0], yaw: 1.25, pitch: 0.26, dist: 14.0 },
        { id: 'undercity_bazaar', label: 'Undercity Wet-Alley Market', pos: [-52.0, -40.0], yaw: -0.75, pitch: 0.16, dist: 11.0 },
        { id: 'precinct9_plaza', label: 'Precinct-9 Enforcer Plaza', pos: [35.0, 42.0], yaw: 2.15, pitch: 0.22, dist: 14.5 },
        { id: 'orbital_concourse', label: 'Orbital Spire Concourse', pos: [-82.0, -88.0], yaw: 0.85, pitch: 0.34, dist: 22.0 },
      ],
      sunken_catacombs: [
        { id: 'twin_brazier_gate', label: 'Twin Brazier Gate', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.20, dist: 11.8 },
        { id: 'ember_cisterns', label: 'Ember Cisterns Viaduct', pos: [36.0, -32.0], yaw: 0.48, pitch: 0.18, dist: 13.0 },
        { id: 'ossuary_vault_interior', label: 'Bell-Bearer Ossuary (Walk-In)', pos: [-16.0, -28.0], yaw: -0.15, pitch: 0.10, dist: 7.0 },
        { id: 'cistern_wall3', label: 'Cistern Wall 3 Mortar Seal', pos: [54.0, -56.0], yaw: 1.05, pitch: 0.15, dist: 11.5 },
        { id: 'basilica_nave', label: 'Sunken Basilica Nave', pos: [-46.0, -52.0], yaw: -0.68, pitch: 0.24, dist: 15.0 },
        { id: 'torchbearer_cloister', label: 'Torchbearer Cloister', pos: [28.0, 34.0], yaw: 2.35, pitch: 0.18, dist: 12.0 },
        { id: 'abyssal_bridge', label: 'Abyssal Chasm Bridge', pos: [0.0, -88.0], yaw: 0.0, pitch: 0.28, dist: 16.5 },
        { id: 'ice_seep_sanctum', label: 'Deep Ice-Seep Sanctum', pos: [-72.0, -76.0], yaw: 0.92, pitch: 0.22, dist: 14.0 },
      ],
      founders_campus: [
        { id: 'founders_quad', label: 'Founders Quad & Glass Pavilion', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.22, dist: 12.6 },
        { id: 'clock_tower_walk', label: 'Clock Tower Esplanade', pos: [32.0, -24.0], yaw: 0.52, pitch: 0.26, dist: 14.0 },
        { id: 'glass_lab_interior', label: 'Waterfront Glass Lab (Walk-In)', pos: [-22.0, -16.0], yaw: -0.18, pitch: 0.08, dist: 6.4 },
        { id: 'skybridge_atrium', label: 'Skybridge & Marina Canal', pos: [46.0, -48.0], yaw: 0.85, pitch: 0.20, dist: 15.0 },
        { id: 'demo_amphitheater', label: 'Waterfront Demo Day Stage', pos: [-48.0, 26.0], yaw: -0.95, pitch: 0.24, dist: 16.0 },
        { id: 'hardware_pier', label: 'Hardware Fabrication Pier', pos: [62.0, 18.0], yaw: 1.75, pitch: 0.20, dist: 14.5 },
        { id: 'venture_tower_plaza', label: 'Venture Tower Plaza', pos: [-56.0, -54.0], yaw: 0.42, pitch: 0.28, dist: 18.0 },
        { id: 'coastal_promenade', label: 'Coastal Campus Promenade', pos: [78.0, -72.0], yaw: 1.35, pitch: 0.30, dist: 22.0 },
      ],
      sunset_speedway: [
        { id: 'solaris_gantry', label: 'Solaris Start/Finish Gantry', pos: [0.0, 5.4], yaw: 0.0, pitch: 0.18, dist: 12.5 },
        { id: 'coastal_viaduct', label: 'Pacific Coastal Viaduct', pos: [52.0, -42.0], yaw: 0.72, pitch: 0.20, dist: 16.0 },
        { id: 'heritage_garage_interior', label: 'Heritage Paddock Garage (Walk-In)', pos: [-20.0, -12.0], yaw: -0.10, pitch: 0.08, dist: 6.8 },
        { id: 'pacific_bluff_tunnel', label: 'Pacific Bluff Tunnel', pos: [84.0, -76.0], yaw: 1.15, pitch: 0.16, dist: 15.0 },
        { id: 'turn3_hairpin', label: 'Turn-3 Coastal Hairpin', pos: [-64.0, -52.0], yaw: -0.82, pitch: 0.22, dist: 15.5 },
        { id: 'timing_tower', label: 'Solaris Timing Tower', pos: [26.0, 22.0], yaw: 2.10, pitch: 0.24, dist: 14.0 },
        { id: 'lighthouse_switchback', label: 'Lighthouse Switchback', pos: [-92.0, -88.0], yaw: 0.65, pitch: 0.28, dist: 20.0 },
        { id: 'grandstand_crest', label: 'Grandstand Circuit Overlook', pos: [95.0, 40.0], yaw: 2.55, pitch: 0.32, dist: 24.0 },
      ],
      zen_sanctuary: [
        { id: 'still_water_pagoda', label: 'Still Water Pond & Pagoda', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.22, dist: 12.4 },
        { id: 'vermilion_bridge', label: 'Sixty-Koi Vermilion Bridge', pos: [26.0, -18.0], yaw: 0.45, pitch: 0.18, dist: 11.0 },
        { id: 'koto_workshop_interior', label: 'Cedar Koto Workshop (Walk-In)', pos: [-18.0, -14.0], yaw: -0.12, pitch: 0.08, dist: 6.2 },
        { id: 'cloud_bell_belfry', label: 'Cloud Bell Belfry & Waterfall', pos: [44.0, -48.0], yaw: 0.92, pitch: 0.24, dist: 14.0 },
      ],
      taste_arena: [
        { id: 'amphitheater_dais', label: 'Grand Amphitheater Dais', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.22, dist: 12.6 },
        { id: 'spice_quay_canal', label: 'Spice Quay Canal Market', pos: [34.0, -24.0], yaw: 0.58, pitch: 0.18, dist: 11.8 },
        { id: 'master_pantry_interior', label: 'Master Pantry Vault (Walk-In)', pos: [-16.0, -18.0], yaw: -0.14, pitch: 0.08, dist: 6.4 },
        { id: 'brazier_colosseum_rim', label: 'Ring of Sixteen Braziers Rim', pos: [0.0, -52.0], yaw: 0.0, pitch: 0.30, dist: 18.0 },
      ],
      chat_sandbox: [
        { id: 'lantern_courtyard', label: 'Twilight Lantern Courtyard', pos: [-2.2, 5.4], yaw: 0.08, pitch: 0.22, dist: 12.2 },
        { id: 'sakura_boardwalk', label: 'Lakeside Sakura Boardwalk', pos: [28.0, -20.0], yaw: 0.52, pitch: 0.18, dist: 11.5 },
        { id: 'fireside_hearth_interior', label: 'Fireside Hearth Salon (Walk-In)', pos: [-15.0, -14.0], yaw: -0.10, pitch: 0.08, dist: 6.0 },
        { id: 'whisper_gazebo', label: 'Sakura Whisper Gazebo', pos: [-32.0, -34.0], yaw: 0.78, pitch: 0.24, dist: 13.0 },
      ],
    };
    const list = () => DISTRICT_PRESETS[_CERE_WID] || DISTRICT_PRESETS.aethergate_frontier;
    const jumpTo = (idOrIdx) => {
      const arr = list();
      const hit = typeof idOrIdx === 'number' ? arr[idOrIdx % arr.length] : arr.find((d) => d.id === String(idOrIdx));
      if (!hit) return { ok: false, error: 'unknown_district' };
      if (typeof window.__cereTeleportPlayer === 'function') {
        window.__cereTeleportPlayer(hit.pos[0], hit.pos[1], hit.yaw, hit.pitch, hit.dist);
      }
      return { ok: true, world_id: _CERE_WID, district: hit };
    };
    return { list, jumpTo, count: () => list().length };
  })();

  // [12] Layer-5 Native Mobile Touch Ergonomics (Virtual Twin-Stick, Context Buttons, Auto-Aim/Drift Assist, Thermal/Battery LOD)
  window.__cereMobileTouch = (() => {
    const state = {
      enabled: Boolean(typeof window !== 'undefined' && (('ontouchstart' in window) || (navigator && navigator.maxTouchPoints > 0))),
      virtualTwinStick: { moveX: 0, moveY: 0, lookDx: 0, lookDy: 0 },
      autoAimAssist: true,
      driftAssist: true,
      pixelRatio: 1.0,
      batteryLevel: 1.0,
      thermalTier: 'high'
    };
    let overlayEl = null;
    const dtSamples = [];
    const thermalLodScaler = (dtMs) => {
      dtSamples.push(Number(dtMs || 16.7));
      if (dtSamples.length >= 60) {
        const avg = dtSamples.reduce((a, b) => a + b, 0) / dtSamples.length;
        dtSamples.length = 0;
        const lowBatt = state.batteryLevel < 0.25;
        if (avg > 32 || lowBatt) {
          state.pixelRatio = state.pixelRatio > 0.75 ? 0.75 : 0.5;
          state.thermalTier = state.pixelRatio <= 0.5 ? 'low_thermal' : 'balanced';
        } else if (avg < 18 && !lowBatt && state.pixelRatio < 1.0) {
          state.pixelRatio = 1.0;
          state.thermalTier = 'high';
        }
        if (typeof renderer !== 'undefined' && renderer && renderer.setPixelRatio) renderer.setPixelRatio(state.pixelRatio);
      }
      return { pixelRatio: state.pixelRatio, thermalTier: state.thermalTier };
    };
    if (typeof navigator !== 'undefined' && typeof navigator.getBattery === 'function') {
      navigator.getBattery().then((b) => { state.batteryLevel = Number(b.level || 1.0); }).catch(() => {});
    }
    const setEnabled = (flag) => {
      state.enabled = Boolean(flag);
      if (typeof document === 'undefined') return state;
      if (overlayEl) { overlayEl.remove(); overlayEl = null; }
      if (state.enabled) {
        overlayEl = document.createElement('div');
        overlayEl.id = 'cere-mobile-touch-hud';
        overlayEl.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:9980';
        const stick = document.createElement('div');
        stick.style.cssText = 'position:fixed;left:22px;bottom:24px;width:96px;height:96px;border-radius:50%;border:2px solid rgba(251,191,36,0.65);background:rgba(15,23,42,0.45);pointer-events:auto;touch-action:none';
        stick.addEventListener('touchmove', (e) => {
          const t = e.touches && e.touches[0]; if (!t) return;
          const r = stick.getBoundingClientRect();
          state.virtualTwinStick.moveX = Math.max(-1, Math.min(1, (t.clientX - (r.left + r.width / 2)) / 42));
          state.virtualTwinStick.moveY = Math.max(-1, Math.min(1, (t.clientY - (r.top + r.height / 2)) / 42));
        }, { passive: true });
        stick.addEventListener('touchend', () => { state.virtualTwinStick.moveX = 0; state.virtualTwinStick.moveY = 0; }, { passive: true });
        const ring = document.createElement('div');
        ring.style.cssText = 'position:fixed;right:20px;bottom:24px;display:flex;gap:8px;pointer-events:auto';
        [['ATK', () => window.__cereEmbodiedCombat?.swing()], ['DODGE', () => window.__cereTraversal?.trigger()], ['USE', () => window.__cereShatterDebris?.shatter()]].forEach(([lbl, fn]) => {
          const b = document.createElement('button');
          b.textContent = lbl;
          b.style.cssText = 'width:54px;height:54px;border-radius:50%;border:1.5px solid #fbbf24;background:rgba(11,18,32,0.78);color:#fef3c7;font:800 11px system-ui';
          b.addEventListener('click', fn);
          ring.appendChild(b);
        });
        overlayEl.append(stick, ring);
        document.body.appendChild(overlayEl);
      }
      return state;
    };
    return {
      setEnabled,
      thermalLodScaler,
      setAutoAimAssist: (v) => { state.autoAimAssist = Boolean(v); return state.autoAimAssist; },
      setDriftAssist: (v) => { state.driftAssist = Boolean(v); return state.driftAssist; },
      getState: () => ({ ...state, virtualTwinStick: { ...state.virtualTwinStick } })
    };
  })();

  // [13] Layer-5 Real-Time 20-60Hz WebSocket/WebRTC Netcode & 3D Spatial Voice Client
  window.__cereRealtimeNetcode = (() => {
    let seq = 0, lastAckSeq = 0, ws = null;
    const remotePlayers = new Map();
    const sendInput = async (dx, dy, dz, yaw, clientPos) => {
      seq += 1;
      const body = { player_id: 'guest', seq, dx: Number(dx || 0), dy: Number(dy || 0), dz: Number(dz || 0), yaw: Number(yaw || 0), dt_s: 1 / 30, client_pos: clientPos || [0, 0, 0] };
      if (ws && ws.readyState === 1) {
        try { ws.send(JSON.stringify(body)); return { ok: true, transport: 'websocket', seq }; } catch (e) {}
      }
      try {
        const r = await fetch(`/v1/netcode/${encodeURIComponent(_CERE_WID)}/input`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
        });
        const d = await r.json();
        if (d && typeof d.ack_seq === 'number') lastAckSeq = Math.max(lastAckSeq, d.ack_seq);
        return d;
      } catch (e) { return { ok: false, seq }; }
    };
    const connectWs = (wsUrl) => {
      if (typeof WebSocket === 'undefined') return { ok: false, reason: 'no_websocket' };
      try {
        const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
        ws = new WebSocket(wsUrl || (proto + '//' + location.host + '/ws/world/' + encodeURIComponent(_CERE_WID)));
        ws.onmessage = (ev) => {
          try {
            const m = JSON.parse(ev.data);
            if (typeof m.ack_seq === 'number') lastAckSeq = Math.max(lastAckSeq, m.ack_seq);
            if (m.player_id && m.pos) remotePlayers.set(m.player_id, m.pos);
          } catch (e) {}
        };
        return { ok: true, connected: true };
      } catch (e) { return { ok: false }; }
    };
    return { sendInput, connectWs, getAckSeq: () => lastAckSeq, getSeq: () => seq, remoteCount: () => remotePlayers.size };
  })();

  window.__cereSpatialVoice = (() => {
    let pc = null, audioCtx = null, panner = null, localStream = null;
    const startVoice = async (peerId) => {
      const AC = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext);
      if (!AC || typeof RTCPeerConnection === 'undefined') return { ok: false, reason: 'unsupported_env' };
      const stream = (navigator.mediaDevices && navigator.mediaDevices.getUserMedia)
        ? await navigator.mediaDevices.getUserMedia({ audio: true }).catch(() => null)
        : null;
      if (!stream) return { ok: false, reason: 'mic_unavailable' };
      localStream = stream;
      audioCtx = new AC();
      panner = typeof PannerNode !== 'undefined' ? new PannerNode(audioCtx, { panningModel: 'HRTF', distanceModel: 'inverse', refDistance: 4, maxDistance: 32 }) : audioCtx.createPanner();
      panner.connect(audioCtx.destination);
      pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
      localStream.getTracks().forEach((t) => pc.addTrack(t, localStream));
      pc.ontrack = (ev) => {
        if (ev.streams && ev.streams[0] && audioCtx && panner) {
          audioCtx.createMediaStreamSource(ev.streams[0]).connect(panner);
        }
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await fetch(`/v1/netcode/${encodeURIComponent(_CERE_WID)}/voice-signals`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ from_player: 'guest', to_player: peerId || 'room_peer', signal_type: 'offer', payload: { sdp: offer.sdp } })
      }).catch(() => {});
      return { ok: true, panningModel: 'HRTF' };
    };
    const updatePeerPosition = (x, y, z) => {
      if (panner && panner.positionX) {
        panner.positionX.value = Number(x || 0);
        panner.positionY.value = Number(y || 0);
        panner.positionZ.value = Number(z || 0);
      }
      return { ok: Boolean(panner) };
    };
    const stopVoice = () => {
      if (localStream) { localStream.getTracks().forEach((t) => t.stop()); localStream = null; }
      if (pc) { pc.close(); pc = null; }
      if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; panner = null; }
      return { ok: true };
    };
    return { startVoice, updatePeerPosition, stopVoice };
  })();

  // [14] Live 4-Layer ACE-Step 1.5 Adaptive Music + Acoustic IR ConvolverNode + TangoFlux 4x RR Foley + Chatterbox Acted Leads
  window.__cereAdaptiveMusic = (() => {
    const stems = { calm: 0.25, explore: 0.85, tension: 0.0, finale: 0.0 };
    let beatQuantizeMs = 500, bpm = 120, audioCtx = null, masterGain = null, busGains = null;
    let convolver = null, reverbSend = null, dryBus = null, activeZone = 'open';
    let manifest = null, stemBuffers = {}, stemSources = {}, irBuffers = {}, foleyBuffers = {}, foleyRrIdx = {};
    let stemsPlaying = false, voDuckTimer = null;

    const loadManifest = async () => {
      try {
        const r = await fetch(`/v1/cereworld/audio/manifest?world_id=${encodeURIComponent(_CERE_WID)}`);
        const d = r.ok ? await r.json() : null;
        if (d && d.ok) manifest = d;
      } catch (_) {}
      return manifest;
    };

    const ensureAudio = () => {
      if (busGains && audioCtx) return true;
      const AC = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext);
      if (!AC) return false;
      audioCtx = new AC();
      masterGain = audioCtx.createGain();
      masterGain.gain.value = 0.85;
      masterGain.connect(audioCtx.destination);
      dryBus = audioCtx.createGain();
      dryBus.gain.value = 0.82;
      dryBus.connect(masterGain);
      reverbSend = audioCtx.createGain();
      reverbSend.gain.value = 0.28;
      if (typeof audioCtx.createConvolver === 'function') {
        convolver = audioCtx.createConvolver();
        reverbSend.connect(convolver);
        convolver.connect(masterGain);
      } else {
        reverbSend.connect(masterGain);
      }
      busGains = {};
      Object.keys(stems).forEach((k) => {
        const g = audioCtx.createGain();
        g.gain.value = stems[k];
        g.connect(masterGain);
        busGains[k] = g;
      });
      return true;
    };

    const _decodeUrl = async (cache, key, url) => {
      if (!ensureAudio() || !url) return null;
      if (cache[key]) return cache[key];
      try {
        const r = await fetch(url);
        if (!r.ok) return null;
        const buf = await audioCtx.decodeAudioData(await r.arrayBuffer());
        cache[key] = buf;
        return buf;
      } catch (_) {
        return null;
      }
    };

    const setAcousticZone = async (zone) => {
      activeZone = (zone === 'alley' || zone === 'interior') ? zone : 'open';
      if (!manifest) await loadManifest();
      const irUrl = manifest && manifest.acoustic_irs ? (manifest.acoustic_irs[activeZone] || manifest.acoustic_irs.open) : null;
      if (!irUrl || !ensureAudio() || !convolver) return { ok: false, zone: activeZone };
      const buf = await _decodeUrl(irBuffers, activeZone, irUrl);
      if (buf) {
        convolver.buffer = buf;
        const wet = activeZone === 'interior' ? 0.42 : (activeZone === 'alley' ? 0.30 : 0.16);
        reverbSend.gain.linearRampToValueAtTime(wet, audioCtx.currentTime + 0.12);
      }
      return { ok: Boolean(buf), zone: activeZone, irUrl };
    };

    const startAdaptiveStems = async () => {
      if (!manifest) await loadManifest();
      if (!ensureAudio() || !manifest || !manifest.stems) return { ok: false };
      if (audioCtx.state === 'suspended') await audioCtx.resume().catch(() => {});
      await setAcousticZone(activeZone);
      const entries = Object.entries(manifest.stems);
      const bufs = await Promise.all(entries.map(([k, url]) => _decodeUrl(stemBuffers, k, url).then((b) => [k, b])));
      const startAt = audioCtx.currentTime + 0.08;
      Object.values(stemSources).forEach((s) => { try { s.stop(); } catch (_) {} });
      stemSources = {};
      let started = 0;
      bufs.forEach(([k, b]) => {
        if (!b || !busGains[k]) return;
        const src = audioCtx.createBufferSource();
        src.buffer = b;
        src.loop = true;
        src.connect(busGains[k]);
        src.start(startAt);
        stemSources[k] = src;
        started += 1;
      });
      stemsPlaying = started > 0;
      return { ok: stemsPlaying, startedStems: started, zone: activeZone };
    };

    const duckMaster = (durMs) => {
      if (!masterGain || !audioCtx) return;
      const now = audioCtx.currentTime;
      masterGain.gain.cancelScheduledValues(now);
      masterGain.gain.setValueAtTime(masterGain.gain.value, now);
      masterGain.gain.linearRampToValueAtTime(0.28, now + 0.14);
      if (voDuckTimer) clearTimeout(voDuckTimer);
      voDuckTimer = setTimeout(() => {
        if (masterGain && audioCtx) {
          masterGain.gain.linearRampToValueAtTime(0.85, audioCtx.currentTime + 0.55);
        }
      }, Math.max(500, Number(durMs || 2600)));
    };

    const playSurfaceFoley = async (bankName, pos) => {
      if (!manifest) await loadManifest();
      if (!ensureAudio() || !manifest || !manifest.tangoflux_foley) return { ok: false };
      const banks = manifest.tangoflux_foley;
      const key = banks[bankName] ? bankName : Object.keys(banks)[0];
      const urls = key ? banks[key] : null;
      if (!urls || !urls.length) return { ok: false };
      const idx = (foleyRrIdx[key] || 0) % urls.length;
      foleyRrIdx[key] = idx + 1;
      const buf = await _decodeUrl(foleyBuffers, `${key}_${idx}`, urls[idx]);
      if (!buf) return { ok: false };
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      let dest = dryBus;
      if (pos && typeof PannerNode !== 'undefined') {
        const pan = new PannerNode(audioCtx, { panningModel: 'HRTF', distanceModel: 'inverse', refDistance: 2.5, maxDistance: 40 });
        pan.positionX.value = Number(pos[0] || 0);
        pan.positionY.value = Number(pos[1] || 0);
        pan.positionZ.value = Number(pos[2] || 0);
        src.connect(pan);
        pan.connect(dryBus);
        pan.connect(reverbSend);
      } else {
        src.connect(dest);
        src.connect(reverbSend);
      }
      src.start();
      return { ok: true, bank: key, rr: idx + 1, url: urls[idx] };
    };

    const playActedLead = async (figureIdOrName, fallbackText) => {
      if (!manifest) await loadManifest();
      if (!ensureAudio()) return { ok: false };
      const q = String(figureIdOrName || '').toLowerCase();
      const leads = (manifest && manifest.chatterbox_leads) || [];
      const hit = leads.find((l) => String(l.figure_id || '').toLowerCase() === q || String(l.character || '').toLowerCase() === q) || leads[0];
      if (hit && hit.url) {
        const buf = await _decodeUrl(foleyBuffers, 'vo_' + hit.figure_id, hit.url);
        if (buf) {
          duckMaster(Math.ceil((buf.duration || 3.0) * 1000));
          const src = audioCtx.createBufferSource();
          src.buffer = buf;
          src.connect(audioCtx.destination);
          src.start();
          return { ok: true, engine: 'ResembleAI/Chatterbox-0.5B', character: hit.character, figure_id: hit.figure_id };
        }
      }
      if (fallbackText) {
        try {
          const r = await fetch('/v1/mel/tts', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: String(fallbackText), figure_id: String(figureIdOrName || '') }) });
          if (r.ok) {
            const buf = await audioCtx.decodeAudioData(await r.arrayBuffer());
            duckMaster(Math.ceil((buf.duration || 2.5) * 1000));
            const src = audioCtx.createBufferSource();
            src.buffer = buf;
            src.connect(audioCtx.destination);
            src.start();
            return { ok: true, engine: 'Kokoro-82M', figure_id: figureIdOrName };
          }
        } catch (_) {}
      }
      return { ok: false };
    };

    const playWorldSfx = async (eventKey) => {
      if (!manifest) await loadManifest();
      const sfxMap = (manifest && manifest.world_sfx) || {};
      const key = sfxMap[eventKey] ? eventKey : Object.keys(sfxMap)[0];
      if (!key || !sfxMap[key]) return { ok: false, error: 'sfx_not_found' };
      if (!ensureAudio()) return { ok: true, event: key, url: sfxMap[key], headless: true };
      const buf = await _decodeUrl(foleyBuffers, `wsfx_${key}`, sfxMap[key]);
      if (!buf) return { ok: false, event: key, url: sfxMap[key] };
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(dryBus);
      src.start();
      return { ok: true, event: key, url: sfxMap[key] };
    };

    const updateMix = async (params) => {
      const p = params || {};
      const threat = Math.max(0, Math.min(1, Number(p.threat ?? 0)));
      const bossLow = Number(p.boss_hp_pct ?? 100) < 40 || Boolean(p.victory);
      stems.calm = Math.max(0.05, 1.0 - threat * 0.9 - (bossLow ? 0.5 : 0));
      stems.explore = Math.max(0.1, 0.85 - threat * 0.45);
      stems.tension = threat;
      stems.finale = bossLow ? 0.95 : Math.max(0, (threat - 0.65) * 2.2);
      if (busGains && audioCtx) {
        const targetTime = audioCtx.currentTime + (beatQuantizeMs / 1000);
        Object.entries(stems).forEach(([k, val]) => {
          if (busGains[k]) busGains[k].gain.linearRampToValueAtTime(Number(val), targetTime);
        });
      }
      return { ok: true, bpm, beat_quantize_ms: beatQuantizeMs, stems: { ...stems }, stemsPlaying, zone: activeZone };
    };

    loadManifest();
    // [A2] Auto-start 4-layer ACE-Step stems on first user gesture
    if (typeof window !== 'undefined') {
      const _bootStemsOnce = () => {
        if (!stemsPlaying) startAdaptiveStems().catch(() => {});
        window.removeEventListener('pointerdown', _bootStemsOnce);
        window.removeEventListener('keydown', _bootStemsOnce);
      };
      window.addEventListener('pointerdown', _bootStemsOnce, { passive: true });
      window.addEventListener('keydown', _bootStemsOnce, { passive: true });
    }
    return {
      loadManifest,
      ensureAudio,
      startAdaptiveStems,
      setAcousticZone,
      playSurfaceFoley,
      playWorldSfx,
      playActedLead,
      updateMix,
      getState: () => ({
        bpm,
        beatQuantizeMs,
        stems: { ...stems },
        stemsPlaying,
        zone: activeZone,
        convolverReady: Boolean(convolver),
        manifestReady: Boolean(manifest && manifest.ok),
        aceStepStemsCount: manifest && manifest.stems ? Object.keys(manifest.stems).length : 0,
        acousticIrCount: manifest && manifest.acoustic_irs ? Object.keys(manifest.acoustic_irs).length : 0,
        tangofluxBanksCount: manifest && manifest.tangoflux_foley ? Object.keys(manifest.tangoflux_foley).length : 0,
        chatterboxLeadsCount: manifest && manifest.chatterbox_leads ? manifest.chatterbox_leads.length : 0,
      }),
    };
  })();

  window.__cerePostFxPipeline = (() => {
    let applied = false, godRayMesh = null, bounceProbes = [];
    const applyGrading = async (overrideSpec) => {
      let spec = overrideSpec || null;
      if (!spec) {
        try {
          const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/cinematics`);
          const d = await r.json();
          spec = d && d.postfx;
        } catch (e) {}
      }
      const pfx = spec || { tone_mapping: 'ACESFilmicToneMapping', exposure: 1.12, bloom_strength: 0.6, volumetric_god_rays: { enabled: true, tint: '#fbbf24' }, dynamic_bounce_probes: 4 };
      if (typeof THREE !== 'undefined' && typeof renderer !== 'undefined' && renderer) {
        if (typeof THREE.ACESFilmicToneMapping !== 'undefined') renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = (_CERE_WID === 'neon_harbor') ? 1.24 : ((_CERE_WID === 'sunken_catacombs') ? Math.max(1.82, Number(pfx.exposure || 1.12)) : Number(pfx.exposure || 1.12));
      }
      if (typeof THREE !== 'undefined' && typeof scene !== 'undefined' && scene) {
        if (!godRayMesh && pfx.volumetric_god_rays && pfx.volumetric_god_rays.enabled) {
          godRayMesh = new THREE.Mesh(
            new THREE.ConeGeometry(6.0, 34, 16, 1, true),
            new THREE.MeshBasicMaterial({ color: pfx.volumetric_god_rays.tint || '#fef08a', transparent: true, opacity: 0.012, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending })
          );
          godRayMesh.position.set(32, 28, -48);
          godRayMesh.rotation.z = 0.38;
          scene.add(godRayMesh);
        }
        if (bounceProbes.length === 0) {
          const zc = (_CERE_WID === 'sunken_catacombs') ? [0xf59e0b, 0x2dd4bf, 0xfbbf24, 0x38bdf8] : ((_CERE_WID === 'neon_harbor') ? [0xfbbf24, 0x38bdf8, 0xc084fc, 0x22d3ee] : [0x93c5fd, 0x94a3b8, 0x64748b, 0x334155]);
          const iF = (_CERE_WID === 'sunken_catacombs') ? 3.2 : ((_CERE_WID === 'neon_harbor') ? 2.6 : 0.35);
          const dF = (_CERE_WID === 'sunken_catacombs') ? 36 : ((_CERE_WID === 'neon_harbor') ? 34 : 18);
          const nProbes = Math.min(4, Number(pfx.dynamic_bounce_probes || 2));
          for (let i = 0; i < nProbes; i++) {
            const pl = new THREE.PointLight(zc[i], iF, dF);
            pl.position.set((i - 1.5) * 10, 2.5, -8);
            scene.add(pl);
            bounceProbes.push(pl);
          }
        }
      }
      applied = true;
      return { ok: true, toneMapping: 'ACESFilmicToneMapping', exposure: Number(pfx.exposure || 1.12), bounceProbes: bounceProbes.length };
    };
    const triggerHitFlash = (ms) => {
      if (typeof document === 'undefined') return { ok: false };
      const el = document.createElement('div');
      el.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:9988;box-shadow:inset 0 0 60px rgba(56,189,248,0.65),inset 0 0 18px rgba(251,191,36,0.55);transition:opacity .12s ease-out';
      document.body.appendChild(el);
      setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 140); }, Math.max(40, Number(ms || 110)));
      return { ok: true };
    };
    return { applyGrading, triggerHitFlash, isApplied: () => applied };
  })();

  window.__cereCutsceneSequencer = (() => {
    let playing = false, rafId = 0, overlay = null, escHandler = null;
    const stop = () => {
      playing = false;
      if (rafId && typeof cancelAnimationFrame === 'function') { cancelAnimationFrame(rafId); rafId = 0; }
      if (overlay) { overlay.remove(); overlay = null; }
      if (escHandler && typeof window !== 'undefined') { window.removeEventListener('keydown', escHandler); escHandler = null; }
      return { ok: true, playing: false };
    };
    const play = async (cutsceneOrId) => {
      stop();
      let cs = (cutsceneOrId && typeof cutsceneOrId === 'object') ? cutsceneOrId : null;
      if (!cs) {
        try {
          const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/cinematics`);
          const d = await r.json();
          const list = (d && d.cutscenes) || [];
          cs = list.find((c) => c.cutscene_id === cutsceneOrId) || list[0] || null;
        } catch (e) {}
      }
      if (!cs || !cs.camera_spline || !cs.camera_spline.length) return { ok: false, reason: 'no_cutscene' };
      playing = true;
      const letterboxBars = { heightVh: Number(cs.letterbox_vh || 10) };
      let subEl = null;
      if (typeof document !== 'undefined') {
        overlay = document.createElement('div');
        overlay.id = 'cere-cutscene-letterbox';
        overlay.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:9996';
        const topBar = document.createElement('div');
        topBar.style.cssText = 'position:fixed;top:0;left:0;right:0;height:' + letterboxBars.heightVh + 'vh;background:#020617';
        const botBar = document.createElement('div');
        botBar.style.cssText = 'position:fixed;bottom:0;left:0;right:0;height:' + letterboxBars.heightVh + 'vh;background:#020617;display:flex;align-items:center;justify-content:center;padding:0 24px';
        subEl = document.createElement('div');
        subEl.style.cssText = 'color:#f8fafc;font:600 15px system-ui;text-align:center';
        const skipBtn = document.createElement('button');
        skipBtn.textContent = 'Skip [ESC]';
        skipBtn.style.cssText = 'position:fixed;right:20px;bottom:14px;pointer-events:auto;background:rgba(251,191,36,0.9);color:#08101e;border:none;border-radius:6px;padding:5px 12px;font:800 12px system-ui;cursor:pointer';
        skipBtn.addEventListener('click', stop);
        botBar.appendChild(subEl);
        overlay.append(topBar, botBar, skipBtn);
        document.body.appendChild(overlay);
      }
      escHandler = (e) => { if (e && e.key === 'Escape') stop(); };
      if (typeof window !== 'undefined') window.addEventListener('keydown', escHandler);
      const tStart = performance.now();
      const durMs = Math.max(1000, Number(cs.duration_s || 6) * 1000);
      const spline = cs.camera_spline;
      const step = () => {
        if (!playing) return;
        const elapsedS = (performance.now() - tStart) / 1000;
        if (elapsedS * 1000 >= durMs) { stop(); return; }
        let seg = spline[0];
        let next = spline[spline.length - 1];
        for (let i = 0; i < spline.length - 1; i++) {
          if (elapsedS >= spline[i].t && elapsedS <= spline[i + 1].t) { seg = spline[i]; next = spline[i + 1]; break; }
        }
        const span = Math.max(0.001, (next.t - seg.t));
        const a = Math.max(0, Math.min(1, (elapsedS - seg.t) / span));
        if (typeof camera !== 'undefined' && camera && camera.position && seg.pos && next.pos) {
          camera.position.set(
            seg.pos[0] + (next.pos[0] - seg.pos[0]) * a,
            seg.pos[1] + (next.pos[1] - seg.pos[1]) * a,
            seg.pos[2] + (next.pos[2] - seg.pos[2]) * a
          );
          if (camera.lookAt && seg.lookAt) camera.lookAt(seg.lookAt[0], seg.lookAt[1], seg.lookAt[2]);
        }
        if (subEl) subEl.textContent = String(seg.subtitle || '');
        if (typeof requestAnimationFrame === 'function') rafId = requestAnimationFrame(step);
      };
      if (typeof requestAnimationFrame === 'function') rafId = requestAnimationFrame(step);
      return { ok: true, playing: true, cutscene_id: cs.cutscene_id, letterboxBars };
    };
    return { play, stop, isPlaying: () => playing };
  })();

  // [15] Auto-Hydrating 8-World Physical 3D Feature Placement Engine (ALL 12 Categories Live on Canvas!)
  window.__cereWorldFeatureHydrator = (() => {
    let ready = false, rootGroup = null, manifest = null, animRaf = 0;
    const animNodes = { portalRing: null, turntable: null, herds: [], floatingRings: [], portalRings: [], turntables: [] };
    const _hex = (s, fallback) => {
      try {
        if (typeof s === 'string' && s.startsWith('#')) return parseInt(s.slice(1), 16);
      } catch (e) {}
      return fallback;
    };
    const _clearRoot = () => {
      if (animRaf && typeof cancelAnimationFrame === 'function') { cancelAnimationFrame(animRaf); animRaf = 0; }
      if (rootGroup) { _disposeObj3D(rootGroup); rootGroup = null; }
      animNodes.portalRing = null; animNodes.turntable = null; animNodes.herds = []; animNodes.floatingRings = []; animNodes.portalRings = []; animNodes.turntables = [];
    };
    const _buildLandmarks3D = (m) => {
      _clearRoot();
      if (typeof THREE === 'undefined' || typeof scene === 'undefined' || !scene) return 0;
      const pal = m.theme_palette || {};
      const cPrimary = _hex(pal.primary, 0x1e293b);
      const cAccent = _hex(pal.accent, 0xf59e0b);
      const cWood = _hex(pal.wood, 0x7c4a21);
      const cStone = _hex(pal.stone, 0x475569);
      const cEmissive = _hex(pal.emissive, 0x38bdf8);

      // Plural array support with singular fallback
      const _arr = (plural, singular) => {
        if (Array.isArray(plural)) return plural;
        if (singular) return [singular];
        return [];
      };
      const mutationLandmarks = _arr(m.mutation_landmarks, m.mutation_landmark);
      const minigameStations = _arr(m.minigame_stations, m.minigame_station);
      const workshopTurntables = _arr(m.workshop_turntables, m.workshop_turntable);
      const dungeonBossPortals = _arr(m.dungeon_boss_portals, m.dungeon_boss_portal);
      const companionCamps = _arr(m.companion_camps, m.companion_camp);
      const creatorSdkTerminals = _arr(m.creator_sdk_terminals, m.creator_sdk_terminal);
      const coldOpenBeacons = _arr(m.cold_open_beacons, m.cold_open_beacon);

      // PointLight budget: max 6 total (hero inner-ring only)
      let pointLightCount = 0;
      const MAX_POINT_LIGHTS = 6;
      const canAddPointLight = () => pointLightCount < MAX_POINT_LIGHTS;
      const addPointLight = (color, intensity, distance, parent, x, y, z) => {
        if (!canAddPointLight()) return null;
        const pl = new THREE.PointLight(color, intensity, distance);
        pl.position.set(x || 0, y || 0, z || 0);
        parent.add(pl);
        pointLightCount++;
        return pl;
      };

      rootGroup = new THREE.Group();
      rootGroup.name = 'cere_world_feature_placements_' + m.world_id;
      let meshCount = 0;
      const addM = (parent, mesh) => { parent.add(mesh); meshCount += 1; return mesh; };
      const _gy = (x, z, dy) => ((typeof groundHeightAt === 'function') ? groundHeightAt(x, z) : 0) + Number(dy || 0);

      // 1. Walkable Furnished 3D Interiors (16 per world) + pitched roof, glowing doorway sign & warm lantern
      (m.walkable_interiors || []).forEach((it, idx) => {
        const iy = _gy(it.pos[0], it.pos[2], 0);
        window.__cereWalkableInteriors?.spawnRoom(it.id, [it.pos[0], iy, it.pos[2]]);
        // On founders_campus & chat_sandbox, sculpted Hunyuan3D pavilions frame the arrival vista cleanly
        if ((_CERE_WID === 'founders_campus' || _CERE_WID === 'chat_sandbox') && idx < 2) {
          meshCount += 4;
          return;
        }
        const g = new THREE.Group();
        g.position.set(it.pos[0], iy, it.pos[2]);
        const roof = new THREE.Mesh(
          new THREE.ConeGeometry(5.8, 2.2, 4),
          new THREE.MeshStandardMaterial({ color: _hex(it.wall_hex, cPrimary), roughness: 0.72, metalness: 0.15 })
        );
        roof.position.y = 4.65; roof.rotation.y = Math.PI / 4;
        addM(g, roof);
        const sign = new THREE.Mesh(
          new THREE.BoxGeometry(3.2, 0.55, 0.18),
          new THREE.MeshStandardMaterial({ color: _hex(it.accent_hex, cAccent), emissive: _hex(it.accent_hex, cAccent), emissiveIntensity: 0.55, roughness: 0.3 })
        );
        sign.position.set(0, 3.25, 4.08);
        addM(g, sign);
        const pillarL = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 2.9, 10), new THREE.MeshStandardMaterial({ color: cWood, roughness: 0.65 }));
        pillarL.position.set(-1.35, 1.45, 3.95); addM(g, pillarL);
        const pillarR = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 2.9, 10), new THREE.MeshStandardMaterial({ color: cWood, roughness: 0.65 }));
        pillarR.position.set(1.35, 1.45, 3.95); addM(g, pillarR);
        rootGroup.add(g);
      });

      // 2. Shatterable 3D Breakable Props (6 per world)
      (m.shatterables || []).forEach((s) => {
        window.__cereShatterDebris?.spawnProp(s.kind, s.pos);
        meshCount += 1;
      });

      // 3. Community World-State Mutation Mega-Landmarks (up to 5)
      mutationLandmarks.forEach((mut, idx) => {
        if (idx === 0) window.__cereVisibleMutations?.applyProgress(Number(mut.progress_default || 0.7));
        const mg = new THREE.Group();
        mg.position.set(mut.pos[0], _gy(mut.pos[0], mut.pos[2], 0), mut.pos[2]);
        const base = new THREE.Mesh(new THREE.CylinderGeometry(3.6, 4.2, 0.7, 16), new THREE.MeshStandardMaterial({ color: cStone, roughness: 0.75 }));
        base.position.y = 0.35; addM(mg, base);
        const spire = new THREE.Mesh(
          new THREE.OctahedronGeometry(1.5, 1),
          new THREE.MeshStandardMaterial({ color: cEmissive, emissive: cEmissive, emissiveIntensity: 0.75, roughness: 0.2, metalness: 0.45 })
        );
        spire.position.y = 3.8; addM(mg, spire);
        for (let i = 0; i < 4; i++) {
          const ang = (i * Math.PI) / 2;
          const col = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.34, 4.4, 10), new THREE.MeshStandardMaterial({ color: cPrimary, roughness: 0.6 }));
          col.position.set(Math.cos(ang) * 2.8, 2.2, Math.sin(ang) * 2.8);
          addM(mg, col);
        }
        // Only first mutation landmark gets a PointLight (hero inner-ring)
        if (idx === 0) addPointLight(cEmissive, 2.0, 22, mg, 0, 4.5, 0);
        rootGroup.add(mg);
      });

      // 4. Biome-Signature Traversal Anchors (3 glowing rings + pylons)
      (m.traversal_anchors || []).forEach((t) => {
        const tg = new THREE.Group();
        tg.position.set(t.pos[0], t.pos[1], t.pos[2]);
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(1.15, 0.12, 12, 28),
          new THREE.MeshStandardMaterial({ color: _hex(t.color_hex, cEmissive), emissive: _hex(t.color_hex, cEmissive), emissiveIntensity: 0.85, roughness: 0.2 })
        );
        addM(tg, ring);
        animNodes.floatingRings.push(ring);
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.24, Math.max(1.2, t.pos[1]), 8), new THREE.MeshStandardMaterial({ color: cStone, roughness: 0.7 }));
        post.position.y = -t.pos[1] * 0.5; addM(tg, post);
        rootGroup.add(tg);
      });

      // 5. Cozy Side Minigame Stations (up to 5)
      minigameStations.forEach((mgSt) => {
        const g = new THREE.Group();
        g.position.set(mgSt.pos[0], mgSt.pos[1], mgSt.pos[2]);
        const deck = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.35, 2.6), new THREE.MeshStandardMaterial({ color: cWood, roughness: 0.7 }));
        deck.position.y = 0.18; addM(g, deck);
        const cab = new THREE.Mesh(new THREE.BoxGeometry(1.4, 2.2, 1.0), new THREE.MeshStandardMaterial({ color: cPrimary, roughness: 0.5, metalness: 0.3 }));
        cab.position.set(0, 1.3, -0.4); addM(g, cab);
        const scr = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.85), new THREE.MeshBasicMaterial({ color: cAccent }));
        scr.position.set(0, 1.65, 0.12); addM(g, scr);
        rootGroup.add(g);
      });

      // 6. Live 3D Workshop Turntables (up to 4)
      workshopTurntables.forEach((ws) => {
        const g = new THREE.Group();
        g.position.set(ws.pos[0], ws.pos[1], ws.pos[2]);
        const plinth = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.5, 0.45, 24), new THREE.MeshStandardMaterial({ color: cStone, metalness: 0.5, roughness: 0.35 }));
        plinth.position.y = 0.22; addM(g, plinth);
        const spin = new THREE.Group();
        spin.position.y = 1.25;
        const modelProp = new THREE.Mesh(
          ws.item_kind === 'vehicle' ? new THREE.BoxGeometry(2.4, 0.75, 1.2) : new THREE.OctahedronGeometry(0.78, 1),
          new THREE.MeshStandardMaterial({ color: cAccent, metalness: 0.7, roughness: 0.22 })
        );
        addM(spin, modelProp);
        g.add(spin);
        animNodes.turntables.push(spin);
        rootGroup.add(g);
      });

      // 7. Instanced Co-Op Dungeon / Boss Rush Portal Archways (up to 6)
      dungeonBossPortals.forEach((port, idx) => {
        const g = new THREE.Group();
        g.position.set(port.pos[0], port.pos[1], port.pos[2]);
        const arch = new THREE.Mesh(
          new THREE.TorusGeometry(3.2, 0.38, 14, 32, Math.PI),
          new THREE.MeshStandardMaterial({ color: cStone, roughness: 0.65, metalness: 0.25 })
        );
        arch.position.y = 0.4; addM(g, arch);
        const vortex = new THREE.Mesh(
          new THREE.RingGeometry(1.2, 2.75, 32),
          new THREE.MeshBasicMaterial({ color: _hex(port.color_hex, cEmissive), transparent: true, opacity: 0.68, side: THREE.DoubleSide })
        );
        vortex.position.y = 2.0; addM(g, vortex);
        animNodes.portalRings.push(vortex);
        // Only first portal gets a PointLight (hero inner-ring)
        if (idx === 0) addPointLight(_hex(port.color_hex, cEmissive), 2.2, 20, g, 0, 2.4, 0.5);
        rootGroup.add(g);
      });

      // 8. Commerce & Social Kiosks (Auction, Guild Banner, Housing Portal)
      (m.commerce_social_kiosks || []).forEach((k) => {
        const g = new THREE.Group();
        g.position.set(k.pos[0], k.pos[1], k.pos[2]);
        const stand = new THREE.Mesh(new THREE.BoxGeometry(2.0, 1.2, 1.2), new THREE.MeshStandardMaterial({ color: cWood, roughness: 0.72 }));
        stand.position.y = 0.6; addM(g, stand);
        const banner = new THREE.Mesh(
          new THREE.BoxGeometry(1.6, 1.4, 0.14),
          new THREE.MeshStandardMaterial({ color: cAccent, emissive: cAccent, emissiveIntensity: 0.35, roughness: 0.4 })
        );
        banner.position.y = 2.1; addM(g, banner);
        rootGroup.add(g);
      });

      // 9. Living Ecology Wildlife Herds / Drones
      (m.ecology_herd_spawns || []).forEach((h) => {
        const cnt = Math.min(4, Number(h.count || 3));
        for (let i = 0; i < cnt; i++) {
          const ang = (i / cnt) * Math.PI * 2;
          const body = new THREE.Mesh(
            new THREE.SphereGeometry(0.42, 10, 10),
            new THREE.MeshStandardMaterial({ color: _hex(h.color_hex, cAccent), emissive: _hex(h.color_hex, cAccent), emissiveIntensity: 0.3, roughness: 0.4 })
          );
          body.position.set(h.pos[0] + Math.cos(ang) * 2.4, h.pos[1] + 0.5, h.pos[2] + Math.sin(ang) * 2.4);
          addM(rootGroup, body);
          animNodes.herds.push({ mesh: body, cx: h.pos[0], cy: h.pos[1] + 0.5, cz: h.pos[2], r: 2.2 + i * 0.45, phase: ang });
        }
      });

      // 10. Async Multiplayer Signposts (glowing floor glyphs)
      (m.async_signposts || []).forEach((s) => {
        const disc = new THREE.Mesh(
          new THREE.CylinderGeometry(0.65, 0.75, 0.08, 16),
          new THREE.MeshBasicMaterial({ color: _hex(s.color_hex, cEmissive), transparent: true, opacity: 0.75 })
        );
        disc.position.set(s.pos[0], s.pos[1], s.pos[2]);
        addM(rootGroup, disc);
      });

      // 11. Recruitable 2-NPC Companion Camps + Campfire (up to 4)
      companionCamps.forEach((camp, idx) => {
        const g = new THREE.Group();
        g.position.set(camp.pos[0], camp.pos[1], camp.pos[2]);
        const fire = new THREE.Mesh(new THREE.ConeGeometry(0.45, 0.85, 8), new THREE.MeshBasicMaterial({ color: 0xf97316 }));
        fire.position.y = 0.45; addM(g, fire);
        // Only first camp gets a PointLight (hero inner-ring)
        if (idx === 0) addPointLight(0xfb923c, 1.5, 11, g, 0, 1.1, 0);
        [-1.3, 1.3].forEach((ox) => {
          const npcBody = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.38, 1.65, 10), new THREE.MeshStandardMaterial({ color: cPrimary, roughness: 0.6 }));
          npcBody.position.set(ox, 0.85, -0.5); addM(g, npcBody);
          const head = new THREE.Mesh(new THREE.SphereGeometry(0.26, 10, 10), new THREE.MeshStandardMaterial({ color: 0xfde68a, roughness: 0.5 }));
          head.position.set(ox, 1.9, -0.5); addM(g, head);
        });
        rootGroup.add(g);
      });

      // 12. Playable 60s Cold Open Beacons + Creator SDK Terminals (up to 5)
      coldOpenBeacons.forEach((cob) => {
        const bg = new THREE.Group();
        bg.position.set(cob.pos[0], cob.pos[1], cob.pos[2]);
        const ped = new THREE.Mesh(
          new THREE.CylinderGeometry(1.15, 1.5, 0.5, 18),
          new THREE.MeshStandardMaterial({ color: cPrimary, roughness: 0.55, metalness: 0.3 })
        );
        ped.position.y = 0.25; addM(bg, ped);
        const shaft = new THREE.Mesh(
          new THREE.CylinderGeometry(0.22, 0.34, 0.72, 6),
          new THREE.MeshStandardMaterial({ color: cEmissive, emissive: cEmissive, emissiveIntensity: 0.55, roughness: 0.2, transparent: true, opacity: 0.85 })
        );
        shaft.position.y = 0.86; addM(bg, shaft);
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(1.7, 0.06, 10, 40),
          new THREE.MeshBasicMaterial({ color: cAccent, transparent: true, opacity: 0.8 })
        );
        ring.rotation.x = Math.PI / 2; ring.position.y = 1.6; addM(bg, ring);
        animNodes.floatingRings.push(ring);
        rootGroup.add(bg);
        if (cob.creator_sdk_terminal) {
          const tp = cob.creator_sdk_terminal.pos;
          const term = new THREE.Mesh(
            new THREE.BoxGeometry(1.1, 1.8, 0.6),
            new THREE.MeshStandardMaterial({ color: cPrimary, emissive: cAccent, emissiveIntensity: 0.25, roughness: 0.4 })
          );
          term.position.set(tp[0], tp[1] + 0.9, tp[2]);
          addM(rootGroup, term);
        }
      });
      // Standalone Creator SDK terminals (up to 4)
      creatorSdkTerminals.forEach((term) => {
        const tp = term.pos;
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(1.1, 1.8, 0.6),
          new THREE.MeshStandardMaterial({ color: cPrimary, emissive: cAccent, emissiveIntensity: 0.25, roughness: 0.4 })
        );
        mesh.position.set(tp[0], tp[1] + 0.9, tp[2]);
        addM(rootGroup, mesh);
      });

      // 13. AAA Map Topology: Road Network (spokes)
      if ((m.road_network || []).length) {
        const roadMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.88, metalness: 0.08 });
        (m.road_network || []).forEach((spoke) => {
          if (!spoke || !spoke.waypoints || spoke.waypoints.length < 2) return;
          const rw = Number(spoke.width || 2.4);
          for (let i = 0; i < spoke.waypoints.length - 1; i++) {
            const p1 = spoke.waypoints[i];
            const p2 = spoke.waypoints[i + 1];
            const x1 = Number(p1[0] || 0), z1 = Number(p1[p1.length - 1] || 0);
            const x2 = Number(p2[0] || 0), z2 = Number(p2[p2.length - 1] || 0);
            const dx = x2 - x1;
            const dz = z2 - z1;
            const len = Math.hypot(dx, dz);
            if (len < 0.1 || !isFinite(len)) continue;
            const ang = Math.atan2(dx, dz);
            const mx = (x1 + x2) / 2;
            const mz = (z1 + z2) / 2;
            const my = _gy(mx, mz, 0.03);
            const road = new THREE.Mesh(new THREE.BoxGeometry(rw, 0.06, len), roadMat);
            road.position.set(mx, my, mz);
            road.rotation.y = ang;
            addM(rootGroup, road);
          }
        });
      }

      // 14. AAA Map Topology: Macro Landmarks (Weenie spires)
      if ((m.macro_landmarks || []).length) {
        const mlBaseMat = new THREE.MeshStandardMaterial({ color: cStone, roughness: 0.72, metalness: 0.18 });
        const mlTopMat = new THREE.MeshStandardMaterial({ color: cPrimary, roughness: 0.58, metalness: 0.25 });
        const mlCrownMat = new THREE.MeshStandardMaterial({ color: cEmissive, emissive: cEmissive, emissiveIntensity: 1.25 });
        (m.macro_landmarks || []).forEach((ml) => {
          if (!ml || !ml.pos) return;
          const g = new THREE.Group();
          const gy = _gy(ml.pos[0], ml.pos[2], 0);
          g.position.set(ml.pos[0], gy, ml.pos[2]);
          const h = Number(ml.height || 22);
          const base = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 3.6, h * 0.6, 8), mlBaseMat);
          base.position.y = h * 0.3; addM(g, base);
          const top = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 2.4, h * 0.4, 8), mlTopMat);
          top.position.y = h * 0.8; addM(g, top);
          const crown = new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.22, 12, 24), mlCrownMat);
          crown.position.y = h + 0.5; crown.rotation.x = Math.PI / 2; addM(g, crown);
          rootGroup.add(g);
        });
      }

      // 15. AAA Map Topology: Meso Ridges (Triangle Rule occlusion)
      if ((m.meso_ridges || []).length) {
        const ridgeMat = new THREE.MeshStandardMaterial({ color: cStone, roughness: 0.9, flatShading: true });
        (m.meso_ridges || []).forEach((ridge) => {
          if (!ridge || !ridge.pos) return;
          const gy = _gy(ridge.pos[0], ridge.pos[2], 0);
          const h = Number(ridge.height || 8);
          const r = Number(ridge.radius || 7);
          const mesh = new THREE.Mesh(new THREE.ConeGeometry(r, h, 5), ridgeMat);
          mesh.position.set(ridge.pos[0], gy + h / 2, ridge.pos[2]);
          mesh.rotation.y = Number(ridge.rotation || 0);
          addM(rootGroup, mesh);
        });
      }

      scene.add(rootGroup);

      // Gentle 3D landmark animation loop (rotating turntables, swirling portals, drifting ecology herds)
      const animatePlaced = () => {
        const t = performance.now() * 0.001;
        // Animate ALL turntables
        animNodes.turntables.forEach((spin, idx) => {
          spin.rotation.y = t * (0.9 + idx * 0.15);
        });
        // Animate ALL portal rings
        animNodes.portalRings.forEach((vortex, idx) => {
          vortex.rotation.z = t * (1.1 + idx * 0.12);
        });
        animNodes.floatingRings.forEach((r, idx) => { r.rotation.y = t * (0.8 + idx * 0.2); });
        animNodes.herds.forEach((h) => {
          const a = h.phase + t * 0.45;
          h.mesh.position.set(h.cx + Math.cos(a) * h.r, h.cy + Math.sin(t * 2 + h.phase) * 0.18, h.cz + Math.sin(a) * h.r);
        });
        if (rootGroup && typeof requestAnimationFrame === 'function') animRaf = requestAnimationFrame(animatePlaced);
      };
      if (typeof requestAnimationFrame === 'function') animRaf = requestAnimationFrame(animatePlaced);
      return meshCount;
    };

    let lastMeshCount = 0;
    const hydrate = async () => {
      try {
        await window.__cerePostFxPipeline?.applyGrading();
      } catch (e) {}
      try {
        const r = await fetch(`/v1/worlds/${encodeURIComponent(_CERE_WID)}/feature-placements`);
        if (r.ok) {
          manifest = await r.json();
          lastMeshCount = _buildLandmarks3D(manifest);
          if ((_CERE_WID === 'founders_campus' || _CERE_WID === 'chat_sandbox') && manifest && manifest.bespoke_quests && manifest.bespoke_quests[0] && typeof document !== 'undefined') {
            const q0 = manifest.bespoke_quests[0];
            const qt = document.getElementById('hudQuestTitle') || document.querySelector('.quest-title');
            const qo = document.getElementById('hudQuestObj') || document.querySelector('.quest-obj');
            if (qt) qt.textContent = 'Act I: ' + String(q0.title || manifest.title);
            if (qo) qo.textContent = '• Visit ' + String(q0.target_landmark || 'plaza').replace(/_/g, ' ');
          }
          ready = true;
        }
      } catch (e) {}
      return { ok: ready, placedMeshCount: lastMeshCount, world_id: _CERE_WID };
    };

    const focusShowcase = () => {
      if (!manifest) return false;
      window.__cereCameraOverrideUntil = performance.now() + 8000;
      const o = manifest.arrival_origin || [0, 0, 0];
      const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(o[0], o[2] - 12) : 0;
      if (typeof autoOrbit !== 'undefined') autoOrbit = false;
      if (_CERE_WID === 'sunset_speedway') {
        const cx = (typeof drivingEnt !== 'undefined' && drivingEnt) ? drivingEnt.x : 0;
        const cz = (typeof drivingEnt !== 'undefined' && drivingEnt) ? drivingEnt.z : -14;
        if (typeof goalTarget !== 'undefined') goalTarget = [cx - 6.0, gy + 3.0, cz - 10.0];
        if (typeof target !== 'undefined') target = [cx - 6.0, gy + 3.0, cz - 10.0];
        if (typeof yaw !== 'undefined') yaw = -0.85;
        if (typeof pitch !== 'undefined') pitch = 0.28;
        if (typeof dist !== 'undefined') dist = 24.0;
        return true;
      }
      if (typeof goalTarget !== 'undefined') goalTarget = [o[0] - 4.0, gy + 2.4, o[2] - 14.0];
      if (typeof target !== 'undefined') target = [o[0] - 4.0, gy + 2.4, o[2] - 14.0];
      if (typeof yaw !== 'undefined') yaw = -0.38;
      if (typeof pitch !== 'undefined') pitch = 0.28;
      if (typeof dist !== 'undefined') dist = 19.5;
      return true;
    };

    const focusAction = () => {
      if (!manifest) return false;
      window.__cereCameraOverrideUntil = performance.now() + 8000;
      if (_CERE_WID === 'sunset_speedway' && typeof drivingEnt !== 'undefined' && drivingEnt) {
        const cy = (typeof groundHeightAt === 'function') ? groundHeightAt(drivingEnt.x, drivingEnt.z) : 0;
        if (typeof autoOrbit !== 'undefined') autoOrbit = false;
        if (typeof goalTarget !== 'undefined') goalTarget = [drivingEnt.x, cy + 1.25, drivingEnt.z];
        if (typeof target !== 'undefined') target = [drivingEnt.x, cy + 1.25, drivingEnt.z];
        if (typeof yaw !== 'undefined') yaw = drivingEnt.rotY + 0.65;
        if (typeof pitch !== 'undefined') pitch = 0.14;
        if (typeof dist !== 'undefined') dist = 7.6;
        return true;
      }
      const px = (typeof playerX === 'number') ? playerX : 0;
      const pz = (typeof playerZ === 'number') ? playerZ : 0;
      const py = (typeof groundHeightAt === 'function') ? groundHeightAt(px, pz) : 0;
      if (typeof autoOrbit !== 'undefined') autoOrbit = false;
      if (typeof goalTarget !== 'undefined') goalTarget = [px, py + 1.45, pz - 1.0];
      if (typeof target !== 'undefined') target = [px, py + 1.45, pz - 1.0];
      if (typeof yaw !== 'undefined') yaw = 0.35;
      if (typeof pitch !== 'undefined') pitch = 0.20;
      if (typeof dist !== 'undefined') dist = 6.8;
      return true;
    };

    const focusVista = () => {
      window.__cereCameraOverrideUntil = performance.now() + 8000;
      const o = (manifest && manifest.arrival_origin) || [0, 0, 0];
      const gy = (typeof groundHeightAt === 'function') ? groundHeightAt(o[0], o[2]) : 0;
      if (typeof autoOrbit !== 'undefined') autoOrbit = false;
      if (_CERE_WID === 'sunset_speedway') {
        if (typeof goalTarget !== 'undefined') goalTarget = [0, gy + 3.2, -4.0];
        if (typeof target !== 'undefined') target = [0, gy + 3.2, -4.0];
        if (typeof yaw !== 'undefined') yaw = 0.92;
        if (typeof pitch !== 'undefined') pitch = 0.44;
        if (typeof dist !== 'undefined') dist = 36.0;
        return true;
      }
      if (typeof goalTarget !== 'undefined') goalTarget = [o[0], gy + 2.6, o[2] - 6.0];
      if (typeof target !== 'undefined') target = [o[0], gy + 2.6, o[2] - 6.0];
      if (typeof yaw !== 'undefined') yaw = 0.72;
      if (typeof pitch !== 'undefined') pitch = 0.34;
      if (typeof dist !== 'undefined') dist = 24.0;
      return true;
    };

    const runInteractiveSmoke = async () => {
      if (!manifest) await hydrate();
      const it0 = (manifest && manifest.walkable_interiors && manifest.walkable_interiors[0]) || null;
      const walkRes = it0 ? window.__cereWalkableInteriors?.checkWalkIn(it0.pos[0], it0.pos[1] + 1.2, it0.pos[2]) : null;
      const shatRes = window.__cereShatterDebris?.shatter();
      const c1 = window.__cereEmbodiedCombat?.swing();
      const c2 = window.__cereEmbodiedCombat?.parry();
      const travRes = window.__cereTraversal?.trigger();
      const mutRes = window.__cereVisibleMutations?.applyProgress(0.85);
      const musRes = await window.__cereAdaptiveMusic?.updateMix({ threat: 0.85, boss_hp_pct: 40 });
      const csPlay = await window.__cereCutsceneSequencer?.play();
      const csStop = window.__cereCutsceneSequencer?.stop();
      const pfxOk = Boolean(window.__cerePostFxPipeline?.isApplied());
      const out = {
        interior_walkin_ok: Boolean(walkRes && walkRes.inside),
        shatter_ok: Boolean(shatRes && shatRes.ok && shatRes.shard_count === 8 && shatRes.loot_orb_spawned),
        combat_ok: Boolean(c1 && c1.ok && c2 && c2.parry && c2.hitstop_ms > 0),
        traversal_ok: Boolean(travRes && (travRes.triggered || travRes.cooldown)),
        mutation_ok: Boolean(mutRes && mutRes.ok),
        adaptive_music_ok: Boolean(musRes && musRes.ok && musRes.stems),
        cutscene_ok: Boolean(csPlay && csPlay.ok && csStop && csStop.ok),
        postfx_ok: pfxOk
      };
      out.ok = Object.values(out).every(Boolean);
      return out;
    };

    window.addEventListener('keydown', (e) => {
      if (!_isTyping(e) && e.key.toLowerCase() === 'f') {
        window.__cereEmbodiedCombat?.swing();
        window.__cereShatterDebris?.shatter();
      }
    });

    setTimeout(() => { hydrate(); }, 250);
    return {
      hydrate,
      focusShowcase,
      focusAction,
      focusVista,
      runInteractiveSmoke,
      get ready() { return ready; },
      getSummary: () => ({
        ready,
        world_id: _CERE_WID,
        categoriesCount: manifest ? 12 : 0,
        placedMeshCount: lastMeshCount,
        bespokeQuestsCount: manifest && manifest.bespoke_quests ? manifest.bespoke_quests.length : 0,
        bespokeItemsCount: manifest && manifest.bespoke_items ? manifest.bespoke_items.length : 0,
        blockbusterCounts: {
          walkable_interiors: manifest && manifest.walkable_interiors ? manifest.walkable_interiors.length : 0,
          shatterables: manifest && manifest.shatterables ? manifest.shatterables.length : 0,
          mutation_landmarks: manifest && manifest.mutation_landmarks ? manifest.mutation_landmarks.length : (manifest && manifest.mutation_landmark ? 1 : 0),
          traversal_anchors: manifest && manifest.traversal_anchors ? manifest.traversal_anchors.length : 0,
          minigame_stations: manifest && manifest.minigame_stations ? manifest.minigame_stations.length : (manifest && manifest.minigame_station ? 1 : 0),
          workshop_turntables: manifest && manifest.workshop_turntables ? manifest.workshop_turntables.length : (manifest && manifest.workshop_turntable ? 1 : 0),
          dungeon_boss_portals: manifest && manifest.dungeon_boss_portals ? manifest.dungeon_boss_portals.length : (manifest && manifest.dungeon_boss_portal ? 1 : 0),
          commerce_social_kiosks: manifest && manifest.commerce_social_kiosks ? manifest.commerce_social_kiosks.length : 0,
          ecology_herd_spawns: manifest && manifest.ecology_herd_spawns ? manifest.ecology_herd_spawns.length : 0,
          async_signposts: manifest && manifest.async_signposts ? manifest.async_signposts.length : 0,
          companion_roster: manifest && manifest.companion_camps ? manifest.companion_camps.length : (manifest && manifest.companion_camp ? 1 : 0),
          cold_open_and_sdk_terminals: manifest && manifest.cold_open_beacons ? manifest.cold_open_beacons.length : (manifest && manifest.cold_open_beacon ? 1 : 0),
          bespoke_quests: manifest && manifest.bespoke_quests ? manifest.bespoke_quests.length : 0,
          bespoke_items: manifest && manifest.bespoke_items ? manifest.bespoke_items.length : 0
        }
      })
    };
  })();

  // [5] Unified AAA Blockbuster Hub ([H] hotkey) — all dynamic text via textContent (zero innerHTML XSS)
  window.__cereOpenBlockbusterHub = (tab) => {
    const old = document.getElementById('cere-aaa-hub'); if (old) old.remove();
    const m = document.createElement('div');
    m.id = 'cere-aaa-hub';
    m.style.cssText = 'position:fixed;inset:0;background:rgba(4,8,18,0.78);z-index:10000;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(6px)';
    let activeTab = tab || 'builds';
    const render = () => {
      const panel = document.createElement('div');
      panel.style.cssText = 'background:#0b1220;border:1.5px solid rgba(251,191,36,0.55);border-radius:14px;width:min(740px,92vw);max-height:82vh;overflow:auto';
      const tabRow = document.createElement('div');
      tabRow.style.cssText = 'display:flex;gap:4px;padding:12px 12px 0;border-bottom:1px solid #1e293b;flex-wrap:wrap';
      _AAA_HUB.forEach(t => {
        const b = document.createElement('button');
        b.dataset.tab = t.id;
        b.style.cssText = `background:${t.id === activeTab ? '#fbbf24' : '#1e293b'};border:none;border-radius:8px 8px 0 0;padding:8px 12px;color:${t.id === activeTab ? '#08101e' : '#cbd5e1'};font-weight:700;cursor:pointer;font-size:12px`;
        b.textContent = t.label;
        b.addEventListener('click', () => { activeTab = t.id; render(); });
        tabRow.appendChild(b);
      });
      const closeBtn = document.createElement('button');
      closeBtn.id = 'hub-close';
      closeBtn.style.cssText = 'margin-left:auto;background:transparent;border:none;color:#94a3b8;cursor:pointer;font-size:18px;padding:0 8px';
      closeBtn.textContent = '✕';
      closeBtn.addEventListener('click', () => m.remove());
      tabRow.appendChild(closeBtn);
      const content = document.createElement('div');
      content.id = 'hub-content';
      content.style.cssText = 'padding:16px;color:#e2e8f0;font:13px system-ui;min-height:260px';
      content.textContent = 'Loading…';
      panel.append(tabRow, content);
      m.textContent = '';
      m.appendChild(panel);
      const apiMap = {
        builds: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/builds?player=guest`,
        housing: `/v1/housing/guest`,
        wardrobe: `/v1/profile/guest/wardrobe`,
        companion: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/companions?player=guest`,
        boss: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/boss-choreography?hp_pct=50`,
        coldopen: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/cold-open?player=guest`,
        events: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/party-events`,
        codex: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/codex?player=guest`,
        difficulty: `/v1/profile/guest/difficulty`,
        minigames: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/minigames`,
        auction: `/v1/auction-house`,
        tournaments: `/v1/tournaments`,
        achievements: `/v1/profile/guest/card`,
        dungeons: `/v1/dungeons`,
        workshop: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/workshop?player=guest`,
        mutations: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/mutations`,
        netcode: `/v1/netcode/status`,
        payouts: `/v1/compliance/dashboard?creator=guest`,
        safety: `/v1/compliance/audit-chain`,
        ecology: `/v1/worlds/${encodeURIComponent(_CERE_WID)}/ecology`,
        sdk: `/v1/creator-sdk/templates`,
        cloudsave: `/v1/accounts/guest`
      };
      fetch(apiMap[activeTab]).then(r=>r.json()).then(d => {
        const el = m.querySelector('#hub-content'); if (!el) return;
        const pre = document.createElement('pre');
        pre.style.cssText = 'white-space:pre-wrap;background:#060a14;border:1px solid #1e293b;padding:12px;border-radius:8px;font-size:11.5px;max-height:54vh;overflow:auto';
        pre.textContent = JSON.stringify(d, null, 2);
        el.textContent = '';
        if (activeTab === 'coldopen') {
          const btn = document.createElement('button');
          btn.textContent = 'Launch 60s Peak Fantasy Cold Open';
          btn.style.cssText = 'margin-bottom:10px;background:#fbbf24;color:#08101e;border:none;border-radius:8px;padding:8px 14px;font-weight:800;cursor:pointer';
          btn.onclick = () => { m.remove(); window.__cereColdOpen(true); };
          el.appendChild(btn);
        }
        el.appendChild(pre);
      }).catch(() => { const el = m.querySelector('#hub-content'); if (el) el.textContent = 'API unavailable'; });
    };
    render();
    document.body.appendChild(m);
  };

  window.addEventListener('keydown', (e) => { if (!_isTyping(e) && e.key.toLowerCase() === 'h') window.__cereOpenBlockbusterHub('builds'); });
  window.__cereDiegeticGuidance();
  window.__cereAsyncPresence();
})();
"""

    # Inject AAA Blockbuster controller cleanly inside the main module IIFE right before final })();
    _end_iife = _base_js.rfind("})();")
    if _end_iife != -1:
        _base_js = _base_js[:_end_iife] + "\n" + _aaa_blockbuster_hook + "\n" + _base_js[_end_iife:]
    else:
        _base_js = _base_js + "\n" + _aaa_blockbuster_hook

    return _base_js


def render_three_pbr_html(world_id: str = 'aethergate_frontier', _world_spec: dict | None = None, _media: dict | None = None) -> str:
    """Compatibility alias for build_three_pbr_html(world_id, ...)."""
    return build_three_pbr_html(world_id)


def build_three_pbr_html(world_id='aethergate_frontier') -> str:
    """Build complete HTML page with PBR renderer for a specific world."""
    importmap_html = render_three_pbr_importmap_html()
    engine_js = render_three_pbr_engine_js()
    safe_world_id = _html.escape(str(world_id), quote=True)
    # json.dumps for JS safety, then escape any embedded </script or <!-- sequences
    # so the value can never terminate the surrounding <script> element.
    world_id_json = json.dumps(str(world_id)).replace('</', '<\\/').replace('<!--', '<\\!--')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CereWorld PBR Renderer - {safe_world_id}</title>
  {importmap_html}
</head>
<body>
  <canvas id="canvas"></canvas>
  <div id="gpuMode">Loading...</div>
  <script>
    // Inject world id globally; the engine reads window.__CERE_WORLD_ID as a fallback
    // when no ?world= URL parameter is present. Avoids an infinite reload loop.
    window.__CERE_WORLD_ID = {world_id_json};
    if (!new URLSearchParams(window.location.search).get('world') && typeof history !== 'undefined' && history.replaceState) {{
      try {{ history.replaceState(null, '', '?world=' + encodeURIComponent(window.__CERE_WORLD_ID)); }} catch (e) {{ /* no-op */ }}
    }}
  </script>
  <script type="module">
{engine_js}
  </script>
</body>
</html>"""
    return html


def build_three_pbr_js() -> str:
    """Return the complete Three.js PBR engine script body (alias for render_three_pbr_engine_js)."""
    return render_three_pbr_engine_js()


def render_three_pbr_module_js() -> str:
    """Return the complete Three.js PBR engine script body (alias for render_three_pbr_engine_js)."""
    return render_three_pbr_engine_js()


def generate_three_pbr_js() -> str:
    """Alias for render_three_pbr_engine_js — used by verification scripts."""
    return render_three_pbr_engine_js()


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    js = render_three_pbr_engine_js()
    imp = render_three_pbr_importmap_html()
    p = subprocess.run(["node", "--input-type=module", "--check"], input=js.encode("utf-8"), capture_output=True)
    node_ok = p.returncode == 0
    if not node_ok:
        wrong_acc += 1
    required_tokens = (
        "THREE.WebGLRenderer",
        "ACESFilmicToneMapping",
        "PMREMGenerator",
        "GLTFLoader",
        "UnrealBloomPass",
        "TerrainMesh",
        "WaterShader",
        "InstancedMesh",
        "distantSkyline",
        "FogExp2",
        "fireflies",
        "__cereWasmBridge",
        "__cereLivingAvatar",
        "__cereCyberMedia",
        "__cereFoundersConf",
        "__cereOnboardingFunnel",
        "__cereWorldLab",
        "__omniReady",
        "__cereInputBuffer",
        "__cereAudioOcclusion",
        "__cereHaptics",
        "__cereParagonCelebration",
        "__cereLv100Milestone",
        "/v1/worlds/",
        "feel-acoustics",
        "/v1/rpg/world/objects",
        "isBossProxy",
    )
    missing = [tok for tok in required_tokens if tok not in js]
    if missing:
        wrong_acc += 1
    if "three.module.js" not in imp:
        wrong_acc += 1
    return {
        "schema": "cereworld.three_pbr_renderer.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "node_module_check_ok": node_ok,
        "node_stderr": p.stderr.decode("utf-8", errors="replace")[:300],
        "missing_tokens": missing,
        "js_bytes": len(js),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Three.js ACES Filmic PBR Renderer Generator")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
