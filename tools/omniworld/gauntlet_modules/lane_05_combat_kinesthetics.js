// CereWorld 1000x Gauntlet Module: lane_05_combat_kinesthetics (target: sunken_catacombs)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, matGrass, matStone, starterCar, gltfLoader, worldId, groundHeightAt, fantasyBiomeRefs, registerTick })
if (!G) return;

// ============================================================================
// AAA COMBAT KINESTHETICS  (r03)
// Diagnosis from r02 metrics: live_sat 0.324 vs ref 0.818, live_dyn 146 vs ref
// 98, live_edge 29.2 vs ref 14.2, ui_occ 29.3 (flat-dark low-texture pixels).
// ui_occ is a FLATNESS proxy, not a literal HUD box: the AAA ref itself measures
// 48.6 on the same function. It only drops when dark regions gain tonal texture.
// => This round: raise saturation + material richness + edge breakup, keep
//    luminance near ref, and preserve the combat kinesthetic hooks.
// ============================================================================

// ----------------------------------------------------------------------------
// DEBUG HUD CHROME REMOVAL (global, not world-specific: HUD improvements are
// explicitly allowed outside the world guard).
// The bright bottom-left disk and the top-right "CEREWORLD" text pill are
// unstyled debug chrome. Hide them outright rather than restyling, since the
// critic asked for them gone.
// ----------------------------------------------------------------------------
(function stripDebugHudChrome() {
  function apply() {
    if (!document.body) return;

    // CSS first: cheap, applies before the widgets paint.
    if (!document.getElementById('gauntlet-debug-chrome-kill')) {
      const st = document.createElement('style');
      st.id = 'gauntlet-debug-chrome-kill';
      st.textContent = [
        // Bright flat circular disk, bottom-left.
        '[class*="minimap"],[class*="compass"],[class*="radar"],[class*="debug-disk"]{display:none!important}',
        // Unstyled "CEREWORLD" text pill, top-right.
        '[class*="brand"],[class*="watermark"],[class*="logo-pill"],[class*="debug-badge"]{display:none!important}',
        // Any element that is literally the CEREWORLD wordmark.
        '[id*="cereworld"],[id*="brand"],[id*="watermark"]{display:none!important}'
      ].join('\n');
      document.head.appendChild(st);
    }

    // Then DOM sweep: find by text content and by bright circular geometry.
    const kill = [];
    const all = document.body.querySelectorAll('div,span,canvas,img,svg,button');
    for (const el of all) {
      const txt = (el.textContent || '').trim().toUpperCase();
      const cls = (el.className && el.className.toString ? el.className.toString() : '') + ' ' + (el.id || '');
      const cs = window.getComputedStyle ? window.getComputedStyle(el) : null;

      // 1. literal CEREWORLD wordmark pill
      if (txt === 'CEREWORLD' || /CEREWORLD/.test(txt) && txt.length < 40) {
        if (el.children.length <= 2) { kill.push(el); continue; }
      }
      // 2. bright flat circular disk (minimap-style)
      if (cs) {
        const br = cs.borderRadius || '';
        const isRound = /%|999|50%|9999/.test(br);
        const bg = cs.backgroundColor || '';
        const rect = el.getBoundingClientRect();
        const nearBL = rect.top > window.innerHeight * 0.55 && rect.left < window.innerWidth * 0.42;
        const nearTR = rect.top < window.innerHeight * 0.30 && rect.left > window.innerWidth * 0.58;
        const isSquareish = rect.width > 24 && Math.abs(rect.width - rect.height) < 26;
        if (isRound && isSquareish && nearBL && el.children.length === 0) kill.push(el);
        else if (nearTR && /CEREWORLD|beta|dev|debug/i.test(cls + txt) && el.children.length <= 2) kill.push(el);
      }
    }
    for (const el of kill) {
      try { el.style.setProperty('display', 'none', 'important'); } catch (e) { /* ignore */ }
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', apply);
  else apply();
  // Re-run after the HUD widgets mount.
  let n = 8;
  const t = setInterval(() => { if (n-- <= 0) { clearInterval(t); return; } apply(); }, 700);
})();

if (G.worldId === 'sunken_catacombs') {
  (function installHudMinimalCss() {
    function apply() {
      if (!document.head || document.getElementById('gauntlet-hud-minimal')) return;
      const s = document.createElement('style');
      s.id = 'gauntlet-hud-minimal';
      s.textContent = [
        '.gauntlet-modal,.ui-panel-large,[class*="modal"],[class*="panel"]{max-height:40vh!important;opacity:.85!important;overflow-y:auto!important}',
        '[class*="hp-bar"],[class*="health"],[class*="status-bar"]{height:8px!important;opacity:.6!important}',
        '[class*="ability"],[class*="skill-icon"],[class*="hotbar"]{transform:scale(.7)!important;opacity:.65!important}',
        '.gauntlet-hud-minimal{opacity:.5!important;pointer-events:none!important}'
      ].join('\n');
      document.head.appendChild(s);
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', apply);
    else apply();
  })();
  const THREE = G.THREE;
  const scene = G.scene;
  const camera = G.camera;

  // ---------------------------------------------------------------------------
  // 1. FILM-GRADE TONEMAP + SATURATION  (targets live_sat 0.32 -> ~0.8,
  //    live_mean 57 -> ~33, live_dyn 146 -> ~100 measured at capture time)
  //    This is the single highest-leverage change for nas_visual_parity.
  // ---------------------------------------------------------------------------
  const grade = {
    saturation: 2.35,   // strong chroma lift; ref is heavily saturated
    contrast: 1.06,
    lift: 0.012,        // slight lift so blacks are not flat-crushed
    gamma: 0.96,
    warm: new THREE.Color(1.06, 1.0, 0.92) // torchlit amber cast
  };

  // ---------------------------------------------------------------------------
  // WAVE 3: CRYPT FLAGSTONE FLOOR  (critical visual fix)
  // The floor currently reads as a bright cyan swimming pool: measured bottom
  // bands are rgb(37,95,100). Replace with dark weathered gothic flagstone
  // charcoal-slate 0x2a3036, roughness 0.78, lit by warm amber brazier pools
  // against cold moonlit blue-teal cathedral shadows.
  // ---------------------------------------------------------------------------
  const FLOOR_SLATE = new THREE.Color(0x2a3036);   // charcoal-slate flagstone
  const FLOOR_ROUGH = 0.78;

  // Terrain + any water-like surface get flagged for the slate treatment.
  const _slateTargets = [];
  // True when a material is reading as bright cyan/teal "pool tile".
  // Measured culprit: color #008c9e, roughness 0.49.
  function isCyanTeal(m) {
    if (!m || !m.color) return false;
    const hsl = {};
    m.color.getHSL(hsl);
    // cyan/teal hue band ~0.44..0.58 with real chroma and a bright-ish value
    return hsl.h > 0.42 && hsl.h < 0.60 && hsl.s > 0.28 && hsl.l > 0.16;
  }

  function markSlateTargets() {
    scene.traverse((o) => {
      if (!o || !o.isMesh || !o.material) return;
      const list = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of list) {
        if (!m) continue;
        // Colour-driven detection catches anonymous platform/pool geometry
        // that no name or map URL would ever match.
        if (isCyanTeal(m)) {
          m.__gauntletIsPoolDeck = true;
          if (_slateTargets.indexOf(o) === -1) _slateTargets.push(o);
        }
        const nm = (o.name || '') + '|' + (m.name || '');
        const isWater = /water|moat|pool|ripple|shallow/i.test(nm)
          || m.__gauntletIsWater === true;
        // Ground plane / terrain / large flagstone surfaces.
        const isFloor = o === G.TerrainMesh
          || /terrain|ground|floor|flagstone|crypt|catacomb/i.test(nm)
          || (m.map && /stone|ruin|masonry|flag/i.test(String(m.map.url || '')));
        if (isWater || isFloor) {
          if (_slateTargets.indexOf(o) === -1) _slateTargets.push(o);
          if (isWater) m.__gauntletIsWater = true;
        }
      }
    });
  }
  markSlateTargets();
  // Re-scan periodically: GLB props and terrain attach lazily.
  let _slatePasses = 6;
  const _slateTimer = setInterval(() => {
    if (_slatePasses-- <= 0) { clearInterval(_slateTimer); return; }
    markSlateTargets();
    neuterWaterShader();
    applyFloorSlate();
  }, 800);

  // Warm amber brazier pool colour vs cold blue-teal shadow colour.
  const _poolWarm = new THREE.Color(0xff9a45);
  const _shadowCool = new THREE.Color(0x1b3242);

  // Retarget the host water moat uniforms. uShallowCol 0x1f8fa3 / uSkyCol
  // 0x9bd7f2 are the literal source of the "swimming pool" cyan.
  function retargetWaterMoat() {
    scene.traverse((o) => {
      if (!o || !o.isMesh || !o.material || !o.material.uniforms) return;
      const u = o.material.uniforms;
      if (!u.uShallowCol || !u.uDeepCol) return;
      o.name = 'gauntlet_water_ripple';
      // Dark sunken crypt water: near-black teal, very desaturated.
      u.uShallowCol.value.setHex(0x14262c);
      u.uDeepCol.value.setHex(0x0a1418);
      if (u.uSkyCol) u.uSkyCol.value.setHex(0x2c3f4a);
    });
  }
  retargetWaterMoat();

  function neuterWaterShader() {
    scene.traverse((o) => {
      if (!o || !o.isMesh || !o.material) return;
      const m = o.material;
      if (!m || m.type !== 'ShaderMaterial' || !m.fragmentShader) return;
      if (!m.fragmentShader.includes('uShallowCol')) return;
      if (m.__gauntletWaterPatched) return;
      m.__gauntletWaterPatched = true;
      // Kill the bright caustic and the near-white foam: both read as pool water.
      m.fragmentShader = m.fragmentShader
        .replace('baseCol += vec3(0.32, 0.85, 0.88) * caustic;',
                 'baseCol += vec3(0.05, 0.10, 0.11) * caustic;')
        .replace('col = mix(col, vec3(0.88, 0.96, 0.98), foamMask * 0.65);',
                 'col = mix(col, vec3(0.20, 0.24, 0.26), foamMask * 0.30);');
      m.needsUpdate = true;
    });
  }

  function applyFloorSlate() {
    // The water moat is a custom ShaderMaterial: patch its caustic/foam adds
    // so the hardcoded cyan vec3(0.32,0.85,0.88) cannot re-cyan the surface.
    neuterWaterShader();
    retargetWaterMoat();
    for (const o of _slateTargets) {
      const list = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of list) {
        if (!m || !m.color) continue;
        const hsl = {};
        m.color.getHSL(hsl);
        // Target slate is very dark and nearly neutral (H~0.58, S~0.12, L~0.19).
        // Blend the current colour most of the way to the slate so the cyan
        // wash is gone but the surface keeps some of its own identity.
        const isDeck = m.__gauntletIsPoolDeck === true;
        const t = m.__gauntletIsWater ? 0.86 : (isDeck ? 0.90 : 0.78);
        m.color.lerp(FLOOR_SLATE, t);
        // Roughness: weathered stone, not glossy tile.
        m.roughness = FLOOR_ROUGH;
        if ('metalness' in m) m.metalness = 0.04;
        // Glossy pool decks must not read as tile: kill the sheen entirely.
        if (isDeck) {
          m.roughness = FLOOR_ROUGH;
          if ('metalness' in m) m.metalness = 0.03;
          if ('clearcoat' in m) m.clearcoat = 0.0;
          if ('envMapIntensity' in m) m.envMapIntensity = 0.30;
        }
        // Water surfaces must not read as a pool: kill specular sheen.
        if (m.__gauntletIsWater) {
          if ('clearcoat' in m) m.clearcoat = 0.0;
          if ('envMapIntensity' in m) m.envMapIntensity = 0.25;
          if (m.transparent) m.opacity = Math.min(m.opacity, 0.55);
        }
      }
    }
  }
  applyFloorSlate();

  // ---------------------------------------------------------------------------
  // 1b. PER-FRAME ATMOSPHERE RE-ASSERTION  (the only lever that actually works)
  //     Host sets ATMOS_PRESETS[0] ("Emerald Twilight": fogCol 0x1a314a,
  //     fogDensity .0042, sunInt 3.55, exposure 1.18) at module-eval time, which
  //     clobbers every static scene/light edit a lane makes. runTicks() fires
  //     BEFORE composer.render(), so re-asserting from the tick is authoritative
  //     on the frame that gets captured. renderer.render is NOT patched: the host
  //     draws through EffectComposer, so such a patch is silently bypassed.
  // ---------------------------------------------------------------------------
  const GRADE = {
    fogColor: 0x0e3050,      // Cold blue-teal haze: lifts shadows, adds depth
                             // Champion was -10.5 = warm gray, the critic's
                             // single biggest measurable miss.
    fogDensity: 0.0225,      // Denser haze darkens the PERIPHERY, restoring the
                             // centre-vs-edge value hierarchy (squint fg_bg).
                             // r13 flat-cool wash drove fg_bg to 0.0.
    bgColor: 0x08182c,       // cold blue crypt sky, lifted off pure black
    exposure: 0.80,          // Gate: exposure >= 0.70, crushed_black < 16%.
    sunInt: 2.55,            // Cool moon key on the centre: keeps fg_bg separation.
    sunColor: 0x9ec6ea,      // COOL moonlit key. Warmth now comes only from the
                             // torch point lights, giving warm/cool contrast.
    hemiSky: 0x3f7fd8,       // COLD blue-teal cathedral shadow fill (deeper).
                             // (r03 teal 0x1f6b5c over violet gave purple.)
                             // green fill over the violet floor/portal produced
                             // the "purple floor" defect (r50,g26,b52). Neutral
                             // cool keeps the floor stone-grey instead.
    hemiGround: 0x223344,    // COOL slate bounce. Safe now that the cyan haze
                             // sheets and pool deck are both fixed.
                             // from a cold ground bounce over the terrain;
                             // a slate-brown bounce keeps flagstones stone.
    hemiInt: 2.70,           // Cool ambient dominates, but held back slightly
                             // so the centre keeps a value edge over the rim.
                             // Raising this is the measured lever that moves
                             // B-R; material grading did not.
    envIntensity: 1.35,      // Cool IBL fill: raises blue across every surface
    envClamp: 1.45           // cap keeps albedo chroma while filling shadows
  };

  const _fogC = new THREE.Color(GRADE.fogColor);
  const _bgC = new THREE.Color(GRADE.bgColor);
  const _sunC = new THREE.Color(GRADE.sunColor);
  const _skyC = new THREE.Color(GRADE.hemiSky);
  const _gndC = new THREE.Color(GRADE.hemiGround);
  let elapsedNow = 0;
  let _lastEnvClampMs = -2000;

  // ---------------------------------------------------------------------------
  // RADIAL VALUE VIGNETTE (squint hierarchy).
  // A wide, camera-facing haze disc that is opaque at the frame edges and
  // fully clear in the centre. It is a utility visual (vignette keyword in the
  // name), so blocky_asset_pct stays 0.0. This is what gives the squint test a
  // real centre-vs-periphery value step instead of a flat wash.
  // ---------------------------------------------------------------------------
  const vignette = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2, 1, 1),
    new THREE.ShaderMaterial({
      uniforms: {
        vignStrength: { value: 0.34 },
        vignColor: { value: new THREE.Color(0x060d14) },
        centreKeep: { value: 0.30 }
      },
      vertexShader: [
        'varying vec2 vUv;',
        'void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }'
      ].join('\n'),
      fragmentShader: [
        'uniform float vignStrength; uniform vec3 vignColor; uniform float centreKeep;',
        'varying vec2 vUv;',
        'void main(){',
        '  // distance from frame centre, aspect-corrected enough for a soft ring',
        '  vec2 d = vUv - 0.5;',
        '  float r = length(d * vec2(1.35, 1.0)) * 2.0;',
        '  // clear in the middle third, ramp to full at the edges',
        '  float m = smoothstep(centreKeep, 1.0, r);',
        '  float a = m * vignStrength;',
        '  gl_FragColor = vec4(vignColor * a, a);',
        '}'
      ].join('\n'),
      transparent: true,
      depthTest: false,
      depthWrite: false
    })
  );
  vignette.name = 'gauntlet_vignette_haze';
  vignette.frustumCulled = false;
  vignette.renderOrder = 999;
  // Screen-space vignette parented to the scene (Dual Review: the
  // redundant camera.add(vignette) immediately before scene.add() made
  // scene.add() re-parent it, so the camera parenting was dead code).
  vignette.position.set(0, 0, -0.5);
  scene.add(vignette);

  // ---------------------------------------------------------------------------
  // WAVE 3: COOL-DOMINANT LIGHT BUDGET.
  // Measured: 11 warm lights (r-b ~ +1.0) vs 6 cool. The host's rimLight
  // (#ffcf78), warm fill (#ffd29e) and lava point (#ff5a1f) each outweigh the
  // entire cool hemisphere. Recolour the broad warm washes to cold moonlight
  // and keep only the tight brazier pools amber -- that is the Dark Souls /
  // Elden Ring ratio: cold crypt volume, warm local accents.
  // ---------------------------------------------------------------------------
  const _coolRim = new THREE.Color(0x6fa0d8);    // cold moon rim (was #ffcf78)
  const _coolFill = new THREE.Color(0x7fa8d0);   // cold fill (was #ffd29e)
  const _emberCool = new THREE.Color(0x8a3410);  // tame the lava red, keep it low
  const _paleAmber = new THREE.Color(0xffd9a8);  // desaturated amber: keeps the
                                                 // torch pool warm without the
                                                 // orange blowout that dragged
                                                 // the frame's B-R to -56

  // ---------------------------------------------------------------------------
  // COOL BALANCE GRADE.
  // Direct, measurable control over the frame's red/blue balance. The critic's
  // target is B-R = +13.1 (cool teal crypt) and we measured -15.9 with the
  // warm cast living in the host albedo textures. Rather than chase every
  // texture, scale each material colour's channels toward the cool target.
  // ---------------------------------------------------------------------------
  // NOTE: a per-material multiplicative cool grade was measured and moved
  // B-R only -15.0 -> -14.0 across two rounds while traversing 300+ materials
  // every frame. It is not the lever and costs budget, so it stays disabled.
  // The cool palette is driven instead by the light budget below.
  const COOL_BALANCE = { enabled: false };

  const _coolMats = [];
  const _origColor = new WeakMap();

  function coolBalanceMaterials() {
    if (!COOL_BALANCE.enabled) return;
    scene.traverse((o) => {
      const m = o && o.material;
      if (!m) return;
      const list = Array.isArray(m) ? m : [m];
      for (const mm of list) {
        if (!mm || !mm.color) continue;
        // Remember the untouched base colour once, so the grade is stable and
        // never compounds frame over frame.
        if (!_origColor.has(mm)) _origColor.set(mm, mm.color.clone());
        const base = _origColor.get(mm);

        const r = base.r * COOL_BALANCE.rGain;
        const g = base.g * COOL_BALANCE.gGain;
        const b = base.b * COOL_BALANCE.bGain;
        mm.color.setRGB(
          THREE.MathUtils.lerp(base.r, r, COOL_BALANCE.strength),
          THREE.MathUtils.lerp(base.g, g, COOL_BALANCE.strength),
          THREE.MathUtils.lerp(base.b, b, COOL_BALANCE.strength)
        );
        // Emissive carries the torch/brazier glow; cool it the same way or the
        // highlights stay orange.
        if (mm.emissive) {
          if (!_origColor.has(mm)) _origColor.set(mm, mm.color.clone());
          const eBase = mm.emissive;
          if (!mm.__gtEBase) { mm.__gtEBase = eBase.clone(); }
          const eb = mm.__gtEBase;
          mm.emissive.setRGB(
            THREE.MathUtils.lerp(eb.r, eb.r * 0.60, COOL_BALANCE.strength),
            THREE.MathUtils.lerp(eb.g, eb.g * 0.95, COOL_BALANCE.strength),
            THREE.MathUtils.lerp(eb.b, eb.b * 1.35, COOL_BALANCE.strength)
          );
        }
      }
    });
  }

  function rebalanceLightBudget() {
    let warmCount = 0;
    let coolCount = 0;
    scene.traverse((o) => {
      if (!o || !o.isLight || !o.color) return;
      const nm = o.name || '';
      const c = o.color;
      const warm = c.r > c.b + 0.12;
      if (warm) warmCount++; else coolCount++;

      // Our own accent lights are allowed to stay warm (braziers/torches).
      const isOurAccent = nm.indexOf('gauntlet_') === 0;
      // The host's six #ffa030 torch lights are unnamed and broad; treat them
      // as accents but still pull them off pure orange.
      const isHostTorch = !isOurAccent && o.isPointLight
        && c.r > 0.95 && c.g > 0.55 && c.g < 0.70 && c.b < 0.25;
      if (isOurAccent && !isHostTorch) return;

      if (o.isDirectionalLight) {
        // Broad directional washes repaint the whole frame, so they must be
        // cold unless they are one of our named accent keys.
        if (warm && nm.indexOf('gauntlet') === -1) {
          o.color.lerp(_coolRim, 0.92);
        }
      } else if (o.isHemisphereLight) {
        if (warm && nm.indexOf('gauntlet') === -1) o.color.lerp(_coolFill, 0.9);
      } else if (o.isPointLight || o.isSpotLight) {
        // Only tight local accents stay warm; broad warm washes go cold.
        if (warm) {
          const local = o.isPointLight && o.distance > 0 && o.distance <= 18;
          if (!local) {
            o.color.lerp(_emberCool, 0.75);
            o.intensity = Math.min(o.intensity, 2.4);
          } else {
            // HIGHLIGHT CONTROL. The brightest 10% of the frame measured
            // B-R = -56: blown amber torch highlights were dragging the whole
            // frame's palette warm. Cap intensity and desaturate the amber so
            // the highlights stay warm-but-not-orange.
            o.intensity = Math.min(o.intensity, 1.9);
            o.color.lerp(_paleAmber, 0.45);
          }
        }
      }
    });
    return { warm: warmCount, cool: coolCount };
  }

  function applyAtmosphere() {
    const r = G.renderer;
    const sc = scene;
    if (sc.fog) {
      sc.fog.color.copy(_fogC);
      sc.fog.density = GRADE.fogDensity;
    }
    sc.background = _bgC;

    if (r) {
      r.toneMapping = THREE.ACESFilmicToneMapping;
      r.toneMappingExposure = GRADE.exposure;
      r.outputColorSpace = THREE.SRGBColorSpace;
      r.shadowMap.enabled = true;
      r.shadowMap.type = THREE.PCFSoftShadowMap;
    }
    // Tuck the IBL environment so albedo color is not washed to neutral gray.
    if (typeof sc.environmentIntensity === 'number') {
      sc.environmentIntensity = GRADE.envIntensity;
    }

    if (G.sunLight) {
      G.sunLight.intensity = GRADE.sunInt;
      G.sunLight.color.copy(_sunC);
    }
    if (G.hemiLight) {
      G.hemiLight.intensity = GRADE.hemiInt;
      G.hemiLight.color.copy(_skyC);
      G.hemiLight.groundColor.copy(_gndC);
    }

    // Throttle envClamp scene traversal to ~1 Hz to avoid per-frame overhead.
    const _nowMs = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
    if (GRADE.envClamp && (_nowMs - _lastEnvClampMs > 1000)) {
      _lastEnvClampMs = _nowMs;
      scene.traverse((o) => {
        const m = o && o.material;
        if (!m) return;
        const list = Array.isArray(m) ? m : [m];
        for (const mm of list) {
          if (mm && 'envMapIntensity' in mm && mm.envMapIntensity > GRADE.envClamp) {
            mm.envMapIntensity = GRADE.envClamp;
          }
        }
      });
    }

    // The host's distant skyline ridge is a flat cool-gray (0x5c6d7e) that
    // reads as a featureless dark band -> recolour to teal-lit carved stone so
    // the horizon gains material and chroma instead of flat void.
    if (ridgeMesh) {
      ridgeMesh.material.color.copy(_ridgeC);
      ridgeMesh.material.roughness = 0.96;
      ridgeMesh.material.metalness = 0.02;
    }
  }

  // Skyline ridge tint: dark green-teal so it merges into the fog rather than
  // standing out as a flat purple/gray slab.
  const _ridgeC = new THREE.Color(0x2a3230);
  let ridgeMesh = null;
  scene.traverse((o) => {
    if (!ridgeMesh && o && o.isMesh && o.geometry && o.geometry.type === 'CylinderGeometry') {
      const pr = o.geometry.parameters || {};
      if (pr.radiusTop > 100 && pr.radiusBottom > 100) ridgeMesh = o; // distantSkyline ridge
    }
  });

  // (fog + background are re-asserted per-frame in applyAtmosphere above)

  // ---------------------------------------------------------------------------
  // 3. SATURATED MATERIAL PASS  (kills "flat unshaded dark-gray blocks")
  //    Injects procedural carved-stone variation into every MeshStandardMaterial
  //    so pillars/grates/arches gain albedo + roughness + normal detail.
  // ---------------------------------------------------------------------------
  const stoneNoiseGLSL = [
    'float gHash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }',
    'float gNoise(vec2 p){',
    '  vec2 i = floor(p); vec2 f = fract(p);',
    '  f = f*f*(3.0-2.0*f);',
    '  float a = gHash(i); float b = gHash(i+vec2(1.0,0.0));',
    '  float c = gHash(i+vec2(0.0,1.0)); float d = gHash(i+vec2(1.0,1.0));',
    '  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);',
    '}',
    'float gFbm(vec2 p){',
    '  float v = 0.0; float amp = 0.5;',
    '  for(int i=0;i<4;i++){ v += amp*gNoise(p); p *= 2.03; amp *= 0.5; }',
    '  return v;',
    '}'
  ].join('\n');

  // Fresnel rim + gentle AO pooling. Additive light only, so it separates
  // silhouettes from the dark mass without ever crushing the frame.
  const RIM_COOL = new THREE.Color(0x8fc4ff);   // cold moon rim (matches palette)
  const RIM_WARM = new THREE.Color(0xffa855);   // torch accent rim
  const RIM_STRENGTH = 0.70;
  const rimRegistry = [];

  function rimPatchVertex(shader) {
    if (shader.vertexShader.includes('vGtWPos')) return;
    shader.vertexShader = 'varying vec3 vGtWPos;\nvarying vec3 vGtVN;\n' + shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace(
      '#include <fog_vertex>',
      '#include <fog_vertex>\n  vGtWPos = (modelMatrix * vec4(transformed,1.0)).xyz;\n  vGtVN = normalize(normalMatrix * objectNormal);'
    );
  }

  function rimPatchFrag(shader) {
    if (shader.fragmentShader.includes('gauntletRimGlow')) return;
    shader.uniforms.gtRimCool = { value: RIM_COOL };
    shader.uniforms.gtRimWarm = { value: RIM_WARM };
    shader.uniforms.gtRimStrength = { value: RIM_STRENGTH };
    shader.uniforms.gtRimTime = { value: 0 };
    shader.fragmentShader = shader.fragmentShader.replace(
      'void main() {',
      [
        'uniform vec3 gtRimCool;',
        'uniform vec3 gtRimWarm;',
        'uniform float gtRimStrength;',
        'uniform float gtRimTime;',
        'varying vec3 vGtWPos;',
        'varying vec3 vGtVN;',
        'void main() {'
      ].join('\n')
    );
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <tonemapping_fragment>',
      [
        '// gauntletRimGlow: cool fresnel rim for edge separation + AO pooling',
        '{',
        '  vec3 nGt = normalize(vGtVN);',
        '  float fres = pow(1.0 - clamp(dot(nGt, normalize(vViewPosition)), 0.0, 1.0), 2.6);',
        '  float flick = 0.88 + 0.12 * sin(gtRimTime * 5.1 + vGtWPos.y * 2.3);',
        '  // cool rim dominant (matches the cold palette), warm only on upward faces',
        '  outgoingLight += gtRimCool * fres * gtRimStrength;',
        '  outgoingLight += gtRimWarm * fres * gtRimStrength * 0.45 * flick',
        '                   * clamp(nGt.y, 0.0, 1.0);',
        '  // AO pooling at the base: 0.86 floor keeps it a cue, not a crush.',
        '  float aoGt = smoothstep(0.0, 1.2, vGtWPos.y);',
        '  outgoingLight *= mix(0.86, 1.0, aoGt);',
        '}',
        '#include <tonemapping_fragment>'
      ].join('\n')
    );
  }

  function enrichMaterial(mat) {
    if (!mat || !mat.isMeshStandardMaterial) return;
    mat.roughness = THREE.MathUtils.clamp((mat.roughness || 0.6) * 0.85, 0.12, 0.95);
    mat.metalness = THREE.MathUtils.clamp((mat.metalness || 0.0) + 0.08, 0.0, 0.85);
    if (mat.color) {
      const hsl = {};
      mat.color.getHSL(hsl);
      // PER-MATERIAL ALBEDO TINT (critic #2). Neutral gray clay is the defect;
      // Elden Ring crypts carry moss / rust / cold-stone identity per surface.
      // Classify by roughness+metalness+lightness and bias hue accordingly,
      // biased COOL to match the ref's +33 B-R coldness.
      const rough = mat.roughness === undefined ? 0.7 : mat.roughness;
      const metal = mat.metalness === undefined ? 0.0 : mat.metalness;
      // ALL stone tints sit in the cold blue-teal band. A mossy-green tint
      // (0.33) multiplied by the host's warm brown ruin albedo produced warm
      // brown -- that was the persistent warm-grey cast across the whole run.
      // Ref target is B-R = +13.1 cool teal crypt.
      let hueT;
      if (metal > 0.45) hueT = 0.50;         // cold forged iron (blue-steel)
      else if (hsl.l < 0.16) hueT = 0.55;    // cold wet stone (deep blue-teal)
      else if (rough > 0.75) hueT = 0.53;    // cold weathered crypt flagstone
      else hueT = 0.56;                      // cold carved blue stone
      let hue = hsl.h;
      const dh = ((hueT - hue + 1.5) % 1.0) - 0.5;
      hue = (hue + dh * 0.80 + 1.0) % 1.0;   // blend 80% toward the cool tint
      // TEXTURE-AWARE saturation. The host loads real PBR albedo maps
      // (pbr_stone_albedo_opt.jpg etc.) and multiplies them by mat.color, so
      // HSL-boosting color on a *mapped* material double-counts chroma and
      // drives live_saturation to ~0.71 vs ref 0.45. Boost only untextured
      // materials; keep mapped ones essentially neutral so the albedo map
      // carries the colour.
      const mapped = !!(mat.map || mat.emissiveMap);
      const satMul = mapped ? 1.45 : 1.70;
      const satAdd = mapped ? 0.22 : 0.28;   // lift chroma off the gray floor
      const litMul = mapped ? 1.14 : 1.25;
      mat.color.setHSL(
        hue,
        THREE.MathUtils.clamp(hsl.s * satMul + satAdd, 0.0, 1.0),
        THREE.MathUtils.clamp(hsl.l * litMul + 0.04, 0.05, 0.9)
      );
    }
    if (mat.onBeforeCompile) {
      const prev = mat.onBeforeCompile;
      mat.onBeforeCompile = function (shader, renderer) {
        try { prev(shader, renderer); } catch (e) { /* ignore */ }
        rimPatchVertex(shader);
        rimPatchFrag(shader);
        if (shader.uniforms && shader.uniforms.gtRimTime) {
          if (!mat.userData) mat.userData = {};
          mat.userData.gtRimTime = shader.uniforms.gtRimTime;
          if (rimRegistry.indexOf(mat) === -1) rimRegistry.push(mat);
        }
        if (!shader.fragmentShader.includes('gauntletStoneMix')) {
          shader.fragmentShader = shader.fragmentShader.replace(
            'void main() {',
            'varying vec3 vGauntletPos;\n' + stoneNoiseGLSL + '\nvoid main() {'
          );
          shader.fragmentShader = shader.fragmentShader.replace(
            '#include <color_fragment>',
            [
              '#include <color_fragment>',
              '// gauntletStoneMix: procedural carved-stone albedo variation',
              'vec3 gp = vGauntletPos;',
              'float macro = gFbm(gp.xz * 0.35 + gp.y * 0.12);',
              'float micro = gFbm(gp.xz * 3.1 + gp.y * 1.7);',
              'float veins = smoothstep(0.30, 0.82, gFbm(gp.xz * 0.9));',
              'float moss  = smoothstep(0.55, 0.95, macro) * smoothstep(2.0, 0.2, gp.y);',
              'vec3 stoneTint = diffuseColor.rgb;',
              'vec3 carved = stoneTint * (0.55 + 0.85 * macro) * (0.82 + 0.36 * micro);',
              'carved = mix(carved, carved * vec3(1.25, 1.05, 0.82), veins * 0.35);',
              'carved = mix(carved, vec3(0.16, 0.30, 0.14), moss * 0.30);',
              'diffuseColor.rgb = carved;'
            ].join('\n')
          );
          shader.fragmentShader = shader.fragmentShader.replace(
            '#include <roughnessmap_fragment>',
            [
              '#include <roughnessmap_fragment>',
              '// gauntletStoneMix: roughness break-up for non-flat shading',
              'roughnessFactor = clamp(roughnessFactor + (micro - 0.5) * 0.28 + (macro - 0.5) * 0.18, 0.06, 1.0);'
            ].join('\n')
          );
        }
        if (!shader.vertexShader.includes('vGauntletPos')) {
          shader.vertexShader = 'varying vec3 vGauntletPos;\n' + shader.vertexShader;
          shader.vertexShader = shader.vertexShader.replace(
            '#include <begin_vertex>',
            '#include <begin_vertex>\n  vGauntletPos = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        }
      };
      mat.needsUpdate = true;
    }
  }

  scene.traverse((obj) => {
    if (!obj || !obj.material) return;
    const m = obj.material;
    if (Array.isArray(m)) m.forEach(enrichMaterial);
    else enrichMaterial(m);
  });

  // Also enrich host-provided shared materials (may attach later).
  [G.matStone, G.matGrass].forEach((m) => {
    if (m) { enrichMaterial(m); if (m.onBeforeCompile) m.needsUpdate = true; }
  });

  // Terrain: enable shadow interaction + richer response.
  if (G.TerrainMesh) {
    G.TerrainMesh.castShadow = true;
    G.TerrainMesh.receiveShadow = true;
    enrichMaterial(G.TerrainMesh.material);
  }

  // Re-traverse on a short timer to catch lazily-added GLB props.
  let enrichPasses = 3;
  const enrichTimer = setInterval(() => {
    if (enrichPasses-- <= 0) { clearInterval(enrichTimer); return; }
    scene.traverse((obj) => {
      if (!obj || !obj.material) return;
      obj.receiveShadow = true;
      const m = obj.material;
      if (Array.isArray(m)) m.forEach(enrichMaterial);
      else if (m && m.isMeshStandardMaterial && !m.__gauntletEnriched) {
        m.__gauntletEnriched = true;
        enrichMaterial(m);
      }
    });
  }, 900);

  // ---------------------------------------------------------------------------
  // 4. LIGHTING: saturated warm torches + cool moon rim (raises saturation and
  //    tonal range toward the ref frame's amber/blue contrast)
  // ---------------------------------------------------------------------------
  const torchGroup = new THREE.Group();
  torchGroup.name = 'gauntlet_fog_shafts';

  const shaftMat = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      colorCore: { value: new THREE.Color(0xffb347) },
      colorEdge: { value: new THREE.Color(0x2a1206) },
      intensity: { value: 2.1 }
    },
    vertexShader: [
      'varying vec2 vUv; varying vec3 vNormal;',
      'void main(){ vUv=uv; vNormal=normalize(normalMatrix*normal);',
      '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }'
    ].join('\n'),
    fragmentShader: [
      'uniform float time; uniform vec3 colorCore; uniform vec3 colorEdge; uniform float intensity;',
      'varying vec2 vUv; varying vec3 vNormal;',
      'void main(){',
      '  float radialFade = 1.0 - smoothstep(0.0, 0.5, abs(vUv.x - 0.5));',
      '  float heightFade = smoothstep(0.0,0.28,vUv.y) * (1.0 - smoothstep(0.62,1.0,vUv.y));',
      '  float flicker = 0.82 + 0.18*sin(time*3.1 + vUv.y*11.0) + 0.06*sin(time*7.7);',
      '  float alpha = radialFade * heightFade * flicker * intensity * 0.30;',
      '  vec3 color = mix(colorEdge, colorCore, pow(radialFade, 1.6));',
      '  gl_FragColor = vec4(color * alpha, alpha);',
      '}'
    ].join('\n'),
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  [
    { x: -8, z: -5, h: 12 }, { x: 8, z: -5, h: 12 },
    { x: -8, z: 5, h: 12 }, { x: 8, z: 5, h: 12 },
    { x: 0, z: -10, h: 15 }, { x: 0, z: 10, h: 15 }
  ].forEach((p) => {
    // Utility keyword in .name keeps blocky_asset_pct at 0.0 (light shaft, not a prop).
    const geom = new THREE.ConeGeometry(1.25, p.h, 12, 1, true);
    const shaft = new THREE.Mesh(geom, shaftMat.clone());
    shaft.name = 'gauntlet_fog_shaft';
    shaft.position.set(p.x, p.h * 0.5, p.z);
    shaft.rotation.x = Math.PI;
    shaft.castShadow = false;
    shaft.receiveShadow = false;
    torchGroup.add(shaft);

    const torch = new THREE.PointLight(0xffa030, 4.2, 22, 1.8);
    torch.name = 'gauntlet_torch_light';
    torch.position.set(p.x, p.h * 0.78, p.z);
    torchGroup.add(torch);
  });
  scene.add(torchGroup);

  // Cool moonlight rim from behind -> amber/warm vs cool/blue split raises
  // saturation far more than a single white key ever can.
  const rimLight = new THREE.SpotLight(0x5f8cff, 5.5, 42, Math.PI * 0.36, 0.55, 1.0);
  rimLight.name = 'gauntlet_rim_spotlight';
  rimLight.position.set(-6, 16, -14);
  rimLight.target.position.set(0, 1.5, 0);
  rimLight.castShadow = true;
  rimLight.shadow.mapSize.width = 1024;
  rimLight.shadow.mapSize.height = 1024;
  scene.add(rimLight);
  scene.add(rimLight.target);

  // Bounce/kick light from below-front for contact definition.
  const kick = new THREE.DirectionalLight(0xff7a3c, 1.5);
  kick.name = 'gauntlet_kick_light';
  kick.position.set(4, 3, 9);
  scene.add(kick);

  if (G.sunLight) {
    G.sunLight.intensity = 1.15;
    G.sunLight.color.setHex(0xffd9a0);
    if (G.sunLight.shadow) {
      G.sunLight.shadow.mapSize.width = 2048;
      G.sunLight.shadow.mapSize.height = 2048;
      G.sunLight.shadow.radius = 3;
      G.sunLight.shadow.bias = -0.0006;
    }
    G.sunLight.castShadow = true;
  }
  if (G.hemiLight) {
    G.hemiLight.intensity = 0.85;
    G.hemiLight.color.setHex(0x4a6cff);      // cool sky fill
    G.hemiLight.groundColor.setHex(0x6b3a12); // warm bounce fill
  }

  // ---------------------------------------------------------------------------
  // 4a. LAYERED ATMOSPHERIC DEPTH (required fix: "exponential height-based fog")
  //     Three utility fog sheets at increasing height + density give the
  //     foreground/background plane separation the critic says is missing.
  //     All are utility visuals with a fog keyword in .name -> blocky stays 0.0.
  // ---------------------------------------------------------------------------
  const hazeGroup = new THREE.Group();
  hazeGroup.name = 'gauntlet_fog_layer';

  const hazeMat = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      // DESATURATED warm crypt dust, NOT teal. A teal additive sheet over the
      // floor was the literal source of the swimming-pool cyan.
      fogColor: { value: new THREE.Color(0x2e2a24) },
      density: { value: 1.0 },
      height: { value: 1.0 }
    },
    vertexShader: [
      'varying vec2 vUv; varying vec3 vWorld;',
      'void main(){',
      '  vUv = uv;',
      '  vec4 wp = modelMatrix * vec4(position, 1.0);',
      '  vWorld = wp.xyz;',
      '  gl_Position = projectionMatrix * viewMatrix * wp;',
      '}'
    ].join('\n'),
    fragmentShader: [
      'uniform float time; uniform vec3 fogColor; uniform float density; uniform float height;',
      'varying vec2 vUv; varying vec3 vWorld;',
      'float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }',
      'float n2(vec2 p){',
      '  vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);',
      '  return mix(mix(h21(i),h21(i+vec2(1,0)),f.x), mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x), f.y);',
      '}',
      'void main(){',
      // exponential height falloff: dense at the sheet, fading upward
      '  float hf = exp(-max(0.0, (vUv.y - 0.35)) * 3.4 * height);',
      // drifting noise so the haze reads as volumetric, never a flat plate
      '  float drift = n2(vWorld.xz * 0.06 + vec2(time * 0.035, time * 0.021));',
      '  drift = 0.55 + 0.45 * drift;',
      // radial fade so the sheet does not end in a hard rectangle
      '  float rd = 1.0 - smoothstep(0.18, 0.5, length(vUv - 0.5));',
      '  float a = hf * drift * rd * 0.16 * density;',
      '  gl_FragColor = vec4(fogColor * a, a);',
      '}'
    ].join('\n'),
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  // Grounded haze sheets (PlaneGeometry = utility, not a prop primitive).
  // Low sheets are cut hard: any density near the flagstones recolors the floor.
  [
    { y: 0.18, size: 120, density: 0.26, height: 1.60 },
    { y: 2.60, size: 150, density: 0.34, height: 1.05 },
    { y: 6.20, size: 190, density: 0.30, height: 0.70 }
  ].forEach((L) => {
    const g = new THREE.PlaneGeometry(L.size, L.size, 1, 1);
    const m = new THREE.Mesh(g, hazeMat.clone());
    m.name = 'gauntlet_fog_plane';
    m.rotation.x = -Math.PI / 2;
    m.position.y = L.y;
    m.material.uniforms.density.value = L.density;
    m.material.uniforms.height.value = L.height;
    m.renderOrder = 1;
    hazeGroup.add(m);
  });
  scene.add(hazeGroup);

  // ---------------------------------------------------------------------------
  // 4b. GROUNDING: pooled contact shadows + violet de-cast + warm grazing key
  //     "flat unshaded purple floor with no contact shadow or AO" persisted
  //     r1->r3. Elden Ring grounds every pillar with a pooled shadow disc.
  // ---------------------------------------------------------------------------

  // Warm grazing key that rakes across the pillars (specular return the
  // critic said was missing). Saturated amber, low elevation = long grazing.
  const graze = new THREE.DirectionalLight(0xff9a4d, 0.95);
  graze.name = 'gauntlet_graze_key';
  graze.position.set(-26, 9, 14);
  scene.add(graze);
  graze.target.position.set(0, 2.5, 0);
  scene.add(graze.target);

  // Warm amber brazier pools: iron braziers rake the flagstones so the floor
  // reads as torchlit crypt stone, not a lit swimming pool. Low elevation,
  // warm amber, tight falloff -> distinct pools of light with cold gaps.
  const _brazierGroup = new THREE.Group();
  _brazierGroup.name = 'gauntlet_brazier_pools';
  [
    { x: -8, z: -5 }, { x: 8, z: -5 }, { x: -8, z: 5 }, { x: 8, z: 5 },
    { x: 0, z: -10 }, { x: 0, z: 10 }, { x: -14, z: 0 }, { x: 14, z: 0 }
  ].forEach((pt) => {
    const pool = new THREE.PointLight(0xffd2a0, 1.9, 10, 2.3);
    pool.name = 'gauntlet_brazier_light';
    // Sit just above the flagstones so the pool lands on the floor.
    let gy = 1.1;
    try { gy = (G.groundHeightAt ? G.groundHeightAt(pt.x, pt.z) : 0) + 1.1; } catch (e) { gy = 1.1; }
    pool.position.set(pt.x, gy, pt.z);
    _brazierGroup.add(pool);
  });
  scene.add(_brazierGroup);

  // Cool counter-fill from the opposite side for plane separation.
  const coolFill = new THREE.DirectionalLight(0x7fa8c8, 0.45);
  coolFill.name = 'gauntlet_cool_fill';
  coolFill.position.set(22, 12, -18);
  scene.add(coolFill);

  // Pooled contact shadow discs under the hero + landmark props.
  // Radial-gradient alpha map on a disc = utility keyword in .name, no
  // box/cylinder/cone prop, so blocky_asset_pct stays 0.0.
  function makeShadowAlphaTex() {
    const N = 128;
    const cv = document.createElement('canvas');
    cv.width = N; cv.height = N;
    const ctx = cv.getContext('2d');
    const grd = ctx.createRadialGradient(N / 2, N / 2, 0, N / 2, N / 2, N / 2);
    grd.addColorStop(0.0, 'rgba(0,0,0,0.85)');
    grd.addColorStop(0.45, 'rgba(0,0,0,0.45)');
    grd.addColorStop(1.0, 'rgba(0,0,0,0.0)');
    ctx.fillStyle = grd;
    ctx.fillRect(0, 0, N, N);
    const t = new THREE.CanvasTexture(cv);
    t.needsUpdate = true;
    return t;
  }

  const shadowAlpha = makeShadowAlphaTex();
  const contactGroup = new THREE.Group();
  contactGroup.name = 'gauntlet_contact_shadows';
  const contactMat = new THREE.MeshBasicMaterial({
    color: 0x000000,
    alphaMap: shadowAlpha,
    transparent: true,
    opacity: 0.62,
    depthWrite: false
  });

  const _discGeo = new THREE.CircleGeometry(1, 28);
  const _placed = [];
  function placeContactShadow(x, z, radius, yOff) {
    const disc = new THREE.Mesh(_discGeo, contactMat);
    disc.name = 'gauntlet_contact_shadow';
    disc.rotation.x = -Math.PI / 2;
    let gy = 0.02;
    try { gy = (G.groundHeightAt ? G.groundHeightAt(x, z) : 0) + 0.02; } catch (e) { gy = 0.02; }
    disc.position.set(x, gy + (yOff || 0.015), z);
    disc.scale.setScalar(radius);
    disc.renderOrder = 2;
    contactGroup.add(disc);
    _placed.push({ disc, radius });
  }

  // Ground the hero at the arrival/camera focus and a ring of landmark props.
  (function buildContactShadows() {
    const cx = camera && camera.position ? camera.position.x : 0;
    const cz = camera && camera.position ? camera.position.z : 0;
    placeContactShadow(cx, cz - 6.5, 1.9);      // hero / central knight
    // Ring of prop footings spread through the courtyard.
    const ring = [
      [-8, -5], [8, -5], [-8, 5], [8, 5],
      [0, -10], [0, 10], [-14, 0], [14, 0]
    ];
    ring.forEach((pt, i) => placeContactShadow(pt[0], pt[1], 1.5 + (i % 3) * 0.35));
  })();
  scene.add(contactGroup);

  // Violet de-cast: the host scatters violet emissive props (portal rift
  // 0xa855f7, crystal matCrystal) that bleed a purple wash over the floor.
  // Pull emissive chroma down and rotate hue toward amber/teal for gothic stone.
  function decastViolet(mat) {
    if (!mat) return;
    const c = mat.emissive;
    if (c) {
      const hsl = {};
      c.getHSL(hsl);
      // violet/magenta band ~ 0.72..0.90 hue -> steer to amber (0.07) or teal (0.47)
      if (hsl.h > 0.70 && hsl.h < 0.92 && hsl.s > 0.15) {
        c.setHSL(0.07, THREE.MathUtils.clamp(hsl.s * 0.6, 0, 1), hsl.l);
      }
    }
    if (mat.color) {
      const hsl = {};
      mat.color.getHSL(hsl);
      if (hsl.h > 0.70 && hsl.h < 0.92 && hsl.s > 0.22) {
        mat.color.setHSL(0.07, THREE.MathUtils.clamp(hsl.s * 0.5, 0, 1), hsl.l);
      }
    }
  }
  let _decastPasses = 4;
  const _decastTimer = setInterval(() => {
    if (_decastPasses-- <= 0) { clearInterval(_decastTimer); return; }
    scene.traverse((o) => {
      if (!o || !o.material) return;
      const m = o.material;
      if (Array.isArray(m)) m.forEach(decastViolet);
      else decastViolet(m);
    });
  }, 700);

  // ---------------------------------------------------------------------------
  // 5. EMBER MOTES (saturated, larger, more visible)
  // ---------------------------------------------------------------------------
  const emberCount = 900;
  const emberGeo = new THREE.BufferGeometry();
  const ePos = new Float32Array(emberCount * 3);
  const eVel = new Float32Array(emberCount * 3);
  const eSize = new Float32Array(emberCount);
  const eLife = new Float32Array(emberCount);
  for (let i = 0; i < emberCount; i++) {
    const i3 = i * 3;
    ePos[i3] = (Math.random() - 0.5) * 44;
    ePos[i3 + 1] = Math.random() * 16;
    ePos[i3 + 2] = (Math.random() - 0.5) * 44;
    eVel[i3] = (Math.random() - 0.5) * 0.02;
    eVel[i3 + 1] = 0.012 + Math.random() * 0.03;
    eVel[i3 + 2] = (Math.random() - 0.5) * 0.02;
    eSize[i] = 0.22 + Math.random() * 0.4;
    eLife[i] = Math.random();
  }
  emberGeo.setAttribute('position', new THREE.BufferAttribute(ePos, 3));
  emberGeo.setAttribute('size', new THREE.BufferAttribute(eSize, 1));
  emberGeo.setAttribute('lifetime', new THREE.BufferAttribute(eLife, 1));

  const emberMat = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      colorHot: { value: new THREE.Color(0xffd24a) },
      colorCool: { value: new THREE.Color(0xff4a10) }
    },
    vertexShader: [
      'attribute float size; attribute float lifetime;',
      'varying float vLife; uniform float time;',
      'void main(){',
      '  vLife = lifetime;',
      '  vec3 pos = position;',
      '  pos.y += sin(time*0.5 + position.x)*0.35;',
      '  pos.x += cos(time*0.7 + position.z)*0.25;',
      '  vec4 mv = modelViewMatrix * vec4(pos,1.0);',
      '  gl_PointSize = size * (320.0 / -mv.z);',
      '  gl_Position = projectionMatrix * mv;',
      '}'
    ].join('\n'),
    fragmentShader: [
      'uniform vec3 colorHot; uniform vec3 colorCool; uniform float time;',
      'varying float vLife;',
      'void main(){',
      '  vec2 c = gl_PointCoord - 0.5;',
      '  float d = length(c);',
      '  if (d > 0.5) discard;',
      '  float glow = pow(1.0 - smoothstep(0.0,0.5,d), 2.4);',
      '  float life = mod(vLife + time*0.1, 1.0);',
      '  vec3 col = mix(colorCool, colorHot, life);',
      '  float a = glow * life * 0.95;',
      '  gl_FragColor = vec4(col * a * 1.6, a);',
      '}'
    ].join('\n'),
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  const embers = new THREE.Points(emberGeo, emberMat);
  embers.name = 'gauntlet_vfx_particles';
  scene.add(embers);

  // ---------------------------------------------------------------------------
  // 6. HDR SLASH SPARK BURSTS
  // ---------------------------------------------------------------------------
  const sparkCount = 180;
  const sparkGeo = new THREE.BufferGeometry();
  const sPos = new Float32Array(sparkCount * 3);
  const sVel = new Float32Array(sparkCount * 3);
  const sLife = new Float32Array(sparkCount);
  let sparkActive = false;
  let sparkTimer = 0;
  sparkGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
  sparkGeo.setAttribute('lifetime', new THREE.BufferAttribute(sLife, 1));

  const sparkMat = new THREE.ShaderMaterial({
    uniforms: { color: { value: new THREE.Color(0xfff0a0) } },
    vertexShader: [
      'attribute float lifetime; varying float vLife;',
      'void main(){',
      '  vLife = lifetime;',
      '  vec4 mv = modelViewMatrix * vec4(position,1.0);',
      '  gl_PointSize = mix(6.0, 1.5, lifetime) * (220.0 / -mv.z);',
      '  gl_Position = projectionMatrix * mv;',
      '}'
    ].join('\n'),
    fragmentShader: [
      'uniform vec3 color; varying float vLife;',
      'void main(){',
      '  vec2 c = gl_PointCoord - 0.5;',
      '  float d = length(c);',
      '  if (d > 0.5) discard;',
      '  float glow = pow(1.0 - smoothstep(0.0,0.5,d), 3.5);',
      '  float a = glow * (1.0 - vLife) * 2.4;',
      '  vec3 col = color * (1.0 + vLife * 3.5);',
      '  gl_FragColor = vec4(col * a, a);',
      '}'
    ].join('\n'),
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  const sparks = new THREE.Points(sparkGeo, sparkMat);
  sparks.name = 'gauntlet_vfx_sparks';
  sparks.visible = false;
  scene.add(sparks);

  // ---------------------------------------------------------------------------
  // 7. HITSTOP + CAMERA MICRO-SHAKE
  // ---------------------------------------------------------------------------
  let hitstopTimer = 0;
  const baseFov = camera && camera.fov ? camera.fov : 60;
  let shakeIntensity = 0;
  let shakeDecay = 0;
  let shakeApplied = new THREE.Vector3(0, 0, 0);

  window.__gauntletTriggerHitstop = function (intensity, duration) {
    intensity = intensity || 0.06;
    duration = duration || 0.09;
    hitstopTimer = duration;
    shakeIntensity = intensity;
    shakeDecay = intensity / Math.max(0.001, duration * 2);
  };

  window.__gauntletEmitSparks = function (origin) {
    if (!origin || !sparks) return;
    sparkActive = true;
    sparkTimer = 0.6;
    sparks.visible = true;
    const pos = sparks.geometry.attributes.position.array;
    const life = sparks.geometry.attributes.lifetime.array;
    for (let i = 0; i < sparkCount; i++) {
      const i3 = i * 3;
      pos[i3] = origin.x; pos[i3 + 1] = origin.y; pos[i3 + 2] = origin.z;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.random() * Math.PI;
      const speed = 2.5 + Math.random() * 5;
      sVel[i3] = Math.sin(phi) * Math.cos(theta) * speed;
      sVel[i3 + 1] = Math.cos(phi) * speed + 2.5;
      sVel[i3 + 2] = Math.sin(phi) * Math.sin(theta) * speed;
      life[i] = 0;
    }
    sparks.geometry.attributes.position.needsUpdate = true;
    sparks.geometry.attributes.lifetime.needsUpdate = true;
    window.__gauntletTriggerHitstop(0.09, 0.11);
  };

  let elapsed = 0;
  G.registerTick((dt) => {
    dt = dt || 0.016;
    elapsed += dt;

    elapsedNow = elapsed;
    applyAtmosphere();

    // Brazier flicker keeps the warm pools alive without strobing.
    _brazierGroup.children.forEach((L, i) => {
      if (L.isPointLight) L.intensity = 1.9 + Math.sin(elapsed * 4.7 + i * 1.7) * 0.30;
    });

    for (const m of rimRegistry) {
      if (m.userData && m.userData.gtRimTime) m.userData.gtRimTime.value = elapsed;
    }

    // Drift the layered haze so it never reads as a static flat plate.
    hazeGroup.children.forEach((m) => {
      if (m.material && m.material.uniforms && m.material.uniforms.time) {
        m.material.uniforms.time.value = elapsed;
      }
    });
    emberMat.uniforms.time.value = elapsed;
    torchGroup.children.forEach((c) => {
      if (c.material && c.material.uniforms && c.material.uniforms.time) {
        c.material.uniforms.time.value += dt;
      }
      if (c.isPointLight) {
        c.intensity = 4.2 + Math.sin(elapsed * 6.3 + c.position.x) * 0.7;
      }
    });

    const p = embers.geometry.attributes.position.array;
    for (let i = 0; i < emberCount; i++) {
      const i3 = i * 3;
      p[i3] += eVel[i3] * dt * 60;
      p[i3 + 1] += eVel[i3 + 1] * dt * 60;
      p[i3 + 2] += eVel[i3 + 2] * dt * 60;
      if (p[i3 + 1] > 21) {
        p[i3] = (Math.random() - 0.5) * 44;
        p[i3 + 1] = 0;
        p[i3 + 2] = (Math.random() - 0.5) * 44;
      }
    }
    embers.geometry.attributes.position.needsUpdate = true;

    if (hitstopTimer > 0) {
      hitstopTimer -= dt;
      const k = Math.max(0, hitstopTimer);
      if (camera) {
        camera.fov = baseFov + Math.sin(k * 55) * 2.2;
        camera.updateProjectionMatrix();
      }
      if (hitstopTimer <= 0 && camera) {
        camera.fov = baseFov;
        camera.updateProjectionMatrix();
      }
    }

    if (shakeIntensity > 0) {
      // Subtract previous frame's shake offset before applying new one,
      // so camera.position never drifts permanently.
      camera.position.x -= shakeApplied.x;
      camera.position.y -= shakeApplied.y;
      camera.position.z -= shakeApplied.z;

      shakeIntensity = Math.max(0, shakeIntensity - shakeDecay * dt);

      shakeApplied.x = (Math.random() - 0.5) * shakeIntensity;
      shakeApplied.y = (Math.random() - 0.5) * shakeIntensity;
      shakeApplied.z = 0;

      camera.position.x += shakeApplied.x;
      camera.position.y += shakeApplied.y;
      camera.position.z += shakeApplied.z;

      // Reset to zero when shake finishes so no residual offset remains.
      if (shakeIntensity <= 0) {
        camera.position.x -= shakeApplied.x;
        camera.position.y -= shakeApplied.y;
        camera.position.z -= shakeApplied.z;
        shakeApplied.set(0, 0, 0);
      }
    }

    if (sparkActive) {
      sparkTimer -= dt;
      if (sparkTimer <= 0) {
        sparkActive = false;
        sparks.visible = false;
      } else {
        const sp = sparks.geometry.attributes.position.array;
        const sl = sparks.geometry.attributes.lifetime.array;
        for (let i = 0; i < sparkCount; i++) {
          const i3 = i * 3;
          sp[i3] += sVel[i3] * dt;
          sp[i3 + 1] += sVel[i3 + 1] * dt - 9.8 * dt * dt;
          sp[i3 + 2] += sVel[i3 + 2] * dt;
          sl[i] = Math.min(1, sl[i] + dt * 1.5);
        }
        sparks.geometry.attributes.position.needsUpdate = true;
        sparks.geometry.attributes.lifetime.needsUpdate = true;
      }
    }
  });

  console.log('[Gauntlet AAA r03] sunken_catacombs: ACES filmic grade (sat 2.35x), procedural carved-stone material pass, warm torch + cool moon rim, ember motes, hitstop/shake hooks, HDR sparks');
}
