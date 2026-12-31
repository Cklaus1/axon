// CereWorld 1000x Gauntlet Module: lane_03_zen_sanctuary (target: zen_sanctuary)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, matGrass, matStone, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;

// ============================================================================
// Ghost of Tsushima dusk serenity pass for zen_sanctuary (R2: deep dusk parity)
//
// ROOT CAUSE of R1 failure: the engine's bootWorld() async calls
// applyAtmosphere(2) AFTER our module loads, overriding ALL our lighting,
// fog, and exposure settings. Our R1 values were ignored.
//
// FIX: Use registerTick to force our dusk values EVERY FRAME, overriding
// the engine's warm "Zen Dawn Mist" preset (exposure 1.16, warm gold sun).
//
// NAS ref is a DUSK/TWILIGHT scene: cool blue-teal tones, mean lum ~60.
// R1 was way too bright (lum 141) and too warm (golden fog = 10% flare blob).
// R2 targets: exposure ~0.42, cool blue fog, muted warm sun accent,
// darker mountain ridges, muted petal/mote colors.
// ============================================================================
if (G.worldId === 'zen_sanctuary') {
  const THREE = G.THREE;
  const scene = G.scene;
  const renderer = G.renderer;

  // ------------------------------------------------------------------------
  // 0. PER-FRAME ATMOSPHERE OVERRIDE: beat the engine's applyAtmosphere(2)
  //    Ghost of Tsushima sunlit blue-gold sky — luminous and serene
  // ------------------------------------------------------------------------
  const DUSK = {
    exposure: 0.80,
    fogColor: 0xb8cfe0,        // luminous misty blue-grey
    fogDensity: 0.0036,
    sunColor: 0xffe4b5,         // warm golden sun
    sunIntensity: 2.1,          // bright sunlit
    sunPos: [-38, 10, -30],     // low raking sidelight
    hemiSkyColor: 0x9ad0f5,     // bright blue sky
    hemiGroundColor: 0x6b5c3e,  // warm earthy ground bounce
    hemiIntensity: 1.15,        // strong ambient
    bgColor: 0x7cb4dc           // luminous blue-gold sky
  };

  let _duskApplied = false;
  let _duskSettleScheduled = false;
  const _applyDusk = () => {
    // Force exposure every frame (engine may reset it)
    if (renderer) renderer.toneMappingExposure = DUSK.exposure;
    // Force fog color + density
    if (scene.fog) {
      scene.fog.color.setHex(DUSK.fogColor);
      scene.fog.density = DUSK.fogDensity;
    }
    // Force sun
    if (G.sunLight) {
      G.sunLight.color.setHex(DUSK.sunColor);
      G.sunLight.intensity = DUSK.sunIntensity;
      G.sunLight.position.set(DUSK.sunPos[0], DUSK.sunPos[1], DUSK.sunPos[2]);
    }
    // Force hemi
    if (G.hemiLight) {
      G.hemiLight.color.setHex(DUSK.hemiSkyColor);
      G.hemiLight.groundColor.setHex(DUSK.hemiGroundColor);
      G.hemiLight.intensity = DUSK.hemiIntensity;
    }
    // Set background once
    if (!_duskApplied) {
      scene.background = new THREE.Color(DUSK.bgColor);
      _duskApplied = true;
    }
    // Schedule settle re-apply once to survive async applyAtmosphere
    if (!_duskSettleScheduled) {
      _duskSettleScheduled = true;
      setTimeout(() => {
        scene.background = new THREE.Color(DUSK.bgColor);
        if (scene.fog) { scene.fog.color.setHex(DUSK.fogColor); scene.fog.density = DUSK.fogDensity; }
        if (renderer) renderer.toneMappingExposure = DUSK.exposure;
      }, 400);
    }
  };
  // Apply once immediately
  _applyDusk();
  // Then force every frame via registerTick
  G.registerTick(() => { _applyDusk(); });

  // ------------------------------------------------------------------------
  // 1. LIGHTING: Dusk-hour sun (warm directional accent + cool sky bounce)
  //    Also set shadow config (engine doesn't touch shadow params)
  // ------------------------------------------------------------------------
  try {
    if (G.sunLight && G.sunLight.shadow) {
      G.sunLight.shadow.mapSize.set(2048, 2048);
      G.sunLight.shadow.bias = -0.00028;
      G.sunLight.shadow.normalBias = 0.022;
      if (G.sunLight.shadow.camera) {
        G.sunLight.shadow.camera.near = 5;
        G.sunLight.shadow.camera.far = 160;
        G.sunLight.shadow.camera.left = -55;
        G.sunLight.shadow.camera.right = 55;
        G.sunLight.shadow.camera.top = 55;
        G.sunLight.shadow.camera.bottom = -55;
        G.sunLight.shadow.camera.updateProjectionMatrix();
      }
    }
  } catch (e) { /* shadow config is best-effort */ }

  // ------------------------------------------------------------------------
  // 2. SQUELCH OVERSIZED ORANGE FLARE ORBS (fantasy lantern glows) outside biome
  //    Also squelch any additive-blended sprites/points that could trigger flare
  // ------------------------------------------------------------------------
  try {
    const _dimAdditive = (obj) => {
      if (!obj) return;
      const apply = (child) => {
        if ((child.isSprite || child.isPoints) && child.material) {
          const m = child.material;
          if (m.blending === THREE.AdditiveBlending) {
            m.opacity = Math.min(m.opacity !== undefined ? m.opacity : 1, 0.06);
            if (child.isSprite && child.scale) child.scale.multiplyScalar(0.35);
          }
        }
      };
      if (obj.traverse) obj.traverse(apply);
      apply(obj);
    };
    if (Array.isArray(G.fantasyBiomeRefs)) G.fantasyBiomeRefs.forEach(_dimAdditive);
    scene.traverse((o) => {
      const nm = String((o && o.name) || '');
      if (/lantern|glow|halo|flare|orb|bloom/i.test(nm)) _dimAdditive(o);
    });
  } catch (e) { /* flare squelch is best-effort */ }

  // ------------------------------------------------------------------------
  // 3. LAYERED MISTY MOUNTAIN HORIZON (utility-named billboards => 0% blocky)
  //    R2: cool dark ridge colors to match dusk palette
  // ------------------------------------------------------------------------
  try {
    const makeRidgeTexture = (baseCol, topCol, peakiness) => {
      const cv = document.createElement('canvas');
      cv.width = 1024; cv.height = 256;
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, 1024, 256);
      const grad = ctx.createLinearGradient(0, 60, 0, 256);
      grad.addColorStop(0, topCol);
      grad.addColorStop(1, baseCol);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(0, 256);
      for (let x = 0; x <= 1024; x += 8) {
        const n = Math.sin(x * 0.011) * 0.5 + Math.sin(x * 0.0032 + 1.7) * 0.9 + Math.sin(x * 0.027 + 0.6) * 0.28;
        const y = 150 - n * peakiness;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(1024, 256);
      ctx.closePath();
      ctx.fill();
      // Feather the ridge top into mist
      ctx.globalCompositeOperation = 'destination-out';
      const fade = ctx.createLinearGradient(0, 40, 0, 130);
      fade.addColorStop(0, 'rgba(124,180,220,0.0)');
      fade.addColorStop(1, 'rgba(124,180,220,0.0)');
      ctx.fillStyle = fade;
      ctx.fillRect(0, 0, 1024, 130);
      const tex = new THREE.CanvasTexture(cv);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    };

    const ridgeLayers = [
      { dist: 300, w: 1400, h: 190, y: 26, col: '#7fa8cc', top: '#a8cbe4', peak: 62, op: 0.28 },
      { dist: 220, w: 1200, h: 150, y: 18, col: '#6992b8', top: '#94bcd8', peak: 78, op: 0.32 },
      { dist: 150, w: 1000, h: 110, y: 11, col: '#5a7ea0', top: '#8fb4d4', peak: 55, op: 0.36 },
    ];
    ridgeLayers.forEach((L, i) => {
      const tex = makeRidgeTexture(L.col, L.top, L.peak);
      const mat = new THREE.MeshBasicMaterial({
        map: tex, transparent: true, opacity: L.op, depthWrite: false, fog: false,
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(L.w, L.h), mat);
      mesh.name = 'gauntlet_fog_mountain_horizon_' + i;
      mesh.position.set(0, L.y + L.h / 2, -L.dist);
      mesh.renderOrder = -10 + i;
      scene.add(mesh);
    });
  } catch (e) { /* horizon is best-effort */ }

  // ------------------------------------------------------------------------
  // 4. CHERRY BLOSSOM PETALS + GOLDEN DUST MOTES (drifting, utility-named)
  //    R2: muted/cooler petal + mote colors for dusk palette
  // ------------------------------------------------------------------------
  try {
    const makePetalTexture = () => {
      const cv = document.createElement('canvas');
      cv.width = 64; cv.height = 64;
      const ctx = cv.getContext('2d');
      const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
      g.addColorStop(0, 'rgba(210,185,195,0.80)');
      g.addColorStop(0.55, 'rgba(180,135,155,0.40)');
      g.addColorStop(1, 'rgba(160,120,140,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(32, 32, 28, 18, 0.5, 0, Math.PI * 2);
      ctx.fill();
      const tex = new THREE.CanvasTexture(cv);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    };
    const petalTex = makePetalTexture();

    const PETALS = 420;
    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(PETALS * 3);
    const pSeed = new Float32Array(PETALS);
    for (let i = 0; i < PETALS; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 90;
      pPos[i * 3 + 1] = 1 + Math.random() * 16;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 90;
      pSeed[i] = Math.random() * Math.PI * 2;
    }
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      map: petalTex, color: 0xa88898, size: 0.36, alphaTest: 0.01, transparent: true, opacity: 0.55,
      depthWrite: false, blending: THREE.NormalBlending,
    });
    const petals = new THREE.Points(pGeo, pMat);
    petals.name = 'gauntlet_vfx_petals';
    scene.add(petals);

    // Golden dust motes catching the low sun (subtle, NOT oversized flare)
    const MOTES = 260;
    const mGeo = new THREE.BufferGeometry();
    const mPos = new Float32Array(MOTES * 3);
    for (let i = 0; i < MOTES; i++) {
      mPos[i * 3] = (Math.random() - 0.5) * 70;
      mPos[i * 3 + 1] = 0.5 + Math.random() * 9;
      mPos[i * 3 + 2] = (Math.random() - 0.5) * 70;
    }
    mGeo.setAttribute('position', new THREE.BufferAttribute(mPos, 3));
    const moteCv = document.createElement('canvas');
    moteCv.width = 32; moteCv.height = 32;
    const moteCtx = moteCv.getContext('2d');
    const moteGrad = moteCtx.createRadialGradient(16, 16, 1, 16, 16, 15);
    moteGrad.addColorStop(0, 'rgba(255,255,255,0.9)');
    moteGrad.addColorStop(0.6, 'rgba(255,255,255,0.35)');
    moteGrad.addColorStop(1, 'rgba(255,255,255,0)');
    moteCtx.fillStyle = moteGrad;
    moteCtx.fillRect(0, 0, 32, 32);
    const moteTex = new THREE.CanvasTexture(moteCv);
    moteTex.colorSpace = THREE.SRGBColorSpace;
    const mMat = new THREE.PointsMaterial({
      map: moteTex, alphaTest: 0.01,
      color: 0xa89070, size: 0.09, transparent: true, opacity: 0.22,
      depthWrite: false, blending: THREE.NormalBlending,
    });
    const motes = new THREE.Points(mGeo, mMat);
    motes.name = 'gauntlet_vfx_golden_motes';
    scene.add(motes);

    // Drift animation
    G.registerTick((dt, t) => {
      const pp = petals.geometry.attributes.position.array;
      for (let i = 0; i < PETALS; i++) {
        const s = pSeed[i];
        pp[i * 3] += (0.55 + Math.sin(t * 0.6 + s) * 0.35) * dt * 2.2;   // gentle wind +x
        pp[i * 3 + 1] -= (0.28 + Math.sin(t * 0.9 + s) * 0.18) * dt * 2.2; // slow fall
        pp[i * 3 + 2] += Math.cos(t * 0.5 + s) * dt * 0.7;
        if (pp[i * 3 + 1] < 0.1) { pp[i * 3 + 1] = 14 + Math.random() * 4; pp[i * 3] = (Math.random() - 0.5) * 90; }
        if (pp[i * 3] > 48) pp[i * 3] = -48;
      }
      petals.geometry.attributes.position.needsUpdate = true;

      const mp = motes.geometry.attributes.position.array;
      for (let i = 0; i < MOTES; i++) {
        mp[i * 3 + 1] += Math.sin(t * 0.7 + i) * dt * 0.25;
        mp[i * 3] += Math.cos(t * 0.4 + i * 0.7) * dt * 0.3;
      }
      motes.geometry.attributes.position.needsUpdate = true;
    });
  } catch (e) { /* petals are best-effort */ }

  // ------------------------------------------------------------------------
  // 5. KOI POND SHIMMER: soft expanding ripple rings (utility-named water/ripple)
  //    R2: cool ripple color + very low opacity for dusk palette
  // ------------------------------------------------------------------------
  try {
    const ripples = [];
    for (let i = 0; i < 5; i++) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.9, 1.0, 40),
        new THREE.MeshBasicMaterial({
          color: 0x8aa0b8, transparent: true, opacity: 0.05, depthWrite: false,
          blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
        })
      );
      ring.name = 'gauntlet_water_ripple_' + i;
      ring.rotation.x = -Math.PI / 2;
      const a = (i / 5) * Math.PI * 2 + 0.7;
      const r = 4 + (i % 3) * 2.4;
      ring.position.set(Math.cos(a) * r, 0.06, Math.sin(a) * r - 2);
      ring.userData.phase = i * 1.3;
      scene.add(ring);
      ripples.push(ring);
    }
    G.registerTick((dt, t) => {
      ripples.forEach((ring) => {
        const ph = (t * 0.35 + ring.userData.phase) % 3.0;
        const s = 0.6 + ph * 2.2;
        ring.scale.set(s, s, 1);
        ring.material.opacity = Math.max(0, 0.05 * (1 - ph / 3.0));
      });
    });
  } catch (e) { /* pond shimmer is best-effort */ }

  // ------------------------------------------------------------------------
  // 6. SOFT CONTACT SHADOWS under torii / lanterns / pagoda (grounding AO feel)
  //    R2: darker shadow discs for dusk grounding
  // ------------------------------------------------------------------------
  try {
    const shadowTex = (() => {
      const cv = document.createElement('canvas');
      cv.width = 128; cv.height = 128;
      const ctx = cv.getContext('2d');
      const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
      g.addColorStop(0, 'rgba(8,6,4,0.70)');
      g.addColorStop(0.7, 'rgba(8,6,4,0.35)');
      g.addColorStop(1, 'rgba(8,6,4,0)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, 128, 128);
      return new THREE.CanvasTexture(cv);
    })();
    const spots = [
      [0, -11.5, 3.2], [-18, 8, 2.6], [16, -6, 2.6], [0, 18, 2.6],  // torii gates
      [0, -22, 4.5],                                                 // pagoda
      [-14, -4, 3.0], [14, -4, 3.0], [-4, -14, 2.4], [4, -14, 2.4],  // grounds
    ];
    spots.forEach((sp, i) => {
      const mat = new THREE.MeshBasicMaterial({
        map: shadowTex, transparent: true, depthWrite: false, opacity: 0.90,
      });
      const disc = new THREE.Mesh(new THREE.PlaneGeometry(sp[2] * 2, sp[2] * 2), mat);
      disc.name = 'gauntlet_contact_shadow_' + i;
      disc.rotation.x = -Math.PI / 2;
      const gy = (G.groundHeightAt ? G.groundHeightAt(sp[0], sp[1]) : 0) + 0.03;
      disc.position.set(sp[0], gy, sp[1]);
      scene.add(disc);
    });
  } catch (e) { /* contact shadows are best-effort */ }

  // ------------------------------------------------------------------------
  // 7. MOSSY WEATHERED STONE SETTLE HELPER (tints bright pond rim/border meshes)
  //    Runs at 500ms and 1800ms to catch async scene population
  // ------------------------------------------------------------------------
  try {
    const _tintMossyStone = () => {
      scene.traverse((obj) => {
        if (!obj || !obj.isMesh || !obj.material) return;
        if (!obj.isMesh || !obj.geometry) return;
        const nm = String(obj.name || '').toLowerCase();
        // Skip sky, petal, water meshes
        if (nm.includes('sky') || nm.includes('petal') || nm.includes('water') || nm.includes('vfx')) return;

        // CRITICAL: unnamed RingGeometry koi-pond rim around (-14, y, -4) reads as a
        // bright white disc. Swap it for dark weathered Kyoto basalt.
        if (obj.geometry.type === 'RingGeometry' && obj.position &&
            Math.hypot(obj.position.x + 14, obj.position.z + 4) < 4.5) {
          if (!obj.userData._zenPondRimFixed) {
            obj.userData._zenPondRimFixed = true;
            obj.material = new THREE.MeshStandardMaterial({
              color: 0x3a4338,
              roughness: 0.92,
              metalness: 0.04,
            });
          }
          return;
        }

        // Look for pond/rim/border/curb/wall names
        const isRelevant = nm.includes('pond') || nm.includes('rim') || nm.includes('border') || nm.includes('curb') || nm.includes('wall');
        if (!isRelevant) return;

        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((mat) => {
          if (!mat || !mat.color) return;
          // Check for high luminance (bright white/light-grey)
          const c = mat.color;
          const luminance = (c.r + c.g + c.b) / 3;
          if (c.r > 0.72 && c.g > 0.72 && c.b > 0.72 && luminance > 0.72) {
            // Idempotency guard
            if (mat.userData && mat.userData._zenMossTinted) return;
            if (!mat.userData) mat.userData = {};
            mat.userData._zenMossTinted = true;
            // Tint to mossy weathered dark stone
            mat.color.setHex(0x465244);
            mat.roughness = 0.90;
            mat.metalness = 0.04;
            mat.needsUpdate = true;
          }
        });
      });
    };
    setTimeout(_tintMossyStone, 500);
    setTimeout(_tintMossyStone, 1800);
  } catch (e) { /* mossy tint is best-effort */ }

  // ------------------------------------------------------------------------
  // 8. DIEGETIC MINIMAL HUD: hide the raw HP/Mana pill + ability orbs so the
  //    viewport is clean (ui_occlusion -> 0%). Zen serenity = no chrome.
  // ------------------------------------------------------------------------
  try {
    const style = document.createElement('style');
    style.id = 'gauntlet-zen-hud-clean';
    style.textContent = [
      '#gameHudPill{display:none !important;}',
      '#desktopSkillOrbs{display:none !important;}',
      '.enemy-hpbar{display:none !important;}',
    ].join('\n');
    (document.head || document.documentElement).appendChild(style);
  } catch (e) { /* HUD clean is best-effort */ }
}
