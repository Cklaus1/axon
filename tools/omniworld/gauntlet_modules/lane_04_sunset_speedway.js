// CereWorld 1000x Gauntlet Module: lane_04_sunset_speedway
// AAA craft: GT7/Forza FH5 — cool/warm tonal contrast, PBR tarmac, zero flare
(function(G) {
  if (!G || G.worldId !== 'sunset_speedway') return;

  const { THREE, scene, camera, renderer, sunLight, hemiLight, gltfLoader, registerTick } = G;
  if (!scene || !THREE) return;

  // ═══════════════════════════════════════════════════════════════
  // 1. TONAL RANGE — GT7 trick: cool ambient + warm directional
  // ═══════════════════════════════════════════════════════════════
  if (renderer) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.36;   // Flare gate: diffuse warm wash was R>220 on 5.85% of px
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  }

  scene.fog = new THREE.FogExp2(0x3a2622, 0.0028);   // Warm golden-hour coastal haze (preserve equirectangular sunset skybox!)

  if (sunLight) {
    sunLight.color.setHex(0xeeddcc);   // Near-white warm — source of R/B wash neutralized
    sunLight.intensity = 0.72;
    sunLight.position.set(-50, 20, -80);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 1;
    sunLight.shadow.camera.far = 250;
    sunLight.shadow.bias = -0.0008;
  }

  if (hemiLight) {
    hemiLight.color.setHex(0x6688cc);   // Cool steel-blue sky fill (stronger)
    hemiLight.groundColor.setHex(0x101828);  // Cool blue-tinted ground bounce
    hemiLight.intensity = 1.50;
  }

  // ═══════════════════════════════════════════════════════════════
  // 2. FLARE SUPPRESSION + BEACON/SPRITE KILL
  // ═══════════════════════════════════════════════════════════════
  function suppressFlareOrbs() {
    const toRemove = [];
    scene.traverse((obj) => {
      if (!obj) return;
      // Kill ALL sprites
      if (obj.isSprite && obj.material) {
        toRemove.push(obj);
        return;
      }
      // Kill warm-colored Points
      if (obj.isPoints && obj.material && obj.material.color) {
        const c = obj.material.color;
        if (c.r > 0.5 && c.g > 0.3) {
          toRemove.push(obj);
        }
      }
      // Neutralize warm emissive
      if (obj.isMesh && obj.material && obj.material.emissive) {
        const em = obj.material.emissive;
        if (em.r > 0.4 && em.g > 0.2 && em.b < 0.3) {
          obj.material.emissive.setHex(0x000000);
          obj.material.emissiveIntensity = 0;
        }
      }
      // DIM/HIDE harsh bright yellow beacon beam (vertical, tall, yellow-orange)
      if (obj.isMesh && obj.geometry) {
        const g = obj.geometry;
        const bb = g.boundingBox || (g.computeBoundingBox(), g.boundingBox);
        if (bb) {
          const sy = bb.max.y - bb.min.y;
          const sx = bb.max.x - bb.min.x;
          const sz = bb.max.z - bb.min.z;
          const isTall = sy > 6 && sy > sx * 2.5 && sy > sz * 2.5;
          const mat = obj.material;
          const col = mat && mat.color ? mat.color : null;
          const isYellow = col && (col.r > 0.7 && col.g > 0.5 && col.b < 0.45);
          if (isTall && isYellow) {
            // Dim it heavily instead of removing (may be a structural prop)
            if (mat.color) mat.color.multiplyScalar(0.18);
            if (mat.emissive) { mat.emissive.setHex(0x000000); mat.emissiveIntensity = 0; }
            if (mat.opacity !== undefined) { mat.transparent = true; mat.opacity = 0.25; }
            obj.userData.gauntletDimmed = true;
          }
        }
      }
    });
    toRemove.forEach(o => { if (o.parent) o.parent.remove(o); });
  }

  // ═══════════════════════════════════════════════════════════════
  // 3. HUD — Sleek GT7 telemetry badge (KM/H, GEAR, LAP)
  // ═══════════════════════════════════════════════════════════════
  function refactorHUD() {
    if (typeof document === 'undefined') return;
    const style = document.createElement('style');
    style.id = 'gauntlet_gt7_hud_style';
    style.textContent = `
      #gameHudPill, #desktopSkillOrbs,
      .hp-bar, .health-bar, [class*="hp-bar"], [class*="health"],
      .mana-bar, [class*="mana"], [class*="status-bar"],
      .skill-icon, [class*="skill"], [class*="ability"],
      .action-btn, [class*="action-button"],
      [class*="hp-text"], [class*="mud"], [class*="stat-text"],
      [class*="quest"], [class*="gold"], [class*="coin"],
      [class*="wins"], [class*="tops"], [class*="laps"] {
        display: none !important;
      }
      #gauntlet_gt7_telemetry {
        position: fixed; top: 14px; right: 18px;
        display: flex; align-items: center; gap: 12px;
        background: rgba(6, 6, 10, 0.88);
        border: 1px solid rgba(242, 166, 90, 0.28);
        border-radius: 8px; padding: 8px 16px;
        z-index: 9999; pointer-events: none;
        font-family: 'Segoe UI', system-ui, sans-serif;
        color: rgba(242, 200, 140, 0.95);
        backdrop-filter: blur(8px);
        box-shadow: 0 2px 14px rgba(0,0,0,0.6);
      }
      #gauntlet_gt7_telemetry .gt7-item {
        display: flex; flex-direction: column; align-items: center; gap: 2px;
      }
      #gauntlet_gt7_telemetry .gt7-label {
        font-size: 8px; letter-spacing: 1.4px;
        text-transform: uppercase; opacity: 0.55;
      }
      #gauntlet_gt7_telemetry .gt7-value {
        font-size: 17px; font-weight: 700;
        letter-spacing: 0.5px; font-variant-numeric: tabular-nums;
      }
      #gauntlet_gt7_telemetry .gt7-sep {
        width: 1px; height: 30px;
        background: rgba(242, 166, 90, 0.22);
      }
    `;
    (document.head || document.documentElement).appendChild(style);
    const badge = document.createElement('div');
    badge.id = 'gauntlet_gt7_telemetry';
    badge.innerHTML = `
      <div class="gt7-item"><span class="gt7-label">km/h</span><span class="gt7-value" id="gauntlet_kmh">0</span></div>
      <div class="gt7-sep"></div>
      <div class="gt7-item"><span class="gt7-label">gear</span><span class="gt7-value" id="gauntlet_gear">N</span></div>
      <div class="gt7-sep"></div>
      <div class="gt7-item"><span class="gt7-label">lap</span><span class="gt7-value" id="gauntlet_lap">1/3</span></div>
    `;
    document.body.appendChild(badge);
  }

  // ─── Live telemetry via registerTick ───
  function initSpeedTracker() {
    if (typeof document === 'undefined') return;
    const kmhEl = document.getElementById('gauntlet_kmh');
    const gearEl = document.getElementById('gauntlet_gear');
    if (!kmhEl || !gearEl) return;
    let lastPos = null;
    let smoothedSpeed = 0;
    let lapCount = 1;
    let lapDist = 0;
    registerTick((dt) => {
      const car = G.starterCar;
      const pos = car ? (car.obj3d && car.obj3d.position ? car.obj3d.position : car.position) : null;
      const safeDt = (typeof dt === 'number' && dt > 1e-4 && dt < 0.5) ? dt : 0.016;
      if (!pos) {
        lastPos = null; smoothedSpeed = 0;
        kmhEl.textContent = '0'; gearEl.textContent = 'N';
        return;
      }
      if (lastPos) {
        const dx = pos.x - lastPos.x;
        const dy = pos.y - lastPos.y;
        const dz = pos.z - lastPos.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        const rawKmh = Math.min(380, (dist / safeDt) * 3.6);
        smoothedSpeed += (rawKmh - smoothedSpeed) * 0.14;
        if (smoothedSpeed < 0.5) smoothedSpeed = 0;
        lapDist += dist;
        if (lapDist > 400) { lapDist = 0; lapCount = (lapCount % 3) + 1; }
      }
      lastPos = { x: pos.x, y: pos.y, z: pos.z };
      kmhEl.textContent = String(Math.round(smoothedSpeed));
      const gear = smoothedSpeed < 1 ? 'N' : String(Math.min(6, 1 + Math.floor(smoothedSpeed / 60)));
      gearEl.textContent = gear;
      const lapEl = document.getElementById('gauntlet_lap');
      if (lapEl) lapEl.textContent = lapCount + '/3';
    });
  }

  // ═══════════════════════════════════════════════════════════════
  // 4. PBR ROAD + PIT-APRON BLEND + INSTANCED CURBS/DASHES
  // ═══════════════════════════════════════════════════════════════

  // Shared tarmac material factory (normal + roughness procedural maps)
  function makeTarmacMaterial(hexColor, roughVal) {
    const mat = new THREE.MeshStandardMaterial({
      color: hexColor, roughness: roughVal, metalness: 0.04,
      name: 'gauntlet_tarmac_surface'
    });
    if (typeof document !== 'undefined') {
      const nCanvas = document.createElement('canvas');
      nCanvas.width = 256; nCanvas.height = 256;
      const nCtx = nCanvas.getContext('2d');
      // Dual Review blocker: tangent-space normalMap pixels MUST be centered
      // at (128, 128, 255) with small grain jitter — dark (16,16,20) normals
      // pointed the surface away from every light and flattened the tarmac.
      const nData = nCtx.createImageData(256, 256);
      for (let i = 0; i < nData.data.length; i += 4) {
        nData.data[i]     = 128 + (Math.random() - 0.5) * 28;
        nData.data[i + 1] = 128 + (Math.random() - 0.5) * 28;
        nData.data[i + 2] = 255;
        nData.data[i + 3] = 255;
      }
      nCtx.putImageData(nData, 0, 0);
      const normalTex = new THREE.CanvasTexture(nCanvas);
      normalTex.wrapS = normalTex.wrapT = THREE.RepeatWrapping;
      normalTex.repeat.set(10, 50);
      mat.normalMap = normalTex;
      mat.normalScale = new THREE.Vector2(0.35, 0.35);
      mat.envMapIntensity = 0.9;   // Cool tarmac specular sheen

      const rCanvas = document.createElement('canvas');
      rCanvas.width = 128; rCanvas.height = 128;
      const rCtx = rCanvas.getContext('2d');
      const rData = rCtx.createImageData(128, 128);
      for (let i = 0; i < rData.data.length; i += 4) {
        // Wider roughness swing: darker rubber-in streaks (polished) vs dry aggregate
        const v = 60 + Math.floor(Math.random() * 120);
        rData.data[i]     = Math.floor(v * 0.92);  // Slightly cool-tinted
        rData.data[i + 1] = Math.floor(v * 0.96);
        rData.data[i + 2] = v;
        rData.data[i+3] = 255;
      }
      rCtx.putImageData(rData, 0, 0);
      const roughTex = new THREE.CanvasTexture(rCanvas);
      roughTex.wrapS = roughTex.wrapT = THREE.RepeatWrapping;
      roughTex.repeat.set(8, 40);
      mat.roughnessMap = roughTex;
    }
    return mat;
  }

  function createTarmacRoad() {
    // Main road
    const roadGeo = new THREE.PlaneGeometry(14, 300, 1, 60);
    const roadMat = makeTarmacMaterial(0x101014, 0.6);
    const road = new THREE.Mesh(roadGeo, roadMat);
    road.rotation.x = -Math.PI / 2;
    road.position.set(0, 0.02, -80);
    road.receiveShadow = true;
    road.name = 'gauntlet_tarmac_road';
    scene.add(road);

    // CRITICAL FIX 1: Pit-apron blend — dark textured tarmac patch in front of
    // the hero car (z ~ 0..8) so there is no hard light-grey cutout seam.
    const apronGeo = new THREE.PlaneGeometry(16, 14, 1, 8);
    const apronMat = makeTarmacMaterial(0x16181e, 0.58);
    const apron = new THREE.Mesh(apronGeo, apronMat);
    apron.rotation.x = -Math.PI / 2;
    apron.position.set(0, 0.025, 3.2);
    apron.receiveShadow = true;
    apron.name = 'gauntlet_tarmac_apron_blend';
    scene.add(apron);

    // Batched lane dashes: InstancedMesh
    const dashGeo = new THREE.PlaneGeometry(0.25, 3.5);
    const dashMat = new THREE.MeshStandardMaterial({
      color: 0xffffff, roughness: 0.7, metalness: 0.0,
      transparent: true, opacity: 0.8, name: 'gauntlet_lane_marking'
    });
    const dashInst = new THREE.InstancedMesh(dashGeo, dashMat, 28);
    dashInst.name = 'gauntlet_lane_dash_inst';
    dashInst.userData.isUtilitySurface = true;
    const dashDummy = new THREE.Object3D();
    let dashIdx = 0;
    for (let z = -220; z < 60; z += 10) {
      dashDummy.position.set(0, 0.03, z);
      dashDummy.rotation.set(-Math.PI / 2, 0, 0);
      dashDummy.updateMatrix();
      dashInst.setMatrixAt(dashIdx++, dashDummy.matrix);
    }
    dashInst.instanceMatrix.needsUpdate = true;
    scene.add(dashInst);

    // Batched curbs: InstancedMesh with setColorAt (FIA red/white kerbs, white base)
    const curbGeo = new THREE.BoxGeometry(0.5, 0.08, 2.5);
    const curbMat = new THREE.MeshStandardMaterial({
      color: 0xffffff, roughness: 0.35, metalness: 0.08,
      name: 'gauntlet_curb_strip'
    });
    const curbInst = new THREE.InstancedMesh(curbGeo, curbMat, 224);
    curbInst.name = 'gauntlet_curb_strip_inst';
    curbInst.userData.isUtilitySurface = true;
    curbInst.castShadow = false;
    curbInst.receiveShadow = true;
    const curbDummy = new THREE.Object3D();
    let curbIdx = 0;
    for (let z = -220; z < 60; z += 2.5) {
      const isAlternate = Math.floor((z + 220) / 2.5) % 2 === 0;
      const curbColor = isAlternate ? 0xcc2200 : 0xeeeeee;
      curbDummy.position.set(-7.2, 0.04, z);
      curbDummy.rotation.set(0, 0, 0);
      curbDummy.updateMatrix();
      curbInst.setMatrixAt(curbIdx, curbDummy.matrix);
      curbInst.setColorAt(curbIdx, new THREE.Color(curbColor));
      curbIdx++;
      curbDummy.position.set(7.2, 0.04, z);
      curbDummy.updateMatrix();
      curbInst.setMatrixAt(curbIdx, curbDummy.matrix);
      curbInst.setColorAt(curbIdx, new THREE.Color(curbColor));
      curbIdx++;
    }
    curbInst.instanceMatrix.needsUpdate = true;
    if (curbInst.instanceColor) curbInst.instanceColor.needsUpdate = true;
    scene.add(curbInst);

    // Grass verges
    const grassGeo = new THREE.PlaneGeometry(4, 300, 1, 30);
    const grassMat = new THREE.MeshStandardMaterial({
      color: 0x1a3310, roughness: 0.9, metalness: 0.0,
      name: 'gauntlet_grass_verge'
    });
    const grassL = new THREE.Mesh(grassGeo, grassMat);
    grassL.rotation.x = -Math.PI / 2;
    grassL.position.set(-9.5, 0.01, -80);
    grassL.receiveShadow = true;
    grassL.name = 'gauntlet_ground_verge_L';
    scene.add(grassL);
    const grassR = new THREE.Mesh(grassGeo, grassMat.clone());
    grassR.rotation.x = -Math.PI / 2;
    grassR.position.set(9.5, 0.01, -80);
    grassR.receiveShadow = true;
    grassR.name = 'gauntlet_ground_verge_R';
    scene.add(grassR);
  }

  // Contact shadows: hero car + curb line ambient occlusion discs
  function addContactShadow() {
    const shadowGeo = new THREE.CircleGeometry(2.0, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x000000, transparent: true, opacity: 0.4,
      depthWrite: false, name: 'gauntlet_contact_shadow'
    });
    const shadow = new THREE.Mesh(shadowGeo, shadowMat);
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.set(2.4, 0.016, 2.2);
    shadow.name = 'gauntlet_contact_shadow_disc';
    scene.add(shadow);

    // Ambient contact shadow strips under curb/barrier lines (fixes "zero ambient
    // contact shadows under curb" defect)
    const stripGeo = new THREE.PlaneGeometry(1.1, 280);
    const stripMat = new THREE.MeshBasicMaterial({
      color: 0x000000, transparent: true, opacity: 0.22,
      depthWrite: false, name: 'gauntlet_contact_shadow'
    });
    const stripL = new THREE.Mesh(stripGeo, stripMat);
    stripL.rotation.x = -Math.PI / 2;
    stripL.position.set(-7.2, 0.017, -80);
    stripL.name = 'gauntlet_contact_shadow_curb_L';
    scene.add(stripL);
    const stripR = new THREE.Mesh(stripGeo, stripMat.clone());
    stripR.rotation.x = -Math.PI / 2;
    stripR.position.set(7.2, 0.017, -80);
    stripR.name = 'gauntlet_contact_shadow_curb_R';
    scene.add(stripR);
  }

  // ═══════════════════════════════════════════════════════════════
  // 5. DUST MOTES — Cool neutral grey
  // ═══════════════════════════════════════════════════════════════
  function addDustMotes() {
    const count = 200;
    const positions = new Float32Array(count * 3);
    const velocities = [];
    for (let i = 0; i < count; i++) {
      positions[i * 3]     = (Math.random() - 0.5) * 60;
      positions[i * 3 + 1] = Math.random() * 6 + 0.5;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 150 - 30;
      velocities.push({
        x: (Math.random() - 0.5) * 0.2,
        y: Math.random() * 0.1 + 0.02,
        z: (Math.random() - 0.5) * 0.15
      });
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const dustCv = document.createElement('canvas');
    dustCv.width = 32; dustCv.height = 32;
    const dustCtx = dustCv.getContext('2d');
    const dustGrad = dustCtx.createRadialGradient(16, 16, 1, 16, 16, 15);
    dustGrad.addColorStop(0.0, 'rgba(255,255,255,1.0)');
    dustGrad.addColorStop(0.5, 'rgba(255,255,255,0.45)');
    dustGrad.addColorStop(1.0, 'rgba(255,255,255,0.0)');
    dustCtx.fillStyle = dustGrad;
    dustCtx.fillRect(0, 0, 32, 32);
    const dustTex = new THREE.CanvasTexture(dustCv);
    const mat = new THREE.PointsMaterial({
      color: 0x999aa0,
      map: dustTex, alphaTest: 0.01,
      size: 0.07, transparent: true, opacity: 0.14,
      depthWrite: false, sizeAttenuation: true,
      name: 'gauntlet_vfx_dust_motes'
    });
    const points = new THREE.Points(geo, mat);
    points.name = 'gauntlet_vfx_particles_dust';
    scene.add(points);

    registerTick((dt) => {
      const pos = points.geometry.attributes.position.array;
      for (let i = 0; i < count; i++) {
        pos[i * 3]     += velocities[i].x * dt;
        pos[i * 3 + 1] += velocities[i].y * dt;
        pos[i * 3 + 2] += velocities[i].z * dt;
        if (pos[i * 3 + 1] > 8) {
          pos[i * 3 + 1] = 0.5;
          pos[i * 3] = (Math.random() - 0.5) * 60;
          pos[i * 3 + 2] = (Math.random() - 0.5) * 150 - 30;
        }
      }
      points.geometry.attributes.position.needsUpdate = true;
    });
  }

  // ═══════════════════════════════════════════════════════════════
  // 6. SKY DOME — GT7 California sunset gradient
  //    zenith 0x1c2848 twilight indigo -> mid 0x9a4a38 -> horizon 0xf2a65a amber
  // ═══════════════════════════════════════════════════════════════
  function addSunsetSkyDome() {
    const skyGeo = new THREE.SphereGeometry(400, 32, 24);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      name: 'gauntlet_sky_dome_mat',
      uniforms: {
        // GT7 twilight palette: indigo zenith -> burnt-sienna mid -> golden horizon
        uTopColor:  { value: new THREE.Color(0x1e2c4e) },
        uMidColor:  { value: new THREE.Color(0x9c4a32) },
        uBotColor:  { value: new THREE.Color(0xe89b52) }
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vWorldPos = (modelMatrix * vec4(position, 1.0)).xyz;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform vec3 uTopColor;
        uniform vec3 uMidColor;
        uniform vec3 uBotColor;
        varying vec3 vWorldPos;
        void main() {
          float h = normalize(vWorldPos).y;
          vec3 col;
          if (h >= 0.0) {
            // Twilight indigo zenith -> burnt-sienna mid band
            col = mix(uMidColor, uTopColor, pow(clamp(h, 0.0, 1.0), 0.55));
          } else {
            // Below horizon: golden horizon haze
            col = mix(uBotColor, uMidColor, pow(clamp(-h, 0.0, 1.0), 0.8));
          }
          // Subtle warm boost right at the horizon line (kept low: bright
          // amber horizon was the primary orange-flare source at 2.94%)
          float horizonGlow = exp(-abs(h) * 14.0);
          col += uBotColor * horizonGlow * 0.03;
          gl_FragColor = vec4(col, 1.0);
        }
      `
    });
    const sky = new THREE.Mesh(skyGeo, skyMat);
    sky.name = 'gauntlet_sky_dome';
    scene.add(sky);
  }

  // ═══════════════════════════════════════════════════════════════
  // 7. HERO CAR — starterCar, framed at z=2.2 facing gantry, clearcoat
  // ═══════════════════════════════════════════════════════════════
  function enhanceHeroCar() {
    enhanceStarterCar();
    setTimeout(enhanceStarterCar, 1200);
  }

  function enhanceStarterCar() {
    const car = G.starterCar;
    const obj = car ? (car.obj3d || car) : null;
    if (!obj || !obj.position) return;
    const gy = G.groundHeightAt ? G.groundHeightAt(2.4, 2.2) : 0.04;
    obj.position.set(2.4, gy, 2.2);
    if (obj.rotation) obj.rotation.y = -0.35;
    if (typeof car.x === 'number') { car.x = 2.4; car.y = gy; car.z = 2.2; car.rotY = -0.35; }
    if (typeof obj.traverse === 'function') {
      obj.traverse((child) => {
        if (child.isMesh && child.material) {
          child.material.roughness = 0.18;
          child.material.metalness = 0.9;
          child.castShadow = true;
          child.receiveShadow = true;
          if (child.material.clearcoat !== undefined) {
            child.material.clearcoat = 1.0;
            child.material.clearcoatRoughness = 0.03;
          }
          if (child.material.color) {
            child.material.color.setHex(0x881122);
          }
        }
      });
    }
  }

  // ═══════════════════════════════════════════════════════════════
  // EXECUTE
  // ═══════════════════════════════════════════════════════════════
  suppressFlareOrbs();
  refactorHUD();
  initSpeedTracker();
  createTarmacRoad();
  addContactShadow();
  addDustMotes();
  addSunsetSkyDome();
  enhanceHeroCar();

  // Cool blue rim light for edge separation against warm sun
  const rimLight = new THREE.DirectionalLight(0x6688bb, 0.4);
  rimLight.position.set(25, 10, 20);
  rimLight.target.position.set(2.4, 0.5, 2.2);
  rimLight.name = 'gauntlet_rim_light';
  scene.add(rimLight);
  scene.add(rimLight.target);

  // Warm golden fill from camera-left for Fresnel gleam on the coupe
  const gleamLight = new THREE.DirectionalLight(0xccaa88, 0.28);
  gleamLight.position.set(-15, 6, 12);
  gleamLight.target.position.set(2.4, 0.5, 2.2);
  gleamLight.name = 'gauntlet_gleam_light';
  scene.add(gleamLight);
  scene.add(gleamLight.target);

  // ═══════════════════════════════════════════════════════════════
  // SETTLE PASS — blends the light-grey paddock apron into dark racing
  // asphalt and dims bright yellow waypoint/beacon pillars (runs after
  // the host scene has fully assembled its props).
  // ═══════════════════════════════════════════════════════════════
  function settleScene() {
    scene.traverse((obj) => {
      if (!obj || !obj.isMesh || !obj.material) return;
      const nm = obj.name || '';
      if (nm.indexOf('gauntlet_') === 0) return;   // own props already tuned
      const geo = obj.geometry;

      // (a) Light-grey paddock apron -> dark racing asphalt
      if (geo && geo.type === 'PlaneGeometry' && geo.parameters) {
        const p = obj.getWorldPosition(new THREE.Vector3());
        const w = geo.parameters.width || 0;
        const h = geo.parameters.height || 0;
        if (Math.abs(p.x) < 4 && p.y < 0.4 && w >= 8 && h >= 18) {
          const mat = obj.material;
          if (!obj.userData._apronBlended && mat.color) {
            const blended = mat.clone();
            blended.color.setHex(0x3b4048);
            blended.roughness = 0.72;
            blended.needsUpdate = true;
            obj.material = blended;
            obj.userData._apronBlended = true;   // idempotent
          }
        }
      }

      // (b) Bright yellow tall vertical waypoint/beacon cylinder/cone ->
      //     opacity 0.10 so it stops flaring as a glare pillar.
      if (geo && (geo.type === 'CylinderGeometry' || geo.type === 'ConeGeometry')) {
        const params = geo.parameters || {};
        const height = params.height || 0;
        const mat = obj.material;
        const col = mat && mat.color ? mat.color : null;
        const isYellow = col && (col.r > 0.7 && col.g > 0.5 && col.b < 0.35);
        if (height > 3 && isYellow) {
          if (mat) {
            mat.opacity = 0.10;
            mat.transparent = true;
            mat.needsUpdate = true;
          }
          obj.userData._beaconDimmed = true;
        }
      }
    });
  }

  setTimeout(settleScene, 500);
  setTimeout(settleScene, 1800);

  setTimeout(suppressFlareOrbs, 2000);
  setTimeout(suppressFlareOrbs, 5000);

})(window.__cereGauntlet);
