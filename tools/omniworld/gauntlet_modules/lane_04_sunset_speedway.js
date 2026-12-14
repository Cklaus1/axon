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
    renderer.toneMappingExposure = 0.68;  // Lifted from 0.50 for crisp sunset gleam
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  }

  scene.fog = new THREE.FogExp2(0x1a0e08, 0.005);
  scene.background = new THREE.Color(0x0a0408);

  if (sunLight) {
    sunLight.color.setHex(0xcc6630);   // Burnt orange directional
    sunLight.intensity = 1.6;
    sunLight.position.set(-50, 20, -80);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 1;
    sunLight.shadow.camera.far = 250;
    sunLight.shadow.bias = -0.0008;
  }

  // CRITICAL: COOL BLUE hemisphere (not warm brown 0x331100)
  if (hemiLight) {
    hemiLight.color.setHex(0x4466aa);        // Cool steel-blue sky
    hemiLight.groundColor.setHex(0x0a0604);  // Near-black ground
    hemiLight.intensity = 0.40;
  }

  // ═══════════════════════════════════════════════════════════════
  // 2. FLARE SUPPRESSION — Kill ALL warm sources
  // ═══════════════════════════════════════════════════════════════
  function suppressFlareOrbs() {
    const toRemove = [];
    scene.traverse((obj) => {
      if (!obj) return;
      if (obj.isSprite && obj.material) {
        toRemove.push(obj);
        return;
      }
      if (obj.isPoints && obj.material && obj.material.color) {
        const c = obj.material.color;
        if (c.r > 0.5 && c.g > 0.3) {
          toRemove.push(obj);
        }
      }
      if (obj.isMesh && obj.material && obj.material.emissive) {
        const em = obj.material.emissive;
        if (em.r > 0.4 && em.g > 0.2 && em.b < 0.3) {
          obj.material.emissive.setHex(0x000000);
          obj.material.emissiveIntensity = 0;
        }
      }
    });
    toRemove.forEach(o => { if (o.parent) o.parent.remove(o); });
  }

  // ═══════════════════════════════════════════════════════════════
  // 3. HUD — Sleek Forza/GT7 bottom-left speedometer with live dynamic speed
  // ═══════════════════════════════════════════════════════════════
  function refactorHUD() {
    if (typeof document === 'undefined') return;
    const style = document.createElement('style');
    style.id = 'gauntlet_spd_hud_style';
    style.textContent = `
      .hp-bar, .health-bar, [class*="hp-bar"], [class*="health"],
      .mana-bar, [class*="mana"], [class*="status-bar"],
      .skill-icon, [class*="skill"], [class*="ability"],
      .action-btn, [class*="action-button"],
      [class*="hp-text"], [class*="mud"], [class*="stat-text"] {
        display: none !important;
      }
      #gauntlet_spd_hud {
        position: fixed; bottom: 24px; left: 24px;
        display: flex; align-items: baseline; gap: 4px;
        background: rgba(6, 6, 10, 0.82);
        border: 1px solid rgba(140, 100, 50, 0.25);
        border-radius: 12px; padding: 6px 14px;
        z-index: 9999; pointer-events: none;
        font-family: 'Segoe UI', system-ui, sans-serif;
        backdrop-filter: blur(8px);
        box-shadow: 0 2px 12px rgba(0,0,0,0.6);
      }
      #gauntlet_spd_num {
        font-size: 28px; font-weight: 700;
        color: rgba(255, 220, 160, 0.95);
        letter-spacing: -1px;
        min-width: 52px; text-align: right;
      }
      #gauntlet_spd_unit {
        font-size: 10px; font-weight: 400;
        color: rgba(180, 150, 100, 0.7);
        text-transform: uppercase;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
    const hud = document.createElement('div');
    hud.id = 'gauntlet_spd_hud';
    hud.innerHTML = '<span id="gauntlet_spd_num">0</span><span id="gauntlet_spd_unit">km/h</span>';
    document.body.appendChild(hud);
  }

  // ─── Live speed tracker via registerTick ───
  function initSpeedTracker() {
    if (typeof document === 'undefined') return;
    const spdEl = document.getElementById('gauntlet_spd_num');
    if (!spdEl) return;
    let lastPos = null;
    let smoothedSpeed = 0;
    registerTick((dt) => {
      const car = G.starterCar;
      const pos = car ? (car.obj3d && car.obj3d.position ? car.obj3d.position : car.position) : null;
      if (!pos) {
        lastPos = null;
        smoothedSpeed = 0;
        spdEl.textContent = '0';
        return;
      }
      const safeDt = (typeof dt === 'number' && dt > 1e-4 && dt < 0.5) ? dt : 0.016;
      if (lastPos) {
        const dx = pos.x - lastPos.x;
        const dy = pos.y - lastPos.y;
        const dz = pos.z - lastPos.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        const rawKmh = Math.min(380, (dist / safeDt) * 3.6);
        smoothedSpeed += (rawKmh - smoothedSpeed) * 0.14;
        if (smoothedSpeed < 0.5) smoothedSpeed = 0;
      }
      lastPos = { x: pos.x, y: pos.y, z: pos.z };
      spdEl.textContent = String(Math.round(smoothedSpeed));
    });
  }

  // ═══════════════════════════════════════════════════════════════
  // 4. PBR ROAD — Normal map + roughness + 3D curbs
  // ═══════════════════════════════════════════════════════════════
  function createTarmacRoad() {
    const roadGeo = new THREE.PlaneGeometry(14, 300, 1, 60);
    const roadMat = new THREE.MeshStandardMaterial({
      color: 0x101014, roughness: 0.6, metalness: 0.04,
      name: 'gauntlet_tarmac_surface'
    });

    if (typeof document !== 'undefined') {
      const nCanvas = document.createElement('canvas');
      nCanvas.width = 256; nCanvas.height = 256;
      const nCtx = nCanvas.getContext('2d');
      const nData = nCtx.createImageData(256, 256);
      for (let i = 0; i < nData.data.length; i += 4) {
        nData.data[i]     = 128 + (Math.random() - 0.5) * 24;
        nData.data[i + 1] = 128 + (Math.random() - 0.5) * 24;
        nData.data[i + 2] = 255;
        nData.data[i + 3] = 255;
      }
      nCtx.putImageData(nData, 0, 0);
      const normalTex = new THREE.CanvasTexture(nCanvas);
      normalTex.wrapS = normalTex.wrapT = THREE.RepeatWrapping;
      normalTex.repeat.set(10, 50);
      roadMat.normalMap = normalTex;
      roadMat.normalScale = new THREE.Vector2(0.25, 0.25);

      const rCanvas = document.createElement('canvas');
      rCanvas.width = 128; rCanvas.height = 128;
      const rCtx = rCanvas.getContext('2d');
      const rData = rCtx.createImageData(128, 128);
      for (let i = 0; i < rData.data.length; i += 4) {
        const v = 100 + Math.floor(Math.random() * 80);
        rData.data[i] = rData.data[i+1] = rData.data[i+2] = v;
        rData.data[i+3] = 255;
      }
      rCtx.putImageData(rData, 0, 0);
      const roughTex = new THREE.CanvasTexture(rCanvas);
      roughTex.wrapS = roughTex.wrapT = THREE.RepeatWrapping;
      roughTex.repeat.set(8, 40);
      roadMat.roughnessMap = roughTex;
    }

    const road = new THREE.Mesh(roadGeo, roadMat);
    road.rotation.x = -Math.PI / 2;
    road.position.set(0, 0.02, -80);
    road.receiveShadow = true;
    road.name = 'gauntlet_tarmac_road';
    scene.add(road);

    // Batched lane dashes: 28 individual meshes -> 1 InstancedMesh
    const dashGeo = new THREE.PlaneGeometry(0.25, 3.5);
    const dashMat = new THREE.MeshStandardMaterial({
      color: 0xdddddd, roughness: 0.7, metalness: 0.0,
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

    // Batched curbs: 224 individual meshes -> 1 InstancedMesh with setColorAt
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
      // Left curb
      curbDummy.position.set(-7.2, 0.04, z);
      curbDummy.rotation.set(0, 0, 0);
      curbDummy.updateMatrix();
      curbInst.setMatrixAt(curbIdx, curbDummy.matrix);
      curbInst.setColorAt(curbIdx, new THREE.Color(curbColor));
      curbIdx++;
      // Right curb
      curbDummy.position.set(7.2, 0.04, z);
      curbDummy.updateMatrix();
      curbInst.setMatrixAt(curbIdx, curbDummy.matrix);
      curbInst.setColorAt(curbIdx, new THREE.Color(curbColor));
      curbIdx++;
    }
    curbInst.instanceMatrix.needsUpdate = true;
    if (curbInst.instanceColor) curbInst.instanceColor.needsUpdate = true;
    scene.add(curbInst);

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

  function addContactShadow() {
    const shadowGeo = new THREE.CircleGeometry(2.0, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x000000, transparent: true, opacity: 0.4,
      depthWrite: false, name: 'gauntlet_contact_shadow'
    });
    const shadow = new THREE.Mesh(shadowGeo, shadowMat);
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.set(0, 0.015, 3.2);
    shadow.name = 'gauntlet_contact_shadow_disc';
    scene.add(shadow);
  }

  // ═══════════════════════════════════════════════════════════════
  // 5. DUST MOTES — Cool neutral grey (NOT warm)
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
    const mat = new THREE.PointsMaterial({
      color: 0x999aa0,   // Cool neutral grey
      size: 0.05, transparent: true, opacity: 0.12,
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
  // 6. SKY DOME — Cool zenith
  // ═══════════════════════════════════════════════════════════════
  function addSunsetSkyDome() {
    const skyGeo = new THREE.SphereGeometry(400, 32, 24);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      name: 'gauntlet_sky_dome_mat',
      uniforms: {
        uTopColor: { value: new THREE.Color(0x060218) },
        uMidColor: { value: new THREE.Color(0x3d1a06) },
        uBotColor: { value: new THREE.Color(0x8b6914) }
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
          if (h > 0.0) {
            col = mix(uMidColor, uTopColor, pow(h, 0.5));
          } else {
            col = mix(uMidColor, uBotColor, pow(-h, 0.7));
          }
          gl_FragColor = vec4(col, 1.0);
        }
      `
    });
    const sky = new THREE.Mesh(skyGeo, skyMat);
    sky.name = 'gauntlet_sky_dome';
    scene.add(sky);
  }

  // ═══════════════════════════════════════════════════════════════
  // 7. HERO CAR — Use starterCar only (no duplicate GLB load)
  // ═══════════════════════════════════════════════════════════════
  function enhanceHeroCar() {
    // Call enhanceStarterCar immediately
    enhanceStarterCar();
    // Retry after 1200ms in case starterCar finishes mounting async
    setTimeout(enhanceStarterCar, 1200);
  }

  function enhanceStarterCar() {
    const car = G.starterCar;
    const obj = car ? (car.obj3d || car) : null;
    if (!obj || !obj.position) return;
    // Position starterCar prominently to frame the arrival vista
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

  // Cool blue rim light
  const rimLight = new THREE.DirectionalLight(0x6688bb, 0.4);
  rimLight.position.set(25, 10, 20);
  rimLight.target.position.set(0, 0.5, 3.2);
  rimLight.name = 'gauntlet_rim_light';
  scene.add(rimLight);
  scene.add(rimLight.target);

  setTimeout(suppressFlareOrbs, 2000);
  setTimeout(suppressFlareOrbs, 5000);

})(window.__cereGauntlet);
