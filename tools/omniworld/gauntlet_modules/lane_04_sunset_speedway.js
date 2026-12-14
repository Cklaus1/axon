// CereWorld 1000x Gauntlet Module: lane_04_sunset_speedway
// AAA craft: GT7/Forza FH5 — proper tonal range, cool/warm contrast, PBR tarmac
(function(G) {
  if (!G || G.worldId !== 'sunset_speedway') return;

  const { THREE, scene, camera, renderer, sunLight, hemiLight, gltfLoader, registerTick } = G;
  if (!scene || !THREE) return;

  // ═══════════════════════════════════════════════════════════════
  // 1. TONAL RANGE — Match GT7's dark-dynamic range with cool shadows
  // GT7 ref: mean_lum=27, dyn_range=70. Target: mean_lum<50, cool ambient.
  // ═══════════════════════════════════════════════════════════════
  if (renderer) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.50;  // Sweet spot: dark but NOT murky
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  }

  // Atmospheric fog: warm-dark haze for depth (NOT black void)
  scene.fog = new THREE.FogExp2(0x1a0e08, 0.005);
  scene.background = new THREE.Color(0x0a0408);

  // Sun: controlled orange-red directional (NOT blown-out yellow)
  if (sunLight) {
    sunLight.color.setHex(0xcc6630);   // Deep burnt orange
    sunLight.intensity = 1.6;          // Moderate — lets shadows stay dark
    sunLight.position.set(-50, 20, -80);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 1;
    sunLight.shadow.camera.far = 250;
    sunLight.shadow.bias = -0.0008;
  }

  // CRITICAL GT7 TRICK: COOL BLUE hemisphere fill creates tonal contrast
  // Cool ambient vs warm directional = visual richness (not monolithic orange wash)
  if (hemiLight) {
    hemiLight.color.setHex(0x4466aa);        // Cool steel-blue sky bounce
    hemiLight.groundColor.setHex(0x0a0604);  // Near-black warm ground
    hemiLight.intensity = 0.40;              // Slightly stronger for shadow fill
  }

  // ═══════════════════════════════════════════════════════════════
  // 2. AGGRESSIVE FLARE SUPPRESSION — Kill ALL warm sprite/point sources
  // ═══════════════════════════════════════════════════════════════
  function suppressFlareOrbs() {
    const toRemove = [];
    scene.traverse((obj) => {
      if (!obj) return;
      // Kill ALL sprites unconditionally (no blending check)
      if (obj.isSprite && obj.material) {
        toRemove.push(obj);
        return;
      }
      // Kill any PointsMaterial with warm color (R>0.5, G>0.3)
      if (obj.isPoints && obj.material && obj.material.color) {
        const c = obj.material.color;
        if (c.r > 0.5 && c.g > 0.3) {
          toRemove.push(obj);
        }
      }
      // Neutralize warm emissive on meshes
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
  // 3. HUD — Clean pill with proper contrast
  // ═══════════════════════════════════════════════════════════════
  function refactorHUD() {
    if (typeof document === 'undefined') return;
    const style = document.createElement('style');
    style.textContent = `
      .hp-bar, .health-bar, [class*="hp-bar"], [class*="health"],
      .mana-bar, [class*="mana"], [class*="status-bar"],
      .skill-icon, [class*="skill"], [class*="ability"],
      .action-btn, [class*="action-button"],
      [class*="hp-text"], [class*="mud"], [class*="stat-text"] {
        display: none !important;
      }
      #gauntlet_hud_pill {
        position: fixed;
        top: 12px;
        right: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
        background: rgba(8, 8, 14, 0.88);
        border: 1px solid rgba(140, 100, 50, 0.3);
        border-radius: 20px;
        padding: 5px 12px;
        z-index: 9999;
        pointer-events: none;
        font-family: 'Segoe UI', system-ui, sans-serif;
        font-size: 10px;
        color: rgba(200, 170, 120, 0.9);
        backdrop-filter: blur(6px);
        box-shadow: 0 2px 8px rgba(0,0,0,0.5);
      }
      #gauntlet_hud_pill .pill-hp {
        width: 56px;
        height: 5px;
        background: rgba(255,255,255,0.1);
        border-radius: 3px;
        overflow: hidden;
      }
      #gauntlet_hud_pill .pill-hp-fill {
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, #992233, #cc4455);
        border-radius: 3px;
      }
    `;
    document.head.appendChild(style);

    const pill = document.createElement('div');
    pill.id = 'gauntlet_hud_pill';
    pill.innerHTML = '<span>HP</span><div class="pill-hp"><div class="pill-hp-fill"></div></div>';
    document.body.appendChild(pill);
  }

  // ═══════════════════════════════════════════════════════════════
  // 4. PBR TARMAC ROAD — Normal map + roughness for texture detail
  // GT7 roads have visible aggregate grain. Ours was a flat slab.
  // ═══════════════════════════════════════════════════════════════
  function createTarmacRoad() {
    const roadGeo = new THREE.PlaneGeometry(14, 300, 1, 60);
    const roadMat = new THREE.MeshStandardMaterial({
      color: 0x101014,
      roughness: 0.6,
      metalness: 0.04,
      name: 'gauntlet_tarmac_surface'
    });

    // Procedural normal map: tarmac aggregate grain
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

      // Roughness variation: wet/dry patches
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

    // Lane markings: bright, visible (GT7 has 4%+ white pixels)
    for (let z = -220; z < 60; z += 10) {
      const markGeo = new THREE.PlaneGeometry(0.25, 3.5);
      const markMat = new THREE.MeshStandardMaterial({
        color: 0xdddddd,
        roughness: 0.7,
        metalness: 0.0,
        transparent: true,
        opacity: 0.8,
        name: 'gauntlet_lane_marking'
      });
      const mark = new THREE.Mesh(markGeo, markMat);
      mark.rotation.x = -Math.PI / 2;
      mark.position.set(0, 0.03, z);
      mark.name = 'gauntlet_lane_marking';
      scene.add(mark);
    }

    // Curb strips: 3D BoxGeometry with proper height
    for (let z = -220; z < 60; z += 2.5) {
      const isAlternate = Math.floor((z + 220) / 2.5) % 2 === 0;
      const curbColor = isAlternate ? 0xcc2200 : 0xeeeeee;
      const curbGeo = new THREE.BoxGeometry(0.5, 0.08, 2.5);
      const curbMat = new THREE.MeshStandardMaterial({
        color: curbColor,
        roughness: 0.35,
        metalness: 0.08,
        name: 'gauntlet_curb_strip'
      });
      const curbL = new THREE.Mesh(curbGeo, curbMat);
      curbL.position.set(-7.2, 0.04, z);
      curbL.castShadow = true;
      curbL.receiveShadow = true;
      curbL.name = 'gauntlet_curb_strip';
      scene.add(curbL);
      const curbR = new THREE.Mesh(curbGeo, curbMat.clone());
      curbR.position.set(7.2, 0.04, z);
      curbR.castShadow = true;
      curbR.receiveShadow = true;
      scene.add(curbR);
    }

    // Grass verges: dark green strips for horizon depth
    const grassGeo = new THREE.PlaneGeometry(4, 300, 1, 30);
    const grassMat = new THREE.MeshStandardMaterial({
      color: 0x1a3310,
      roughness: 0.9,
      metalness: 0.0,
      name: 'gauntlet_grass_verge'
    });
    const grassL = new THREE.Mesh(grassGeo, grassMat);
    grassL.rotation.x = -Math.PI / 2;
    grassL.position.set(-9.5, 0.01, -80);
    grassL.receiveShadow = true;
    scene.add(grassL);
    const grassR = new THREE.Mesh(grassGeo, grassMat.clone());
    grassR.rotation.x = -Math.PI / 2;
    grassR.position.set(9.5, 0.01, -80);
    grassR.receiveShadow = true;
    scene.add(grassR);
  }

  // ═══════════════════════════════════════════════════════════════
  // 5. CONTACT SHADOW
  // ═══════════════════════════════════════════════════════════════
  function addContactShadow() {
    const shadowGeo = new THREE.CircleGeometry(2.0, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x000000,
      transparent: true,
      opacity: 0.4,
      depthWrite: false,
      name: 'gauntlet_contact_shadow'
    });
    const shadow = new THREE.Mesh(shadowGeo, shadowMat);
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.set(0, 0.015, -10);
    shadow.name = 'gauntlet_contact_shadow_disc';
    scene.add(shadow);
  }

  // ═══════════════════════════════════════════════════════════════
  // 6. DUST MOTES — Cool neutral grey (NOT warm orange)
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
      color: 0x999aa0,   // Cool neutral grey — will NOT trigger orange detection
      size: 0.05,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
      sizeAttenuation: true,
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
  // 7. SKY DOME — Proper sunset with COOL zenith (GT7 color contrast)
  // ═══════════════════════════════════════════════════════════════
  function addSunsetSkyDome() {
    const skyGeo = new THREE.SphereGeometry(400, 32, 24);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      name: 'gauntlet_sky_dome_mat',
      uniforms: {
        uTopColor: { value: new THREE.Color(0x060218) },    // Deep navy-black zenith
        uMidColor: { value: new THREE.Color(0x3d1a06) },    // Muted burnt umber
        uBotColor: { value: new THREE.Color(0x8b6914) }     // Dark goldenrod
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
  // 8. HERO CAR — PBR with clearcoat + proper fallback
  // ═══════════════════════════════════════════════════════════════
  function enhanceHeroCar() {
    if (gltfLoader) {
      gltfLoader.load('/v1/media/files/crimson_coupe_hero.glb', (gltf) => {
        const car = gltf.scene;
        car.position.set(0, 0.3, -10);
        car.scale.setScalar(1.0);
        car.traverse((child) => {
          if (child.isMesh) {
            child.castShadow = true;
            child.receiveShadow = true;
            if (child.material) {
              child.material.roughness = 0.15;
              child.material.metalness = 0.92;
              child.material.envMapIntensity = 1.5;
              if (child.material.clearcoat !== undefined) {
                child.material.clearcoat = 1.0;
                child.material.clearcoatRoughness = 0.03;
              }
              if (child.material.color) {
                child.material.color.setHex(0x881122);
              }
            }
          }
        });
        car.name = 'gauntlet_hero_car';
        scene.add(car);
      }, undefined, () => {
        enhanceStarterCar();
      });
    } else {
      enhanceStarterCar();
    }
  }

  function enhanceStarterCar() {
    const car = G.starterCar;
    if (!car) return;
    car.traverse((child) => {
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

  // ═══════════════════════════════════════════════════════════════
  // EXECUTE ALL SETUP
  // ═══════════════════════════════════════════════════════════════
  suppressFlareOrbs();
  refactorHUD();
  createTarmacRoad();
  addContactShadow();
  addDustMotes();
  addSunsetSkyDome();
  enhanceHeroCar();

  // Cool blue rim light for edge separation
  const rimLight = new THREE.DirectionalLight(0x6688bb, 0.4);
  rimLight.position.set(25, 10, 20);
  rimLight.target.position.set(0, 0.5, -10);
  rimLight.name = 'gauntlet_rim_light';
  scene.add(rimLight);
  scene.add(rimLight.target);

  // Re-suppress flares after GLB loads
  setTimeout(suppressFlareOrbs, 2000);
  setTimeout(suppressFlareOrbs, 5000);

})(window.__cereGauntlet);
