// CereWorld 1000x Gauntlet Module: lane_06_hud_taste_arena (target: taste_arena)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;
const THREE = G.THREE;
if (!THREE) return;

(function() {
  const world = G.worldId;

  // ─────────────────────────────────────────────────────────────────
  // 1. MINIMAL DIEGETIC HUD CLEANSE — KEEP THE WORLD READABLE
  //    Do not blanket-hide broad HUD roots: that can blank useful feedback.
  //    Instead, remove known fantasy clutter selectors and use compact,
  //    low-footprint components per world. taste_arena gets a near-zero
  //    vertical occlusion pill parked at the lower safe edge.
  // ─────────────────────────────────────────────────────────────────
  const hudCleanStyle = document.createElement('style');
  hudCleanStyle.id = 'gauntlet-aaa-hud-cleanse-r06';
  hudCleanStyle.textContent = `
    :root {
      --gauntlet-ink: rgba(6, 8, 12, 0.74);
      --gauntlet-edge: rgba(255, 255, 255, 0.16);
      --gauntlet-soft-edge: rgba(255, 255, 255, 0.09);
      --gauntlet-text: rgba(246, 249, 255, 0.96);
      --gauntlet-muted: rgba(226, 235, 255, 0.62);
      --gauntlet-cyan: #63f6ff;
      --gauntlet-magenta: #ff4fd8;
      --gauntlet-jade: #8fffc3;
      --gauntlet-gold: #ffd36a;
    }

    html, body { background: transparent; }
    canvas { display: block !important; z-index: 0 !important; }

    /* Remove concrete fantasy/combat clutter without hiding all HUD roots. */
    #gameHudPill,
    #desktopSkillOrbs,
    .enemy-hpbar,
    .enemy-healthbar,
    .health-bar,
    .gold-counter,
    .coin-counter,
    .currency-counter,
    .sword-icon,
    .sword-indicator,
    .weapon-indicator,
    .inventory-hotbar,
    .skill-orb,
    .mana-orb,
    .stamina-orb,
    [data-gauntlet-clutter='fantasy'],
    [data-gauntlet-clutter='combat'] {
      display: none !important;
      visibility: hidden !important;
      opacity: 0 !important;
      pointer-events: none !important;
    }

    .gauntlet-modal,
    .ui-panel-large,
    .cere-world-modal,
    .cere-world-overlay {
      background: transparent !important;
      border: 0 !important;
      box-shadow: none !important;
      backdrop-filter: none !important;
    }

    .gauntlet-racing-mode .gauntlet-hide-in-race,
    .gauntlet-racing-mode [data-gauntlet-clutter='fantasy'],
    .gauntlet-racing-mode [data-gauntlet-clutter='combat'] {
      display: none !important;
      visibility: hidden !important;
      opacity: 0 !important;
      pointer-events: none !important;
    }

    /* taste_arena: tiny lower-edge pill. At rest the visual footprint is ~0.4% */
    .gauntlet-taste-toggle-pill {
      position: fixed;
      left: 50%;
      bottom: max(8px, env(safe-area-inset-bottom));
      transform: translateX(-50%);
      width: min(340px, calc(100vw - 32px));
      height: 34px;
      display: grid;
      grid-template-columns: 10px 1fr auto;
      align-items: center;
      gap: 10px;
      padding: 0 14px;
      border: 1px solid rgba(255,255,255,0.13);
      border-radius: 999px;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.12), rgba(255,255,255,0.02)),
        rgba(8, 10, 16, 0.46);
      box-shadow:
        0 10px 34px rgba(0,0,0,0.34),
        inset 0 1px 0 rgba(255,255,255,0.16);
      backdrop-filter: blur(14px) saturate(135%);
      -webkit-backdrop-filter: blur(14px) saturate(135%);
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 10px;
      font-weight: 750;
      letter-spacing: 0.14em;
      line-height: 1;
      text-transform: uppercase;
      white-space: nowrap;
      pointer-events: auto;
      user-select: none;
      z-index: 99999;
      transition: height 180ms ease, width 180ms ease, background 180ms ease, box-shadow 180ms ease;
    }
    .gauntlet-taste-toggle-pill:hover,
    .gauntlet-taste-toggle-pill:focus-visible {
      outline: none;
      width: min(390px, calc(100vw - 32px));
      background:
        linear-gradient(180deg, rgba(255,255,255,0.16), rgba(255,255,255,0.03)),
        rgba(8, 10, 16, 0.62);
      box-shadow:
        0 12px 38px rgba(0,0,0,0.44),
        0 0 0 1px rgba(255,211,106,0.22),
        inset 0 1px 0 rgba(255,255,255,0.18);
    }
    .gauntlet-taste-toggle-pill .pill-indicator {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--gauntlet-gold);
      box-shadow: 0 0 12px rgba(255,211,106,0.85);
    }
    .gauntlet-taste-toggle-pill .pill-text {
      color: var(--gauntlet-text);
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .gauntlet-taste-toggle-pill .pill-status {
      color: var(--gauntlet-muted);
      font-size: 9px;
      font-weight: 650;
      letter-spacing: 0.11em;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }

    /* taste_arena: the host's own bottom toggle button is the ONLY pill —
       style it in place instead of creating a duplicate .gauntlet-taste-toggle-pill. */
    #taToggleBtn {
      background: rgba(8,10,16,0.62) !important;
      border: 1px solid rgba(255,211,106,0.28) !important;
      color: #f6f9ff !important;
      bottom: 10px !important;
      left: 50% !important;
      transform: translateX(-50%) !important;
      border-radius: 999px !important;
      font-size: 11px !important;
      letter-spacing: 0.12em !important;
      padding: 7px 18px !important;
      box-shadow: 0 8px 28px rgba(0,0,0,0.42) !important;
      backdrop-filter: blur(12px) !important;
    }

    /* sunset_speedway: clean GT-style telemetry cluster, not fantasy HUD. */
    .gauntlet-race-telemetry-hud {
      position: fixed;
      left: clamp(18px, 3vw, 42px);
      bottom: clamp(18px, 3vw, 38px);
      display: grid;
      grid-template-columns: auto minmax(150px, 190px);
      align-items: end;
      gap: 18px;
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      pointer-events: none;
      text-shadow: 0 2px 8px rgba(0,0,0,0.72);
      z-index: 99998;
    }
    .gauntlet-race-speed-gauge { display: flex; flex-direction: column; align-items: flex-start; }
    .gauntlet-race-speed-num {
      color: rgba(255,255,255,0.98);
      font-size: clamp(42px, 5vw, 64px);
      font-weight: 850;
      line-height: 0.86;
      font-style: italic;
      letter-spacing: -0.055em;
      font-variant-numeric: tabular-nums;
    }
    .gauntlet-race-speed-unit {
      margin-top: 8px;
      color: var(--gauntlet-cyan);
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.24em;
    }
    .gauntlet-race-side { display: flex; flex-direction: column; gap: 8px; padding-bottom: 4px; }
    .gauntlet-race-label {
      color: rgba(226,235,255,0.72);
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.18em;
      line-height: 1;
    }
    .gauntlet-race-thickness-bar {
      width: 100%;
      height: 4px;
      border-radius: 999px;
      overflow: hidden;
      background: rgba(255,255,255,0.14);
      box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
    }
    .gauntlet-race-thickness-fill {
      height: 100%;
      width: var(--gauntlet-grip, 68%);
      border-radius: inherit;
      background: linear-gradient(90deg, var(--gauntlet-cyan), var(--gauntlet-magenta));
      box-shadow: 0 0 12px rgba(99,246,255,0.55);
      transition: width 220ms ease;
    }
    .gauntlet-race-sector {
      color: rgba(255,255,255,0.86);
      font-size: 12px;
      font-weight: 750;
      letter-spacing: 0.08em;
      font-variant-numeric: tabular-nums;
    }

    /* zen_sanctuary / neon_harbor: refined translucent slivers. */
    .gauntlet-minimal-world-hud {
      position: fixed;
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 34px;
      padding: 0 14px;
      border-radius: 999px;
      border: 1px solid var(--gauntlet-soft-edge);
      background:
        linear-gradient(180deg, rgba(255,255,255,0.10), rgba(255,255,255,0.02)),
        rgba(5, 8, 13, 0.38);
      box-shadow: 0 10px 30px rgba(0,0,0,0.26), inset 0 1px 0 rgba(255,255,255,0.12);
      backdrop-filter: blur(12px) saturate(130%);
      -webkit-backdrop-filter: blur(12px) saturate(130%);
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      pointer-events: none;
      z-index: 99998;
    }
    .gauntlet-zen-hud { bottom: max(18px, env(safe-area-inset-bottom)); left: max(18px, env(safe-area-inset-left)); }
    .gauntlet-neon-hud { bottom: max(18px, env(safe-area-inset-bottom)); left: max(18px, env(safe-area-inset-left)); }
    .gauntlet-hud-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--gauntlet-jade);
      box-shadow: 0 0 12px rgba(143,255,195,0.8);
    }
    .gauntlet-neon-hud .gauntlet-hud-dot {
      background: var(--gauntlet-magenta);
      box-shadow: 0 0 12px rgba(255,79,216,0.85);
    }
    .gauntlet-hud-title {
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.16em;
      line-height: 1;
      text-transform: uppercase;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }
    .gauntlet-hud-value {
      color: rgba(255,255,255,0.72);
      font-size: 10px;
      font-weight: 650;
      letter-spacing: 0.08em;
      line-height: 1;
      font-variant-numeric: tabular-nums;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }
    .gauntlet-hud-hairline {
      width: 54px;
      height: 2px;
      border-radius: 999px;
      background: linear-gradient(90deg, rgba(143,255,195,0), rgba(143,255,195,0.9), rgba(143,255,195,0));
      box-shadow: 0 0 10px rgba(143,255,195,0.35);
    }
    .gauntlet-neon-hud .gauntlet-hud-hairline {
      background: linear-gradient(90deg, rgba(255,79,216,0), rgba(255,79,216,0.9), rgba(99,246,255,0.75));
      box-shadow: 0 0 10px rgba(255,79,216,0.38);
    }

    @media (max-width: 760px) {
      .gauntlet-race-telemetry-hud { grid-template-columns: auto; gap: 10px; }
      .gauntlet-race-side { width: 150px; }
      .gauntlet-minimal-world-hud { max-width: calc(100vw - 32px); }
    }
    @media (prefers-reduced-motion: reduce) {
      * { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
    }

    /* HUD diegetic compression: edge dampening, interaction lift, modal strip. */
    .gauntlet-taste-toggle-pill,
    .gauntlet-race-telemetry-hud,
    .gauntlet-minimal-world-hud {
      filter: drop-shadow(0 2px 6px rgba(0,0,0,0.35));
      opacity: 0.85;
      transition: opacity 320ms ease, filter 320ms ease;
    }
    .gauntlet-taste-toggle-pill:hover,
    .gauntlet-taste-toggle-pill:focus-within,
    .gauntlet-race-telemetry-hud:hover,
    .gauntlet-minimal-world-hud:hover {
      opacity: 1;
      filter: drop-shadow(0 2px 8px rgba(0,0,0,0.45));
    }
    .modal-backdrop,
    .modal-overlay,
    [role='dialog'][aria-modal='true']:not(.gauntlet-taste-toggle-pill) {
      background: rgba(0,0,0,0) !important;
      backdrop-filter: none !important;
      box-shadow: none !important;
      pointer-events: none !important;
    }

    /* Kill the bottom-right circular button cluster (dock/FAB group) that
       the critic flagged as heavy blocky silhouettes. Keep it discoverable
       on hover/focus only, so it never reads as a competing HUD element. */
    #cereAaaDock,
    .cere-aaa-dock,
    .gauntlet-dock-cluster,
    [data-gauntlet-cluster='dock'],
    .fab-cluster,
    .quick-actions-cluster {
      opacity: 0 !important;
      visibility: hidden !important;
      pointer-events: none !important;
      transition: opacity 240ms ease, visibility 240ms ease;
    }
    body:hover #cereAaaDock,
    body:focus-within #cereAaaDock,
    body:hover .cere-aaa-dock,
    body:focus-within .cere-aaa-dock,
    body:hover .gauntlet-dock-cluster,
    body:focus-within .gauntlet-dock-cluster {
      opacity: 0.55 !important;
      visibility: visible !important;
      pointer-events: auto !important;
    }
  `;
  document.head.appendChild(hudCleanStyle);

  const FANTASY_CLUTTER_SELECTOR = [
    '#gameHudPill', '#desktopSkillOrbs', '.enemy-hpbar', '.enemy-healthbar',
    '.health-bar', '.gold-counter', '.coin-counter', '.currency-counter',
    '.sword-icon', '.sword-indicator', '.weapon-indicator', '.inventory-hotbar',
    '.skill-orb', '.mana-orb', '.stamina-orb',
    '[data-gauntlet-clutter="fantasy"]', '[data-gauntlet-clutter="combat"]'
  ].join(',');

  const sweepDOM = () => {
    document.querySelectorAll(FANTASY_CLUTTER_SELECTOR).forEach((el) => {
      el.style.display = 'none';
      el.style.opacity = '0';
      el.style.pointerEvents = 'none';
    });
  };
  sweepDOM();
  setTimeout(sweepDOM, 100);
  setTimeout(sweepDOM, 500);
  window.setTimeout(sweepDOM, 1500);

  // ─────────────────────────────────────────────────────────────────
  // 2. WORLD-SPECIFIC HUD & CRAFT TOUCH-UPS
  // ─────────────────────────────────────────────────────────────────
  const addHud = (className, html, title) => {
    const el = document.createElement('div');
    el.className = className;
    el.setAttribute('aria-label', title);
    el.innerHTML = html;
    document.body.appendChild(el);
    return el;
  };

  if (world === 'taste_arena') {
    // Suppress the bottom-right circular button cluster (critic-flagged).
    document.querySelectorAll('#cereAaaDock, .cere-aaa-dock, .gauntlet-dock-cluster, .fab-cluster, .quick-actions-cluster').forEach((el) => {
      el.style.opacity = '0';
      el.style.visibility = 'hidden';
      el.style.pointerEvents = 'none';
    });

    // Avoid duplicate toggle pill: NEVER create a duplicate
    // .gauntlet-taste-toggle-pill when the host already provides
    // #taToggleBtn — style it in place via the #taToggleBtn CSS rule above,
    // and strip any duplicate pills that appear (polling as the host DOM
    // settles).
    const dedupeTogglePill = () => {
      const toggleBtn = document.getElementById('taToggleBtn');
      if (!toggleBtn) return;   // #taToggleBtn exists -> strip duplicates
      document.querySelectorAll('.gauntlet-taste-toggle-pill').forEach((el) => {
        if (el !== toggleBtn) el.remove();
      });
    };
    dedupeTogglePill();
    window.setTimeout(dedupeTogglePill, 300);
    window.setTimeout(dedupeTogglePill, 1000);
    window.setTimeout(dedupeTogglePill, 2000);
    // Hide the CereWorld AAA dock so the top bar stays clean on taste_arena.
    const aaDock = document.getElementById('cereAaaDock');
    if (aaDock) {
      aaDock.style.display = 'none';
      aaDock.style.visibility = 'hidden';
      aaDock.style.opacity = '0';
      aaDock.style.pointerEvents = 'none';
    }
  }

  if (world === 'sunset_speedway') {
    document.body.classList.add('gauntlet-racing-mode');
    // Live dynamic speedometer HUD is owned by lane_04_sunset_speedway (#gauntlet_spd_hud)
  }

  if (world === 'zen_sanctuary') {
    addHud(
      'gauntlet-minimal-world-hud gauntlet-zen-hud',
      `
        <div class="gauntlet-hud-dot"></div>
        <div class="gauntlet-hud-title">Sanctuary</div>
        <div class="gauntlet-hud-hairline"></div>
        <div class="gauntlet-hud-value">Focus 96</div>
      `,
      'Zen Sanctuary minimal HUD'
    );
  }

  if (world === 'neon_harbor') {
    addHud(
      'gauntlet-minimal-world-hud gauntlet-neon-hud',
      `
        <div class="gauntlet-hud-dot"></div>
        <div class="gauntlet-hud-title">Neon Harbor</div>
        <div class="gauntlet-hud-hairline"></div>
        <div class="gauntlet-hud-value">Dock 07</div>
      `,
      'Neon Harbor minimal HUD'
    );
  }

  // ─────────────────────────────────────────────────────────────────
  // 3. ATMOSPHERIC FOG + COOL KEY / WARM FILL LIGHTING (taste_arena ONLY)
  // ─────────────────────────────────────────────────────────────────
  if (world === 'taste_arena') {
    if (G.scene && !G.scene.fog) {
      G.scene.fog = new THREE.FogExp2(0x9a8f7a, 0.015); // warm-grey horizon falloff
      if (G.scene.background && G.scene.background.isColor) {
        G.scene.background.lerp(new THREE.Color(0x9a8f7a), 0.35); // blend sky into fog
      }
    }
    if (G.sunLight) {
      G.sunLight.color.setHex(0xdfe9ff);              // cool key ~6000K, R/B ≈ 0.88
      G.sunLight.intensity = Math.min(3.2, Math.max(2.2, (G.sunLight.intensity || 2.2) * 1.1));
      if (G.sunLight.shadow) {
        const sh = G.sunLight.shadow;
        if (sh.mapSize && sh.mapSize.width < 2048) {
          sh.mapSize.set(2048, 2048);
          if (sh.map) { sh.map.dispose(); sh.map = null; } // force re-render at new res
        }
        sh.bias = -0.00035;
        sh.normalBias = 0.025;
        sh.radius = 4.0;                             // soft structured penumbra
      }
    }
    if (G.hemiLight) {
      G.hemiLight.color.setHex(0xffd9b0);            // warm bounce ~3200K
      if (G.hemiLight.groundColor && G.hemiLight.groundColor.setHex) G.hemiLight.groundColor.setHex(0x8a94a8);
      G.hemiLight.intensity = Math.min(1.5, Math.max(0.9, (G.hemiLight.intensity || 0.8) * 1.25));
    }
    // Warm fill light at 22% of key, no shadows, opposite azimuth.
    if (G.scene && !G.scene.getObjectByName('gauntlet_warm_fill_light')) {
      const fill = new THREE.DirectionalLight(0xffc98a, 0.5); // ~3200K warm fill
      fill.name = 'gauntlet_warm_fill_light';        // utility keyword in name
      fill.position.set(-60, 34, -48);
      fill.castShadow = false;
      G.scene.add(fill);
    }
    if (G.renderer) {
      G.renderer.shadowMap.enabled = true;
      G.renderer.shadowMap.type = THREE.PCFSoftShadowMap; // hybrid soft shadows
      G.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      G.renderer.toneMappingExposure = 1.12;         // lift toward ref luminance 164
    }
  }

  // ─────────────────────────────────────────────────────────────────
  // 4. GALLERY-GRADE WARM RIM SPOT — OBSIDIAN SHOWCASE PEDESTAL
  //    taste_arena only. Locates the central showcase pedestal and
  //    lights it with a warm rim spotlight + cool counter-fill, plus
  //    a soft contact-shadow disc (utility keyword in name).
  // ─────────────────────────────────────────────────────────────────
  if (world === 'taste_arena') {
    const findPedestal = () => {
      let best = null;
      let bestScore = -1;
      G.scene.traverse((node) => {
        if (!node.isMesh) return;
        const n = (node.name || '').toLowerCase();
        if (/pedestal|showcase|plinth|podium|altar|display/.test(n)) {
          const wp = node.getWorldPosition(new THREE.Vector3());
          const score = 1000 - wp.length(); // prefer named, near-origin pedestals
          if (score > bestScore) { bestScore = score; best = node; }
        }
      });
      return best;
    };

    const addGalleryLights = (target) => {
      if (G.scene.getObjectByName('gauntlet_gallery_rim_spot')) return;
      const box = new THREE.Box3().setFromObject(target);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const height = Math.max(size.y, 1.5);

      // Warm rim spot from behind-above: gallery rim separation.
      const rim = new THREE.SpotLight(0xffc27a, 90, 0, Math.PI / 7, 0.45, 1.6);
      rim.name = 'gauntlet_gallery_rim_spot';
      rim.position.set(center.x - height * 1.6, center.y + height * 2.2, center.z - height * 1.6);
      rim.target = target;
      rim.castShadow = true;
      rim.shadow.mapSize.set(1024, 1024);
      rim.shadow.bias = -0.0003;
      G.scene.add(rim);

      // Cool counter-fill keeps the rim from muddying.
      const fill = new THREE.SpotLight(0x9fc8ff, 35, 0, Math.PI / 6, 0.6, 1.8);
      fill.name = 'gauntlet_gallery_cool_fill';
      fill.position.set(center.x + height * 1.8, center.y + height * 1.4, center.z + height * 1.2);
      fill.target = target;
      fill.castShadow = false;
      G.scene.add(fill);

      // Soft AO contact shadow disc under the pedestal (utility keyword).
      if (THREE.CircleGeometry) {
        const discGeo = new THREE.CircleGeometry(Math.max(size.x, size.z) * 0.85, 48);
        const discMat = new THREE.MeshBasicMaterial({
          color: 0x000000,
          transparent: true,
          opacity: 0.26,
          depthWrite: false,
        });
        const disc = new THREE.Mesh(discGeo, discMat);
        disc.name = 'gauntlet_contact_shadow';
        disc.rotation.x = -Math.PI / 2;
        disc.position.set(center.x, box.min.y + 0.02, center.z);
        disc.renderOrder = 1;
        G.scene.add(disc);
      }
    };

    const tryGallery = () => {
      const pedestal = findPedestal();
      if (pedestal) addGalleryLights(pedestal);
    };
    tryGallery();
    window.setTimeout(tryGallery, 600);
    window.setTimeout(tryGallery, 1800);
    window.setTimeout(tryGallery, 3200);
  }

  // ─────────────────────────────────────────────────────────────────
  // 4b. OBSIDIAN SHOWCASE PLINTH — taste_arena only.
  //     The flat grey circular showcase platform gets a procedural
  //     dark obsidian-marble + concentric brushed-gold inlay texture
  //     so the centerpiece reads as architecture, not grey clay.
  // ─────────────────────────────────────────────────────────────────
  if (world === 'taste_arena') {
    const makeObsidianMarbleTexture = () => {
      const cv = document.createElement('canvas');
      cv.width = 512; cv.height = 512;
      const ctx = cv.getContext('2d');
      // Dark obsidian base with a subtle radial vignette
      const grad = ctx.createRadialGradient(256, 256, 40, 256, 256, 360);
      grad.addColorStop(0, '#101318');
      grad.addColorStop(0.75, '#0a0c10');
      grad.addColorStop(1, '#06070a');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 512, 512);
      // Veining: faint cool-grey marble streaks
      ctx.strokeStyle = 'rgba(120, 132, 150, 0.10)';
      for (let i = 0; i < 26; i++) {
        ctx.beginPath();
        let x = Math.random() * 512;
        let y = Math.random() * 512;
        ctx.moveTo(x, y);
        for (let j = 0; j < 5; j++) {
          x += (Math.random() - 0.5) * 140;
          y += (Math.random() - 0.5) * 140;
          ctx.lineTo(x, y);
        }
        ctx.lineWidth = 0.6 + Math.random() * 1.4;
        ctx.stroke();
      }
      // Concentric brushed-gold architectural inlay rings
      for (let r = 60; r <= 240; r += 45) {
        ctx.beginPath();
        ctx.arc(256, 256, r, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(214, 178, 94, 0.34)';
        ctx.lineWidth = r % 90 === 60 % 90 ? 2.2 : 1.1;
        ctx.stroke();
        // brushed micro-streaks along each ring
        ctx.strokeStyle = 'rgba(255, 211, 106, 0.10)';
        ctx.lineWidth = 0.5;
        for (let k = 0; k < 60; k++) {
          const a = (k / 60) * Math.PI * 2;
          const a2 = a + 0.02;
          ctx.beginPath();
          ctx.arc(256, 256, r, a, a2);
          ctx.stroke();
        }
      }
      const tex = new THREE.CanvasTexture(cv);
      tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.anisotropy = 4;
      return tex;
    };

    const applyObsidianPlinth = () => {
      const pos = new THREE.Vector3();
      G.scene.traverse((obj) => {
        if (!obj || !obj.isMesh || !obj.geometry || !obj.material) return;
        const nm = obj.name || '';
        if (nm.indexOf('gauntlet_sky') === 0) return;
        const geo = obj.geometry;
        const params = geo.parameters || {};
        const radius = params.radius !== undefined ? params.radius
          : (params.radiusTop !== undefined ? params.radiusTop : 0);
        if (radius < 5) return;
        if (geo.type !== 'CylinderGeometry' && geo.type !== 'CircleGeometry') return;
        obj.getWorldPosition(pos);
        if (pos.y >= 1.5) return;
        if (obj.userData._obsidianPlinth) return;   // idempotent
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        const polished = mats.map((m) => {
          if (!m || !m.isMeshStandardMaterial) return m;
          const m2 = m.clone();
          m2.map = makeObsidianMarbleTexture();
          m2.roughness = 0.28;
          m2.metalness = 0.42;
          m2.envMapIntensity = 1.8;
          m2.needsUpdate = true;
          return m2;
        });
        obj.material = Array.isArray(obj.material) ? polished : polished[0];
        obj.userData._obsidianPlinth = true;
      });
    };
    applyObsidianPlinth();
    window.setTimeout(applyObsidianPlinth, 500);
    window.setTimeout(applyObsidianPlinth, 1800);
  }

  // ─────────────────────────────────────────────────────────────────
  // 5. PBR CRAFT PASS + DESATURATION
  //    Breaks the "flat unshaded" look with roughness micro-variation,
  //    then desaturates the palette toward the reference's soft 0.28–0.32
  //    band by pulling HSL saturation down on chromatic materials.
  // ─────────────────────────────────────────────────────────────────
  const isOrganic = (name) => /grass|terrain|ground|tree|leaf|foliage|oak|moss|dirt|sand|water/i.test(name || '');
  const isForeground = (node) => {
    const p = node.getWorldPosition(new THREE.Vector3());
    return p.length() < 60 && p.y < 30;
  };

  const polishMaterials = () => {
    if (!G.scene || !G.scene.traverse) return;
    G.scene.traverse((node) => {
      if (!node.isMesh || !node.material) return;
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      mats.forEach((mat) => {
        if (!(mat.isMeshStandardMaterial || mat.isMeshPhysicalMaterial)) return;
        const organic = isOrganic(node.name);
        const fg = isForeground(node);

        if ('roughness' in mat) {
          const jitter = (Math.sin(mat.uuid.charCodeAt(0) * 13.7 + mat.uuid.length) + 1) * 0.5;
          let target = fg ? 0.30 + jitter * 0.15 : 0.45 + jitter * 0.15; // fg 0.30–0.45, bg 0.45–0.60
          if (organic) target += 0.10;
          mat.roughness = Math.min(1, Math.max(0.30, target));
        }
        if ('metalness' in mat && !organic && fg) {
          mat.metalness = Math.min(0.22, Math.max(mat.metalness || 0, 0.12));
        }
        if (mat.emissive && !organic && fg) {
          const sunDir = (G.sunLight && G.sunLight.position) ? G.sunLight.position.clone().normalize() : new THREE.Vector3(0.4, 0.8, 0.3);
          const warm = new THREE.Color(0xffb066);
          const cool = new THREE.Color(0x7ad7ff);
          mat.emissive.copy(sunDir.x > 0 ? warm.clone().lerp(cool, 0.3) : cool.clone().lerp(warm, 0.3));
          mat.emissiveIntensity = 0.035; // 3–4% band
        }
        mat.envMapIntensity = Math.max(mat.envMapIntensity || 0, 1.1);
        mat.shadowSide = THREE.FrontSide;
        mat.needsUpdate = true;
      });
    });
  };

  // Desaturate the palette: pull chromatic materials toward the reference's
  // soft 0.28–0.32 saturation band (one-time, luminance-preserving).
  const desaturatePalette = () => {
    if (!G.scene || !G.scene.traverse) return;
    G.scene.traverse((node) => {
      if (!node.isMesh || !node.material || !node.material.color) return;
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      mats.forEach((mat) => {
        if (!mat.color || (mat.userData && mat.userData.gauntletDesat)) return;
        const hsl = { h: 0, s: 0, l: 0 };
        mat.color.getHSL(hsl);
        if (hsl.s > 0.32) { // only genuinely chromatic surfaces
          mat.color.setHSL(hsl.h, 0.30 + (hsl.s - 0.32) * 0.25, hsl.l);
        }
        if (mat.userData) mat.userData.gauntletDesat = true;
      });
    });
  };

  if (world === 'taste_arena') {
    polishMaterials();
    desaturatePalette();
    window.setTimeout(polishMaterials, 400);
    window.setTimeout(desaturatePalette, 700);
    window.setTimeout(polishMaterials, 1200);
    window.setTimeout(desaturatePalette, 2000);
    window.setTimeout(polishMaterials, 2600);
  }

  // ─────────────────────────────────────────────────────────────────
  // 6. LIVE HUD DEPTH FADE — taste_arena only
  // ─────────────────────────────────────────────────────────────────
  if (world === 'taste_arena' && G.camera) {
    const pill = document.querySelector('.gauntlet-taste-toggle-pill');
    if (pill) {
      let lastPitch = 0;
      G.registerTick(() => {
        const pitch = Math.max(-1, Math.min(1, G.camera.rotation.x / (Math.PI / 2)));
        lastPitch += (pitch - lastPitch) * 0.08;
        const fade = 0.72 + Math.max(0, -lastPitch) * 0.28;
        pill.style.opacity = String(fade.toFixed(3));
      });
    }
  }

  G.registerTick((dt) => {
    if (world === 'sunset_speedway' && G.starterCar && G.starterCar.position) {
      const pulse = (Math.sin((performance.now() || 0) * 0.0015) + 1) * 0.5;
      const fill = document.querySelector('.gauntlet-race-thickness-fill');
      if (fill) fill.style.width = `${Math.round(62 + pulse * 8)}%`;
    }
  });

})();
