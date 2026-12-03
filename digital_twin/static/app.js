/* Monguno digital twin - client.
   Three parts: the SVG chart renderer (data-viz house rules), the WebGL twin
   scene, and the wiring between the twin server and both of them. */
'use strict';

const PALETTE = {
  surface: '#1a1a19',
  grid: '#2c2c2a',
  axis: '#383835',
  textPrimary: '#ffffff',
  textSecondary: '#c3c2b7',
  textMuted: '#898781',
  series1: '#3987e5',
  series2: '#d95926',
  warning: '#fab219',
  serious: '#ec835a',
  critical: '#d03b3b',
  good: '#0ca30c',
};

const $ = (id) => document.getElementById(id);
const SVG_NS = 'http://www.w3.org/2000/svg';

// How many replay ticks pass between forecast refreshes. The projection is a
// 96-step LSTM rollout, so recomputing it at the packet rate is wasted work.
const FORECAST_EVERY_TICKS = 3;

/* ---------------------------------------------------------------- utils -- */
function el(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function fmt(v, digits = 1) {
  return Number(v).toFixed(digits);
}

/* Requests are bounded by a timeout and retried on transport failure. A
   dropped or stalled connection must not wedge the boot sequence: the replay
   would sit with an empty chart and no way forward. HTTP error statuses are
   NOT retried - a 409 from a latched gate is a real answer. */
const API_TIMEOUT_MS = 15000;
const API_RETRIES = 2;

class HttpError extends Error {}

async function api(path, options = {}) {
  const { timeoutMs = API_TIMEOUT_MS, retries = API_RETRIES, ...rest } = options;
  let lastError = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(path, {
        headers: { 'Content-Type': 'application/json' },
        ...rest,
        signal: controller.signal,
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => ({ detail: res.statusText }));
        throw new HttpError(detail.detail || 'request failed');
      }
      return await res.json();
    } catch (err) {
      // An HTTP status error is a deliberate answer from the twin - surface it
      // as-is rather than repeating the request.
      if (err instanceof HttpError) throw err;
      lastError = err;
      if (attempt < retries) await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastError || new Error(`request to ${path} failed`);
}

/* ----------------------------------------------------------- line chart -- */
/* One renderer serves both charts. Series are drawn 2px with a 10% area wash,
   hairline gridlines, an end marker with a 2px surface ring, and a crosshair
   tooltip that reads every series at the hovered x. Text always wears ink
   tokens - never the series colour. */
function renderLineChart(host, opts) {
  const {
    series = [],
    xValues = [],
    xLabels = [],
    yMin, yMax,
    reference = null,
    unit = '',
    height = 250,
    digits = 1,
  } = opts;

  const W = 760;
  const H = height;
  const m = { top: 14, right: 70, bottom: 26, left: 46 };
  const plotW = W - m.left - m.right;
  const plotH = H - m.top - m.bottom;

  // Point count comes from the data; xValues only labels the axis.
  const n = xValues.length || (series.length ? series[0].values.length : 0);
  const sx = (i) => m.left + (n <= 1 ? 0 : (i / (n - 1)) * plotW);
  const sy = (v) => m.top + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  host.innerHTML = '';
  host.style.position = 'relative';

  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' });
  const title = el('title');
  title.textContent = opts.ariaTitle || 'Line chart';
  svg.appendChild(title);

  // -- gridlines (hairline, solid, recessive) --------------------------
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const v = yMin + ((yMax - yMin) * t) / ticks;
    const y = sy(v);
    svg.appendChild(el('line', {
      x1: m.left, x2: m.left + plotW, y1: y, y2: y,
      stroke: PALETTE.grid, 'stroke-width': 1,
    }));
    const label = el('text', {
      x: m.left - 8, y: y + 3.5, 'text-anchor': 'end',
      fill: PALETTE.textMuted, 'font-size': 10.5, 'font-family': 'system-ui, sans-serif',
      style: 'font-variant-numeric: tabular-nums',
    }, fmt(v, 0));
    svg.appendChild(label);
  }

  // -- baseline ---------------------------------------------------------
  svg.appendChild(el('line', {
    x1: m.left, x2: m.left + plotW, y1: m.top + plotH, y2: m.top + plotH,
    stroke: PALETTE.axis, 'stroke-width': 1,
  }));

  // -- reference line (irrigation trigger) -----------------------------
  if (reference !== null) {
    const y = sy(reference.value);
    svg.appendChild(el('line', {
      x1: m.left, x2: m.left + plotW, y1: y, y2: y,
      stroke: PALETTE.serious, 'stroke-width': 1,
    }));
    const lab = el('text', {
      x: m.left + 6, y: y - 6, fill: PALETTE.textSecondary, 'font-size': 10.5,
      'font-family': 'system-ui, sans-serif',
    }, reference.label);
    svg.appendChild(lab);
  }

  // -- x axis labels ----------------------------------------------------
  xLabels.forEach((text, i) => {
    if (!text) return;
    svg.appendChild(el('text', {
      x: sx(i), y: H - 8, 'text-anchor': 'middle',
      fill: PALETTE.textMuted, 'font-size': 10.5, 'font-family': 'system-ui, sans-serif',
      style: 'font-variant-numeric: tabular-nums',
    }, text));
  });

  // -- series -----------------------------------------------------------
  series.forEach((s) => {
    const pts = s.values.map((v, i) => [sx(i), sy(v)]);
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ');

    if (s.area !== false) {
      const areaD = `${d} L${pts[pts.length - 1][0].toFixed(2)},${(m.top + plotH).toFixed(2)} `
        + `L${pts[0][0].toFixed(2)},${(m.top + plotH).toFixed(2)} Z`;
      svg.appendChild(el('path', { d: areaD, fill: s.color, 'fill-opacity': 0.1 }));
    }
    svg.appendChild(el('path', {
      d, fill: 'none', stroke: s.color, 'stroke-width': 2,
      'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    }));

    // end marker with a 2px surface ring
    const last = pts[pts.length - 1];
    svg.appendChild(el('circle', {
      cx: last[0], cy: last[1], r: 4.5, fill: s.color,
      stroke: PALETTE.surface, 'stroke-width': 2,
    }));

    // direct end label - value in ink, identity from the colour key beside it
    const g = el('g');
    g.appendChild(el('line', {
      x1: last[0] + 8, x2: last[0] + 20, y1: last[1], y2: last[1],
      stroke: s.color, 'stroke-width': 2, 'stroke-linecap': 'round',
    }));
    g.appendChild(el('text', {
      x: last[0] + 25, y: last[1] + 3.5, fill: PALETTE.textPrimary,
      'font-size': 11.5, 'font-weight': 600, 'font-family': 'system-ui, sans-serif',
      style: 'font-variant-numeric: tabular-nums',
    }, fmt(s.values[s.values.length - 1], digits)));
    svg.appendChild(g);
  });

  // -- hover layer ------------------------------------------------------
  const crosshair = el('line', {
    y1: m.top, y2: m.top + plotH, stroke: PALETTE.textMuted,
    'stroke-width': 1, opacity: 0,
  });
  svg.appendChild(crosshair);
  const hoverDots = series.map((s) => el('circle', {
    r: 4.5, fill: s.color, stroke: PALETTE.surface, 'stroke-width': 2, opacity: 0,
  }));
  hoverDots.forEach((d) => svg.appendChild(d));

  const overlay = el('rect', {
    x: m.left, y: m.top, width: plotW, height: plotH, fill: 'transparent',
  });
  svg.appendChild(overlay);
  host.appendChild(svg);

  const tooltip = document.createElement('div');
  tooltip.className = 'chart-tooltip';
  tooltip.hidden = true;
  host.appendChild(tooltip);

  let activeIndex = -1;
  const setIndex = (i) => {
    if (i < 0 || i >= n) return;
    activeIndex = i;
    const x = sx(i);
    crosshair.setAttribute('x1', x);
    crosshair.setAttribute('x2', x);
    crosshair.setAttribute('opacity', 0.55);
    series.forEach((s, si) => {
      const d = hoverDots[si];
      d.setAttribute('cx', x);
      d.setAttribute('cy', sy(s.values[i]));
      d.setAttribute('opacity', 1);
    });

    tooltip.innerHTML = '';
    const head = document.createElement('div');
    head.className = 'tt-head';
    head.textContent = xLabels[i] || `t+${i}`;
    tooltip.appendChild(head);
    series.forEach((s) => {
      const row = document.createElement('div');
      row.className = 'tt-row';
      const key = document.createElement('span');
      key.className = 'tt-key';
      key.style.background = s.color;
      const val = document.createElement('span');
      val.className = 'tt-value';
      val.textContent = `${fmt(s.values[i], digits)}${unit}`;
      const name = document.createElement('span');
      name.className = 'tt-name';
      name.textContent = s.name;
      row.append(key, val, name);
      tooltip.appendChild(row);
    });
    tooltip.hidden = false;

    const box = host.getBoundingClientRect();
    const px = (x / W) * box.width;
    const left = Math.min(Math.max(px + 14, 8), box.width - 190);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = '8px';
  };

  const clearHover = () => {
    activeIndex = -1;
    crosshair.setAttribute('opacity', 0);
    hoverDots.forEach((d) => d.setAttribute('opacity', 0));
    tooltip.hidden = true;
  };

  const indexFromEvent = (evt) => {
    const box = host.getBoundingClientRect();
    const px = ((evt.clientX - box.left) / box.width) * W;
    const ratio = (px - m.left) / plotW;
    return Math.round(Math.min(Math.max(ratio, 0), 1) * (n - 1));
  };

  overlay.addEventListener('pointermove', (e) => setIndex(indexFromEvent(e)));
  overlay.addEventListener('pointerleave', clearHover);

  host.tabIndex = 0;
  host.setAttribute('role', 'application');
  host.setAttribute('aria-label', opts.ariaTitle || 'Interactive line chart');
  host.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      const start = activeIndex < 0 ? 0 : activeIndex;
      setIndex(Math.min(Math.max(start + (e.key === 'ArrowRight' ? 1 : -1), 0), n - 1));
    } else if (e.key === 'Escape') {
      clearHover();
    }
  });
  host.addEventListener('blur', clearHover);

  return { setIndex, clearHover };
}

/* ------------------------------------------------------------ data table -- */
function buildTable(container, headers, rows) {
  container.innerHTML = '';
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const htr = document.createElement('tr');
  headers.forEach((h) => {
    const th = document.createElement('th');
    th.textContent = h;
    htr.appendChild(th);
  });
  thead.appendChild(htr);
  table.appendChild(thead);

  const tbody = document.createElement('tbody');
  rows.forEach((row) => {
    const tr = document.createElement('tr');
    row.forEach((cell) => {
      const td = document.createElement('td');
      td.textContent = cell;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  container.appendChild(table);
}

/* ===================================================== 3D twin scene ==== */
const TwinScene = (function () {
  let renderer, scene, camera, container;
  let plants = [], drops = [], probeBox, beaconLamp, beaconLight, soilMaterial;
  let irrPipes = [], fertPipes = [], irrGlow = [], fertGlow = [];
  let phase = 0;
  let dirty = true;
  let lastFrame = 0;

  // The scene only changes when telemetry arrives, the camera moves, or an
  // actuator is running. Redrawing it on every animation frame costs a whole
  // core that the twin's own LSTM rollouts need - a starved rollout stretches
  // the what-if from 0.3 s to 3 s - so the scene is drawn on demand, at a
  // capped rate while something is animating and at a slow heartbeat when it
  // is not. The heartbeat keeps the drawing buffer valid for screenshots.
  const ANIMATED_FRAME_MS = 1000 / 30;
  const IDLE_FRAME_MS = 1000 / 5;
  const cam = { radius: 30, theta: Math.PI * 0.22, phi: Math.PI * 0.33,
                target: new THREE.Vector3(0, 1.2, 0) };
  let dragging = false, lastX = 0, lastY = 0;

  const DRY_SOIL = new THREE.Color('#7a5c3f');
  const WET_SOIL = new THREE.Color('#33241a');
  const LEAF_HEALTHY = new THREE.Color('#2f8f42');
  const LEAF_DEFICIENT = new THREE.Color('#b9b14a');
  const LEAF_EXCESS = new THREE.Color('#8b6a2e');
  const LEAF_STRESS = new THREE.Color('#7a5a2e');

  function makeLabel(text, scale = 1) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const font = '600 30px system-ui, sans-serif';
    ctx.font = font;
    const w = Math.ceil(ctx.measureText(text).width) + 28;
    canvas.width = w;
    canvas.height = 46;
    ctx.font = font;
    ctx.fillStyle = 'rgba(16,18,17,0.78)';
    ctx.fillRect(0, 0, w, 46);
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.strokeRect(0.5, 0.5, w - 1, 45);
    ctx.fillStyle = '#d8d7cd';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 14, 24);
    const texture = new THREE.CanvasTexture(canvas);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: texture, transparent: true, depthTest: false,
    }));
    // Height is world-space so a placard stays a placard next to a 1-unit plant;
    // width follows the canvas aspect ratio rather than a fixed multiplier.
    const h = 0.42 * scale;
    sprite.scale.set((w / 46) * h, h, 1);
    return sprite;
  }

  function buildPlants() {
    const rows = 5, perRow = 7;
    const stemGeo = new THREE.CylinderGeometry(0.05, 0.075, 1.0, 6);
    const leafGeo = new THREE.ConeGeometry(0.26, 0.52, 5);
    const fruitGeo = new THREE.SphereGeometry(0.085, 8, 6);
    const stemMat = new THREE.MeshLambertMaterial({ color: '#4a7c3a' });
    const fruitMat = new THREE.MeshLambertMaterial({ color: '#d94f3d' });

    for (let r = 0; r < rows; r++) {
      const z = -6.2 + r * 3.1;
      for (let j = 0; j < perRow; j++) {
        const x = -9.6 + j * 3.2;
        const group = new THREE.Group();
        group.position.set(x, 0, z);

        const stem = new THREE.Mesh(stemGeo, stemMat);
        stem.position.y = 0.5;
        stem.castShadow = true;
        group.add(stem);

        const leafMat = new THREE.MeshLambertMaterial({ color: LEAF_HEALTHY.clone() });
        const leaves = [];
        for (let k = 0; k < 4; k++) {
          const leaf = new THREE.Mesh(leafGeo, leafMat);
          const a = (k / 4) * Math.PI * 2 + r * 0.4;
          leaf.position.set(Math.cos(a) * 0.18, 0.55 + k * 0.16, Math.sin(a) * 0.18);
          leaf.rotation.set(Math.PI * 0.42 * Math.sin(a), -a, Math.PI * 0.42 * Math.cos(a));
          leaf.castShadow = true;
          group.add(leaf);
          leaves.push(leaf);
        }

        const fruit = new THREE.Mesh(fruitGeo, fruitMat);
        fruit.position.set(0.12, 0.62, 0.1);
        fruit.castShadow = true;
        group.add(fruit);

        scene.add(group);
        plants.push({ group, stem, leaves, leafMat, fruit, base: 1 + (j % 3) * 0.05 });
      }
    }
  }

  function buildConduits() {
    const pipeGeo = new THREE.CylinderGeometry(0.075, 0.075, 22.5, 8);
    pipeGeo.rotateZ(Math.PI / 2);
    const rows = 5;
    for (let r = 0; r < rows; r++) {
      const z = -6.2 + r * 3.1;

      const irr = new THREE.Mesh(pipeGeo, new THREE.MeshLambertMaterial({
        color: '#1d5f9c', emissive: new THREE.Color('#000000'),
      }));
      irr.position.set(0, 0.16, z - 0.22);
      scene.add(irr);
      irrPipes.push(irr);
      irrGlow.push(irr.material);

      const fert = new THREE.Mesh(pipeGeo, new THREE.MeshLambertMaterial({
        color: '#8a4021', emissive: new THREE.Color('#000000'),
      }));
      fert.position.set(0, 0.16, z + 0.22);
      scene.add(fert);
      fertPipes.push(fert);
      fertGlow.push(fert.material);
    }

    // travelling droplets that only exist while a conduit is energised
    const dropGeo = new THREE.SphereGeometry(0.09, 8, 6);
    for (let i = 0; i < 60; i++) {
      const drop = new THREE.Mesh(dropGeo, new THREE.MeshLambertMaterial({
        color: PALETTE.series1, emissive: PALETTE.series1,
      }));
      drop.visible = false;
      scene.add(drop);
      drops.push({ mesh: drop, offset: Math.random(), row: i % 5, kind: i < 30 ? 'irr' : 'fert' });
    }
  }

  function buildSensors() {
    // RS485 multi-probe array in the root zone
    const stake = new THREE.Mesh(
      new THREE.CylinderGeometry(0.07, 0.05, 1.7, 6),
      new THREE.MeshLambertMaterial({ color: '#8d8b83' })
    );
    stake.position.set(-10.6, 0.85, -7.0);
    scene.add(stake);

    probeBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.62, 0.4, 0.34),
      new THREE.MeshLambertMaterial({ color: '#d8d7cd' })
    );
    probeBox.position.set(-10.6, 1.85, -7.0);
    probeBox.castShadow = true;
    scene.add(probeBox);

    const probeLabel = makeLabel('RS485 PROBE', 0.85);
    probeLabel.position.set(-10.6, 2.55, -7.0);
    scene.add(probeLabel);

    // DHT ambient sensor on a mast
    const mast = new THREE.Mesh(
      new THREE.CylinderGeometry(0.05, 0.05, 2.4, 6),
      new THREE.MeshLambertMaterial({ color: '#6f6d66' })
    );
    mast.position.set(10.8, 1.2, 6.6);
    scene.add(mast);

    const shield = new THREE.Mesh(
      new THREE.CylinderGeometry(0.3, 0.3, 0.42, 10),
      new THREE.MeshLambertMaterial({ color: '#f2f1ea' })
    );
    shield.position.set(10.8, 2.55, 6.6);
    scene.add(shield);

    const dhtLabel = makeLabel('DHT AMBIENT', 0.85);
    dhtLabel.position.set(10.8, 3.25, 6.6);
    scene.add(dhtLabel);

    // alarm beacon at the field edge
    const pole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.05, 0.05, 2.8, 6),
      new THREE.MeshLambertMaterial({ color: '#55534d' })
    );
    pole.position.set(0.4, 1.4, 8.4);
    scene.add(pole);

    beaconLamp = new THREE.Mesh(
      new THREE.SphereGeometry(0.26, 12, 10),
      new THREE.MeshLambertMaterial({ color: '#3a3a36', emissive: '#000000' })
    );
    beaconLamp.position.set(0.4, 3.0, 8.4);
    scene.add(beaconLamp);

    beaconLight = new THREE.PointLight(PALETTE.critical, 0, 9);
    beaconLight.position.copy(beaconLamp.position);
    scene.add(beaconLight);

    const fieldLabel = makeLabel('FIELD 1 · TOMATO', 1.05);
    fieldLabel.position.set(-8.4, 1.0, 9.1);
    scene.add(fieldLabel);
  }

  function init(canvas, host) {
    container = host;
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    scene = new THREE.Scene();
    scene.background = new THREE.Color('#101211');
    scene.fog = new THREE.Fog('#101211', 34, 78);

    camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
    applyCamera();

    scene.add(new THREE.HemisphereLight('#bcd8ff', '#3a2c1d', 0.62));
    const sun = new THREE.DirectionalLight('#fff4dd', 1.05);
    sun.position.set(12, 20, 9);
    sun.castShadow = true;
    sun.shadow.mapSize.width = 1024;
    sun.shadow.mapSize.height = 1024;
    sun.shadow.camera.left = -22;
    sun.shadow.camera.right = 22;
    sun.shadow.camera.top = 20;
    sun.shadow.camera.bottom = -20;
    scene.add(sun);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(160, 160),
      new THREE.MeshLambertMaterial({ color: '#1d1a16' })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.42;
    ground.receiveShadow = true;
    scene.add(ground);

    soilMaterial = new THREE.MeshLambertMaterial({ color: DRY_SOIL.clone() });
    const plot = new THREE.Mesh(new THREE.BoxGeometry(24.5, 0.8, 16.5), soilMaterial);
    plot.position.y = -0.4;
    plot.receiveShadow = true;
    plot.castShadow = true;
    scene.add(plot);

    buildPlants();
    buildConduits();
    buildSensors();

    canvas.addEventListener('pointerdown', (e) => {
      dragging = true; lastX = e.clientX; lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointerup', (e) => {
      dragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      cam.theta -= (e.clientX - lastX) * 0.006;
      cam.phi = Math.min(Math.max(cam.phi - (e.clientY - lastY) * 0.005, 0.12), 1.45);
      lastX = e.clientX; lastY = e.clientY;
      applyCamera();
    });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      cam.radius = Math.min(Math.max(cam.radius + e.deltaY * 0.03, 12), 62);
      applyCamera();
    }, { passive: false });

    window.addEventListener('resize', resize);
    resize();
    requestAnimationFrame(loop);
  }

  function applyCamera() {
    const x = cam.radius * Math.sin(cam.phi) * Math.sin(cam.theta);
    const y = cam.radius * Math.cos(cam.phi);
    const z = cam.radius * Math.sin(cam.phi) * Math.cos(cam.theta);
    camera.position.set(x, y, z);
    camera.lookAt(cam.target);
    dirty = true;
  }

  function resize() {
    if (!container) return;
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    dirty = true;
  }

  function update(s) {
    // soil colour follows sanitised root-zone moisture
    const t = Math.min(Math.max((s.moisture - 18) / 20, 0), 1);
    soilMaterial.color.copy(DRY_SOIL).lerp(WET_SOIL, t);

    // leaf colour: nutrient state from EC, stress overlay from moisture
    let target;
    if (s.ec < 1.2) target = LEAF_DEFICIENT;
    else if (s.ec > 1.8) target = LEAF_EXCESS;
    else target = LEAF_HEALTHY;
    if (s.moisture < 22) target = target.clone().lerp(LEAF_STRESS, 0.55);

    const wilt = s.moisture < 22 ? 0.74 : 1.0;
    plants.forEach((p, i) => {
      p.leafMat.color.lerp(target, 0.18);
      const scale = p.base * wilt;
      p.group.scale.set(scale, scale * (s.moisture < 22 ? 0.92 : 1), scale);
      p.group.rotation.z = (s.moisture < 22 ? 0.12 : 0.02) * Math.sin(i * 0.7);
      p.fruit.visible = s.ec >= 1.2 && s.moisture >= 22;
    });

    // conduits energised when the physical actuators are active
    irrGlow.forEach((m) => m.emissive.set(s.irrigation ? PALETTE.series1 : '#000000'));
    fertGlow.forEach((m) => m.emissive.set(s.fertigation ? PALETTE.series2 : '#000000'));

    // sensor fault indicator
    if (probeBox) {
      probeBox.material.color.set(s.fault ? PALETTE.critical : '#d8d7cd');
      probeBox.material.emissive.set(s.fault ? '#5a1414' : '#000000');
    }
    dirty = true;
  }

  function loop(now) {
    requestAnimationFrame(loop);

    // Droplets travel along the conduits and the beacon pulses only while an
    // actuator is live or the gate is latched; otherwise the scene is still.
    const animating = window.__twinIrrigation || window.__twinFertigation
      || window.__twinFault;
    const frameMs = animating ? ANIMATED_FRAME_MS : IDLE_FRAME_MS;
    if (now - lastFrame < frameMs) return;
    if (!animating && !dirty) return;

    const dt = lastFrame ? (now - lastFrame) / 1000 : frameMs / 1000;
    lastFrame = now;
    dirty = false;
    phase += dt;

    // droplet travel along the energised conduits
    drops.forEach((d) => {
      const active = d.kind === 'irr' ? window.__twinIrrigation : window.__twinFertigation;
      d.mesh.visible = active;
      if (!active) return;
      const speed = d.kind === 'irr' ? 5.5 : 7.5;
      const x = ((d.offset + phase * speed * 0.05) % 1) * 22 - 11;
      const z = -6.2 + d.row * 3.1 + (d.kind === 'irr' ? -0.22 : 0.22);
      d.mesh.position.set(x, 0.28, z);
      d.mesh.material.color.set(d.kind === 'irr' ? PALETTE.series1 : PALETTE.series2);
      d.mesh.material.emissive.set(d.kind === 'irr' ? PALETTE.series1 : PALETTE.series2);
    });

    // alarm beacon pulse
    if (beaconLamp && beaconLight) {
      const fault = window.__twinFault;
      const pulse = fault ? 0.5 + 0.5 * Math.sin(phase * 9) : 0;
      beaconLamp.material.emissive.set(fault ? PALETTE.critical : '#000000');
      beaconLamp.material.color.set(fault ? '#7a1f1f' : '#3a3a36');
      beaconLight.intensity = pulse * 6;
    }

    renderer.render(scene, camera);
  }

  return { init, update };
})();

/* ==================================================== state rendering ==== */
let currentState = null;
let playing = false;
let playTimer = null;

function renderTelemetry(state) {
  currentState = state;
  const d = state.display && Object.keys(state.display).length ? state.display : state.raw;

  $('sim-clock').textContent = state.timestamp.replace('T', ' ');

  $('m-hero').textContent = fmt(d.Soil_Moisture, 1);
  const moisture = Number(d.Soil_Moisture);
  const meter = $('m-meter');
  meter.style.width = `${Math.min(Math.max((moisture / 45) * 100, 2), 100)}%`;
  meter.style.background = moisture < 22 ? PALETTE.critical
    : moisture < 26 ? PALETTE.warning : PALETTE.series1;

  $('m-ec').textContent = fmt(d.Electrical_Conductivity, 2);
  $('m-ph').textContent = fmt(d.Soil_pH, 2);
  $('m-temp').textContent = fmt(d.Ambient_Temp, 1);
  $('m-rh').textContent = fmt(d.Ambient_Humidity, 1);
  $('m-st').textContent = fmt(d.Soil_Temp, 1);

  const alarm = state.gate ? state.gate.alarm_score : 0;
  $('m-alarm').textContent = fmt(alarm, 3);
  $('m-alarm-note').textContent = state.gate && state.gate.mode === 'nominal'
    ? 'score · nominal' : `score · ${state.gate.mode}`;

  // gate badge - colour never carries the meaning alone
  const badge = $('gate-badge');
  const fault = state.gate && state.gate.is_anomaly;
  badge.dataset.state = fault ? 'fault' : (state.latched ? 'warn' : 'nominal');
  badge.querySelector('.gate-text').textContent = fault
    ? `Fault: ${(state.gate.offending || []).join(', ') || 'sensor'}`
    : (state.latched ? 'Gate latched' : 'Gate nominal');

  const irv = state.actuators ? state.actuators.irrigation : false;
  const fert = state.actuators ? state.actuators.fertigation : false;
  window.__twinIrrigation = !!irv;
  window.__twinFertigation = !!fert;
  window.__twinFault = !!fault;

  $('vp-state').textContent = `Irrigation ${irv ? 'running' : 'idle'} · Fertigation ${fert ? 'dosing' : 'idle'}`;
  const faultChip = $('vp-fault');
  faultChip.hidden = !state.latched;
  if (state.latched) {
    faultChip.textContent = 'Anomaly gate latched — automated actuation paused';
  }

  // decisions
  const f = state.fertigation || {};
  const fertBox = $('d-fertigation');
  fertBox.dataset.state = f.state === 1 ? 'active' : 'hold';
  $('d-fert-state').textContent = f.state === 1
    ? `DOSE ${f.dose_ml} ml · ${f.motor_steps} steps` : 'HOLD';
  $('d-fert-reason').textContent = f.reason || '';

  const irrBox = $('d-irrigation');
  irrBox.dataset.state = state.irrigation_advised ? 'active' : 'hold';
  $('d-irr-state').textContent = state.irrigation_advised ? 'OPEN' : 'CLOSED';
  $('d-irr-reason').textContent = state.irrigation_advised
    ? `Root-zone moisture ${fmt(d.Soil_Moisture, 1)}% is below the ${state.thresholds.sm_trigger}% trigger — relay GPIO 26 should energise for 900 s.`
    : `Root-zone moisture ${fmt(d.Soil_Moisture, 1)}% is above the ${state.thresholds.sm_trigger}% trigger — solenoid stays closed.`;

  // actuator buttons follow the gate latch
  $('btn-irrigate').disabled = !!state.latched;
  $('btn-fertigate').disabled = !!state.latched;

  // events
  const list = $('events');
  list.innerHTML = '';
  if (!state.events || !state.events.length) {
    const li = document.createElement('li');
    li.className = 'event-empty';
    li.textContent = 'No events yet.';
    list.appendChild(li);
  } else {
    state.events.slice().reverse().forEach((ev) => {
      const li = document.createElement('li');
      li.className = 'event';
      li.dataset.kind = ev.kind;
      const t = document.createElement('span');
      t.className = 'event-time';
      t.textContent = ev.timestamp.replace('T', ' ');
      const k = document.createElement('span');
      k.className = 'event-kind';
      k.textContent = ev.kind;
      const m = document.createElement('span');
      m.textContent = ev.offending && ev.offending.length
        ? `${ev.message} (${ev.offending.join(', ')})` : ev.message;
      li.append(t, k, m);
      list.appendChild(li);
    });
  }

  // mqtt journal
  const log = $('mqtt-log');
  log.innerHTML = '';
  const cmds = (state.commands || []).slice(-8).reverse();
  if (!cmds.length) {
    const span = document.createElement('span');
    span.className = 'mqtt-empty';
    span.textContent = 'No control packets published yet.';
    log.appendChild(span);
  } else {
    cmds.forEach((c) => {
      const line = document.createElement('div');
      line.className = 'mqtt-line';
      const topic = document.createElement('span');
      topic.className = 'mqtt-topic';
      topic.textContent = c.topic;
      const payload = document.createElement('span');
      payload.className = 'mqtt-payload';
      payload.textContent = JSON.stringify(c.payload);
      line.append(topic, payload);
      log.appendChild(line);
    });
  }

  // scrubber
  $('cursor').value = state.cursor;
  $('cursor-value').textContent = `${state.cursor} / ${state.total_rows - 1}`;
  $('auto-actuate').checked = !!state.auto_actuate;

  TwinScene.update({
    moisture: Number(d.Soil_Moisture),
    ec: Number(d.Electrical_Conductivity),
    fault: !!fault,
    irrigation: !!irv,
    fertigation: !!fert,
  });
}

/* ------------------------------------------------------------- forecast -- */
let forecasting = false;

async function refreshForecast() {
  // One projection in flight at a time. The replay polls every second, so
  // overlapping rollouts would queue behind one another until the browser's
  // connection pool filled up and every later request stalled behind them.
  if (forecasting) return null;
  forecasting = true;
  try {
    const f = await api('/api/forecast');
    const values = f.values;
    const yMin = Math.max(0, Math.floor(Math.min(...values, f.threshold) - 4));
    const yMax = Math.ceil(Math.max(...values) + 4);

    const labels = values.map((_, i) => {
      if (i % 12 !== 0) return '';
      return `+${(i * f.step_minutes) / 60}h`;
    });

    renderLineChart($('forecast-chart'), {
      series: [{ name: 'Projected soil moisture', values, color: PALETTE.series1 }],
      xLabels: labels,
      yMin, yMax,
      reference: { value: f.threshold, label: `irrigation trigger ${f.threshold}% VWC` },
      unit: '%',
      digits: 1,
      ariaTitle: '24-hour projected soil moisture from the LSTM forecaster',
    });

    const rows = values.map((v, i) => [
      `+${((i + 1) * f.step_minutes) / 60} h`,
      fmt(v, 2),
      v < f.threshold ? 'below trigger' : 'ok',
    ]);
    buildTable($('forecast-table'), ['Horizon', 'Projected moisture (% VWC)', 'Trigger state'], rows);
    return f;
  } finally {
    forecasting = false;
  }
}

/* -------------------------------------------------------------- what-if -- */
let whatIfSeq = 0;

async function runWhatIf() {
  // Every click issues its own request, but only the newest response is
  // drawn: a slow earlier run must not overwrite a newer scenario.
  const seq = (whatIfSeq += 1);
  const body = {
    temp_shift: Number($('w-temp').value),
    humidity_shift: Number($('w-hum').value),
    pre_irrigate: $('w-pre').checked,
  };
  const r = await api('/api/whatif', { method: 'POST', body: JSON.stringify(body) });
  if (seq !== whatIfSeq) return null;

  const all = r.baseline.concat(r.projected);
  const yMin = Math.max(0, Math.floor(Math.min(...all, r.threshold) - 4));
  const yMax = Math.ceil(Math.max(...all) + 4);
  const labels = r.baseline.map((_, i) => (i % 12 === 0 ? `+${(i + 1) * 0.25}h` : ''));

  renderLineChart($('whatif-chart'), {
    series: [
      { name: 'Baseline (observed weather)', values: r.baseline, color: PALETTE.series1 },
      { name: 'Scenario (hypothetical climate)', values: r.projected, color: PALETTE.series2 },
    ],
    xLabels: labels,
    yMin, yMax,
    reference: { value: r.threshold, label: `irrigation trigger ${r.threshold}% VWC` },
    unit: '%',
    digits: 1,
    ariaTitle: 'Baseline versus scenario soil moisture projection',
  });

  const legend = $('whatif-legend');
  legend.innerHTML = '';
  [
    ['Baseline (observed weather)', PALETTE.series1],
    ['Scenario (hypothetical climate)', PALETTE.series2],
  ].forEach(([name, color]) => {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const key = document.createElement('span');
    key.className = 'legend-key';
    key.style.background = color;
    const label = document.createElement('span');
    label.textContent = name;
    item.append(key, label);
    legend.appendChild(item);
  });

  const rows = r.baseline.map((v, i) => [
    `+${((i + 1) * 15) / 60} h`,
    fmt(v, 2),
    fmt(r.projected[i], 2),
    fmt(r.projected[i] - v, 2),
  ]);
  buildTable($('whatif-table'),
    ['Horizon', 'Baseline (% VWC)', 'Scenario (% VWC)', 'Difference'], rows);
}

/* ------------------------------------------------------------- replay --- */
let advancing = false;

async function advance(steps) {
  const r = await api('/api/advance', {
    method: 'POST',
    body: JSON.stringify({ steps }),
  });
  renderTelemetry(r.state);
  return r;
}

async function replayTick(speed, tick) {
  // setInterval does not wait for an async callback, so a slow response would
  // start a second advance while the first was still in flight. The requests
  // then pile up until the browser's connection pool is full and every later
  // call queues behind them.
  if (advancing) return;
  advancing = true;
  try {
    await advance(speed);
    // The 24-hour projection is a 96-step rollout, so it is far more
    // expensive than the telemetry tick. Refresh it every third tick and on
    // demand; the chart does not need to move at the packet rate. It is
    // deliberately not awaited - the rollout must not stall the replay.
    tick += 1;
    if (tick % FORECAST_EVERY_TICKS === 0) {
      refreshForecast().catch((e) => console.error('forecast:', e));
    }
  } catch (err) {
    console.error(err);
  } finally {
    advancing = false;
  }
}

function setPlaying(on) {
  playing = on;
  $('play-label').textContent = on ? 'Pause' : 'Run live';
  $('btn-play').querySelector('.btn-icon').textContent = on ? '❚❚' : '▶';
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  if (on) {
    let tick = 0;
    playTimer = setInterval(() => {
      tick += 1;
      replayTick(Number($('speed').value), tick);
    }, 1000);
  }
}

/* --------------------------------------------------------------- boot --- */
async function boot() {
  TwinScene.init($('twin-canvas'), $('viewport'));

  const state = await api('/api/state');
  renderTelemetry(state);
  // Each panel is independent: a failure in one must not stop the others or
  // the replay itself from coming up.
  await refreshForecast().catch((e) => console.error('forecast:', e));
  await runWhatIf().catch((e) => console.error('what-if:', e));

  $('btn-play').addEventListener('click', () => setPlaying(!playing));
  $('btn-step').addEventListener('click', async () => {
    await advance(1);
    await refreshForecast();
  });
  $('btn-reset').addEventListener('click', async () => {
    setPlaying(false);
    const s = await api('/api/reset', { method: 'POST' });
    renderTelemetry(s);
    await refreshForecast();
  });
  $('btn-forecast').addEventListener('click', refreshForecast);
  $('btn-whatif').addEventListener('click', async () => {
    try { await runWhatIf(); } catch (e) { console.error(e); }
  });

  $('cursor').addEventListener('change', async () => {
    setPlaying(false);
    const s = await api('/api/seek', {
      method: 'POST',
      body: JSON.stringify({ cursor: Number($('cursor').value) }),
    });
    renderTelemetry(s);
    await refreshForecast();
  });

  $('auto-actuate').addEventListener('change', async () => {
    const s = await api('/api/auto-actuate', {
      method: 'POST',
      body: JSON.stringify({ enabled: $('auto-actuate').checked }),
    });
    renderTelemetry(s);
  });

  $('w-temp').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    $('w-temp-out').textContent = `${v > 0 ? '+' : ''}${v.toFixed(1)} °C`;
  });
  $('w-hum').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    $('w-hum-out').textContent = `${v > 0 ? '+' : ''}${v} %`;
  });

  $('btn-irrigate').addEventListener('click', async () => {
    try {
      const r = await api('/api/actuate/irrigation', {
        method: 'POST', body: JSON.stringify({ state: 1 }),
      });
      renderTelemetry(r.state);
    } catch (e) { console.error(e); }
  });
  $('btn-fertigate').addEventListener('click', async () => {
    try {
      const r = await api('/api/actuate/fertigation', {
        method: 'POST', body: JSON.stringify({ dose: true }),
      });
      renderTelemetry(r.state);
    } catch (e) { console.error(e); }
  });

  document.querySelectorAll('[data-table-toggle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = $(btn.dataset.tableToggle);
      target.hidden = !target.hidden;
      btn.textContent = target.hidden ? 'Show data table' : 'Hide data table';
    });
  });

  setPlaying(true);
}

boot().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML('afterbegin',
    `<div style="padding:16px;color:#d03b3b;font-family:system-ui">
      Digital twin failed to start: ${err.message}
    </div>`);
});
