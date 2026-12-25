// Background scene: a retinal vessel tree in 3D. Vessels radiate from a
// glowing optic disc; red blood cells flow through translucent teal vessels;
// a few branches shimmer amber where the "model" is unsure. The colours match
// ProbStrip's overlays: teal = mapped vessel, amber = needs review.

import {
  AdditiveBlending, AmbientLight, BufferAttribute, BufferGeometry, CanvasTexture,
  CatmullRomCurve3, Color, DirectionalLight, DynamicDrawUsage, FogExp2, Group, InstancedMesh,
  LatheGeometry, MathUtils, Mesh, MeshBasicMaterial, MeshStandardMaterial, Object3D,
  PerspectiveCamera, PointLight, Points, PointsMaterial, Quaternion, Scene, SphereGeometry,
  SRGBColorSpace, ACESFilmicToneMapping, Sprite, SpriteMaterial, TubeGeometry, Vector2, Vector3,
  WebGLRenderer, mergeGeometries,
} from "three";

const FILM = 0x0b1e2d;
const TEAL = new Color(0x3fd0c9);
const AMBER = new Color(0xf2a541);

function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function glowTexture(inner, outer) {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  gradient.addColorStop(0, inner);
  gradient.addColorStop(0.35, outer);
  gradient.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, size, size);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  return texture;
}

// Evans–Fung red blood cell profile, normalised to radius 1.
function bloodCellGeometry() {
  const half = [];
  const steps = 18;
  for (let i = 0; i <= steps; i++) {
    const x = Math.min(0.999, 0.02 + (i / steps) * 0.98);
    const x2 = x * x;
    const z = Math.sqrt(1 - x2) * (0.207 + 2.003 * x2 - 1.123 * x2 * x2) * 0.42;
    half.push([x, z]);
  }
  const profile = [
    ...half.map(([x, z]) => new Vector2(x, -z)),
    new Vector2(1, 0),
    ...half.slice().reverse().map(([x, z]) => new Vector2(x, z)),
  ];
  const geometry = new LatheGeometry(profile, 28);
  geometry.computeVertexNormals();
  return geometry;
}

function buildTree(rng) {
  const branches = [];
  const randomUnit = () => new Vector3(rng() * 2 - 1, rng() * 2 - 1, (rng() * 2 - 1) * 0.55).normalize();

  function grow(start, direction, length, radius, depth) {
    const points = [start.clone()];
    let point = start.clone();
    const heading = direction.clone();
    const steps = 7;
    for (let i = 0; i < steps; i++) {
      heading.addScaledVector(randomUnit(), 0.24).normalize();
      heading.z *= 0.86; // keep the tree mostly in a shallow dome, like a retina
      heading.normalize();
      point = point.clone().addScaledVector(heading, length / steps);
      points.push(point);
    }
    const curve = new CatmullRomCurve3(points, false, "centripetal");
    const uncertain = depth >= 2 && rng() < 0.17;
    branches.push({ curve, radius, depth, uncertain, length });
    if (depth >= 4 || radius < 0.024) return;
    const children = depth === 0 ? 3 : rng() < 0.72 ? 2 : 3;
    for (let k = 0; k < children; k++) {
      const t = 0.42 + rng() * 0.5;
      const origin = curve.getPointAt(t);
      const tangent = curve.getTangentAt(t);
      const side = new Vector3().crossVectors(tangent, randomUnit()).normalize();
      const childDir = tangent.clone().addScaledVector(side, 0.75 + rng() * 0.7).normalize();
      grow(origin, childDir, length * (0.6 + rng() * 0.16), radius * (0.6 + rng() * 0.08), depth + 1);
    }
  }

  // Four arcades leave the optic disc, as in a fundus photograph.
  const arcades = [
    [0.55, 0.62, 0.15], [0.5, -0.6, -0.12], [-0.72, 0.42, 0.1], [-0.68, -0.45, -0.1], [0.05, 0.95, 0.2], [0.08, -0.95, -0.2],
  ];
  arcades.forEach(([x, y, z], index) => {
    grow(new Vector3(0, 0, 0), new Vector3(x, y, z).normalize(), index < 4 ? 4.6 : 3.2, index < 4 ? 0.15 : 0.1, 0);
  });
  return branches;
}

// Software WebGL (no GPU, or acceleration turned off) renders on the CPU and
// would starve the page, so the scene then draws still frames only.
function isSoftwareRenderer(renderer) {
  const gl = renderer.getContext();
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name);
}

export function createVesselScene(canvas, { reducedMotion = false } = {}) {
  let renderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch {
    return null;
  }
  const stillOnly = isSoftwareRenderer(renderer);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setClearColor(FILM, 1);
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new Scene();
  scene.fog = new FogExp2(FILM, 0.05);
  const camera = new PerspectiveCamera(40, 1, 0.1, 80);
  camera.position.set(0, 0, 14);

  scene.add(new AmbientLight(0x7fb4c8, 0.6));
  const key = new DirectionalLight(0xffffff, 1.6);
  key.position.set(5, 6, 9);
  scene.add(key);
  const rim = new PointLight(0x3fd0c9, 42, 30, 1.6);
  rim.position.set(-7, -3, 5);
  scene.add(rim);
  const warm = new PointLight(0xf2a541, 16, 26, 1.6);
  warm.position.set(7, 4, -3);
  scene.add(warm);

  const rig = new Group();
  const tree = new Group();
  rig.add(tree);
  scene.add(rig);

  const rng = mulberry32(20261225);
  const branches = buildTree(rng);

  const confident = [];
  const unsure = [];
  const halo = [];
  branches.forEach((branch) => {
    const segments = Math.max(18, Math.round(branch.length * 12));
    const radial = branch.depth < 2 ? 10 : 6;
    const tube = new TubeGeometry(branch.curve, segments, branch.radius, radial, false);
    (branch.uncertain ? unsure : confident).push(tube);
    if (branch.depth < 3) halo.push(new TubeGeometry(branch.curve, segments, branch.radius * 2.6, 6, false));
  });

  const vesselMaterial = new MeshStandardMaterial({
    color: 0x168a85, emissive: TEAL, emissiveIntensity: 0.5, roughness: 0.3, metalness: 0.05,
    transparent: true, opacity: 0.62, depthWrite: false,
  });
  const unsureMaterial = new MeshStandardMaterial({
    color: 0x8a5a1c, emissive: AMBER, emissiveIntensity: 0.8, roughness: 0.35,
    transparent: true, opacity: 0.8, depthWrite: false,
  });
  const haloMaterial = new MeshBasicMaterial({
    color: TEAL, transparent: true, opacity: 0.06, blending: AdditiveBlending, depthWrite: false,
  });
  tree.add(new Mesh(mergeGeometries(confident), vesselMaterial));
  if (unsure.length) tree.add(new Mesh(mergeGeometries(unsure), unsureMaterial));
  tree.add(new Mesh(mergeGeometries(halo), haloMaterial));
  [...confident, ...unsure, ...halo].forEach((g) => g.dispose());

  // Optic disc: bright core plus a soft halo sprite.
  const disc = new Mesh(
    new SphereGeometry(0.34, 32, 16),
    new MeshStandardMaterial({ color: 0xf3d9a6, emissive: 0xf3d9a6, emissiveIntensity: 1.1, roughness: 0.6 }),
  );
  tree.add(disc);
  const discGlow = new Sprite(new SpriteMaterial({
    map: glowTexture("rgba(255,235,200,0.95)", "rgba(242,165,65,0.25)"),
    blending: AdditiveBlending, depthWrite: false, transparent: true,
  }));
  discGlow.scale.setScalar(3.2);
  tree.add(discGlow);

  // Red blood cells travel along the wider vessels.
  const carriers = branches.filter((b) => b.radius >= 0.06);
  const cellCount = reducedMotion ? 90 : 240;
  const cells = new InstancedMesh(
    bloodCellGeometry(),
    new MeshStandardMaterial({ color: 0xc8243a, emissive: 0x5a0a14, emissiveIntensity: 0.35, roughness: 0.42, metalness: 0.02 }),
    cellCount,
  );
  cells.instanceMatrix.setUsage(DynamicDrawUsage);
  const cellState = Array.from({ length: cellCount }, () => {
    const branch = carriers[Math.floor(rng() * carriers.length)];
    return {
      branch,
      t: rng(),
      speed: (0.035 + rng() * 0.05) / Math.max(branch.length, 1),
      offset: new Vector3(rng() - 0.5, rng() - 0.5, rng() - 0.5).multiplyScalar(branch.radius * 0.8),
      axis: new Vector3(rng() - 0.5, rng() - 0.5, rng() - 0.5).normalize(),
      spin: rng() * Math.PI * 2,
      spinRate: 0.4 + rng() * 1.2,
      scale: Math.min(branch.radius * 0.72, 0.11),
    };
  });
  tree.add(cells);

  // Plasma motes give depth to the dark field.
  const moteCount = 700;
  const motePositions = new Float32Array(moteCount * 3);
  for (let i = 0; i < moteCount; i++) {
    const r = 3 + rng() * 11;
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(rng() * 2 - 1);
    motePositions.set([r * Math.sin(phi) * Math.cos(theta), r * Math.sin(phi) * Math.sin(theta), r * Math.cos(phi) * 0.6], i * 3);
  }
  const moteGeometry = new BufferGeometry();
  moteGeometry.setAttribute("position", new BufferAttribute(motePositions, 3));
  const motes = new Points(moteGeometry, new PointsMaterial({
    size: 0.07, map: glowTexture("rgba(200,245,242,1)", "rgba(63,208,201,0.35)"),
    transparent: true, depthWrite: false, blending: AdditiveBlending, opacity: 0.55, color: 0x9fe8e3,
  }));
  scene.add(motes);

  // ------------------------------------------------------------- behaviour
  const pointer = new Vector2(0, 0);
  const pointerTarget = new Vector2(0, 0);
  let mode = "hero";
  let paused = reducedMotion || stillOnly;
  let timeScale = 1;
  let targetTimeScale = 1;
  let elapsed = 0;
  let last = performance.now();
  let frame = 0;
  const dummy = new Object3D();
  const spinQuat = new Quaternion();
  const layout = { x: 3.3, y: 0, z: 0, scale: 1 };
  const layoutTarget = { ...layout };

  function applyLayout() {
    const narrow = camera.aspect < 0.9;
    // A software renderer takes ~200 ms per frame, so its single still frame keeps
    // the hero composition everywhere; CSS dims it behind the other pages.
    if (mode === "hero" || stillOnly) {
      Object.assign(layoutTarget, narrow ? { x: 0, y: 2.4, z: -2, scale: 0.85 } : { x: 3.4, y: 0, z: 0, scale: 1 });
      targetTimeScale = 1;
    } else {
      Object.assign(layoutTarget, { x: narrow ? 0 : 2.5, y: 0, z: -3, scale: 1.1 });
      targetTimeScale = 0.35;
    }
  }

  function resize() {
    const width = window.innerWidth;
    const height = window.innerHeight;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    applyLayout();
    if (paused) render(0);
  }

  function updateCells(dt) {
    for (let i = 0; i < cellState.length; i++) {
      const cell = cellState[i];
      cell.t += cell.speed * dt;
      if (cell.t > 1) cell.t -= 1;
      cell.spin += cell.spinRate * dt;
      dummy.position.copy(cell.branch.curve.getPointAt(cell.t)).add(cell.offset);
      spinQuat.setFromAxisAngle(cell.axis, cell.spin);
      dummy.quaternion.copy(spinQuat);
      dummy.scale.setScalar(cell.scale);
      dummy.updateMatrix();
      cells.setMatrixAt(i, dummy.matrix);
    }
    cells.instanceMatrix.needsUpdate = true;
  }

  function render(dt) {
    timeScale = MathUtils.lerp(timeScale, targetTimeScale, 0.04);
    const scaled = dt * timeScale;
    elapsed += scaled;
    for (const prop of ["x", "y", "z", "scale"]) layout[prop] = MathUtils.lerp(layout[prop], layoutTarget[prop], 0.05);
    rig.position.set(layout.x, layout.y, layout.z);
    rig.scale.setScalar(layout.scale);

    pointer.lerp(pointerTarget, 0.05);
    tree.rotation.y = elapsed * 0.06 + pointer.x * 0.25;
    tree.rotation.x = -0.42 + pointer.y * 0.15;
    tree.rotation.z = Math.sin(elapsed * 0.11) * 0.06;
    motes.rotation.y = elapsed * 0.015;

    // Resting heart rhythm: a double pulse about once a second.
    const beat = elapsed % 1.05;
    const pulse = Math.exp(-Math.pow((beat - 0.08) * 22, 2)) + 0.55 * Math.exp(-Math.pow((beat - 0.3) * 22, 2));
    vesselMaterial.emissiveIntensity = 0.42 + pulse * 0.28;
    unsureMaterial.emissiveIntensity = 0.6 + 0.35 * (0.5 + 0.5 * Math.sin(elapsed * 3.1)) + pulse * 0.2;
    discGlow.material.opacity = 0.85 + pulse * 0.15;

    if (scaled > 0) updateCells(scaled * 6);
    renderer.render(scene, camera);
  }

  // The dimmed background behind other pages doesn't need 60 fps.
  const AMBIENT_FRAME_MS = 1000 / 30;
  function loop(now) {
    frame = requestAnimationFrame(loop);
    if (mode !== "hero" && now - last < AMBIENT_FRAME_MS) return;
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    render(dt);
  }

  function start() {
    if (frame || paused || document.hidden) return;
    last = performance.now();
    frame = requestAnimationFrame(loop);
  }
  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
  }

  updateCells(0);
  window.addEventListener("resize", resize);
  window.addEventListener("pointermove", (event) => {
    pointerTarget.set((event.clientX / window.innerWidth) * 2 - 1, -((event.clientY / window.innerHeight) * 2 - 1));
  }, { passive: true });
  document.addEventListener("visibilitychange", () => (document.hidden ? stop() : start()));
  resize();
  // Settle the layout immediately so the first frame isn't mid-transition.
  Object.assign(layout, layoutTarget);
  render(0.016);
  start();

  // Both setters redraw a paused scene, which costs a full frame, so they do nothing
  // when nothing changes.
  return {
    setMode(next) {
      if (next === mode) return;
      mode = next;
      if (stillOnly) return;
      applyLayout();
      if (paused) {
        Object.assign(layout, layoutTarget);
        render(0);
      }
    },
    stillOnly,
    setPaused(value) {
      const next = value || stillOnly;
      if (next === paused) return;
      paused = next;
      if (paused) { stop(); render(0); } else start();
    },
  };
}
