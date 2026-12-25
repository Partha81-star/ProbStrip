// 3D relief view of a scan: grayscale intensity becomes height and the
// findings overlay is draped over the surface. Drag to rotate, scroll to zoom.

import {
  ACESFilmicToneMapping, Color, DirectionalLight, DoubleSide, HemisphereLight, Mesh,
  MeshStandardMaterial, PerspectiveCamera, PlaneGeometry, Scene, SRGBColorSpace,
  TextureLoader, WebGLRenderer, OrbitControls,
} from "three";

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The scan image could not be loaded for the 3D view."));
    image.src = url;
  });
}

async function heightField(url, maxSegments) {
  const image = await loadImage(url);
  const scale = Math.min(1, maxSegments / Math.max(image.width, image.height));
  const width = Math.max(2, Math.round(image.width * scale));
  const height = Math.max(2, Math.round(image.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, width, height);
  const { data } = ctx.getImageData(0, 0, width, height);
  const values = new Float32Array(width * height);
  for (let i = 0; i < values.length; i++) values[i] = data[i * 4] / 255;
  // Light smoothing removes speckle so the surface reads as anatomy, not noise.
  const smooth = new Float32Array(values.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < width && yy < height) { sum += values[yy * width + xx]; n++; }
        }
      }
      smooth[y * width + x] = sum / n;
    }
  }
  return { width, height, values: smooth, aspect: image.width / image.height };
}

export async function createRelief(container, { heightUrl, textureUrl, depth = 0.55 }) {
  const field = await heightField(heightUrl, 220);
  let renderer;
  try {
    renderer = new WebGLRenderer({ antialias: true, alpha: true });
  } catch {
    throw new Error("3D view needs WebGL, which this browser has turned off.");
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.domElement.style.cssText = "position:absolute;inset:0";
  container.append(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(38, 1, 0.05, 100);
  camera.position.set(0, -3.8, 4.0);

  scene.add(new HemisphereLight(0xdff6ff, 0x0b1e2d, 1.1));
  const raking = new DirectionalLight(0xffffff, 2.2);
  raking.position.set(-4, 2, 3.2); // low side light exaggerates relief
  scene.add(raking);

  const planeWidth = field.aspect >= 1 ? 4 : 4 * field.aspect;
  const planeHeight = field.aspect >= 1 ? 4 / field.aspect : 4;
  const geometry = new PlaneGeometry(planeWidth, planeHeight, field.width - 1, field.height - 1);
  const base = geometry.attributes.position.array.slice();

  function applyDepth(amount) {
    const positions = geometry.attributes.position.array;
    for (let i = 0; i < field.values.length; i++) {
      positions[i * 3 + 2] = base[i * 3 + 2] + field.values[i] * amount;
    }
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
  }
  applyDepth(depth);

  const texture = await new TextureLoader().loadAsync(textureUrl);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const material = new MeshStandardMaterial({ map: texture, roughness: 0.62, metalness: 0.04, side: DoubleSide });
  const surface = new Mesh(geometry, material);
  scene.add(surface);
  scene.background = null;
  renderer.setClearColor(new Color(0x06131c), 1);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.minDistance = 2.2;
  controls.maxDistance = 10;
  controls.target.set(0, 0, depth * 0.3);

  // Draw only while something changes: a still relief costs nothing, so it doesn't
  // compete with the background animation or drain a laptop battery.
  let frame = 0;
  let running = true;
  function draw() {
    frame = 0;
    if (!running) return;
    const moving = controls.update(); // true while damping is still settling
    renderer.render(scene, camera);
    if (moving) requestDraw();
  }
  function requestDraw() {
    if (!frame && running) frame = requestAnimationFrame(draw);
  }
  controls.addEventListener("change", requestDraw);
  function resize() {
    const { clientWidth, clientHeight } = container;
    renderer.setSize(clientWidth, clientHeight, false);
    camera.aspect = clientWidth / Math.max(clientHeight, 1);
    camera.updateProjectionMatrix();
    requestDraw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();

  return {
    setDepth(value) {
      applyDepth(value);
      requestDraw();
    },
    async setTexture(url) {
      const next = await new TextureLoader().loadAsync(url);
      next.colorSpace = SRGBColorSpace;
      material.map.dispose();
      material.map = next;
      material.needsUpdate = true;
      requestDraw();
    },
    dispose() {
      running = false;
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      geometry.dispose();
      material.map?.dispose();
      material.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
