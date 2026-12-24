import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";

export function normaliseHoloConfig(input = {}) {
  const config = { ...input };
  const modes = ["standard", "peppers-ghost"];
  if (config.mode && !modes.includes(config.mode)) {
    throw new TypeError(`Unsupported projection mode: ${config.mode}`);
  }
  config.color ??= "#00e5ff";
  config.mode ??= "standard";
  config.quality ??= "balanced";
  config.autoRotate ??= true;
  config.maxParticles = Math.max(0, Math.min(10000, Number(config.maxParticles ?? 900)));
  if (!["low", "balanced", "high"].includes(config.quality)) {
    throw new TypeError("quality must be low, balanced, or high");
  }
  return config;
}

const HOLO_VERTEX = `
  varying vec3 vNormal;
  varying vec3 vWorld;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vWorld = world.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const HOLO_FRAGMENT = `
  uniform vec3 uColor;
  uniform float uTime;
  uniform float uFresnel;
  uniform float uScanlines;
  uniform float uFlicker;
  uniform float uOpacity;
  varying vec3 vNormal;
  varying vec3 vWorld;
  varying vec2 vUv;
  void main() {
    vec3 viewDir = normalize(cameraPosition - vWorld);
    float rim = pow(1.0 - max(dot(normalize(vNormal), viewDir), 0.0), uFresnel);
    float scan = 0.5 + 0.5 * sin(vWorld.y * uScanlines - uTime * 4.0);
    float sweep = pow(0.5 + 0.5 * sin(vWorld.y * 2.0 - uTime * 1.4), 9.0);
    float flicker = 1.0 - uFlicker * (0.5 + 0.5 * sin(uTime * 17.0));
    float energy = (rim * 1.8 + scan * 0.3 + sweep * 0.8) * flicker;
    gl_FragColor = vec4(uColor * energy, clamp((rim + scan * 0.18 + sweep * 0.25) * uOpacity, 0.025, 1.0));
  }
`;

export class NovarisEngine {
  constructor(options = {}) {
    this.options = normaliseHoloConfig(options);
    this.container = this.options.container;
    if (!this.container?.appendChild) throw new TypeError("NovarisEngine requires options.container");
    this.disposed = false;
    this.paused = false;
    this.started = false;
    this.autoRotate = this.options.autoRotate;
    this.mode = this.options.mode;
    this.color = this.options.color;
    this.elapsed = 0;
    this.lastFrame = 0;
    this.frameCount = 0;
    this.fpsWindowStart = performance.now();
    this.onTelemetry = this.options.onTelemetry ?? null;
    this.onStatus = this.options.onStatus ?? null;

    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.options.background ?? "#02060d");
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 200);
    this.camera.position.set(0, 1.2, 4.5);

    this.renderer = new THREE.WebGLRenderer({
      antialias: this.options.antialias !== false,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(this.#pixelRatio(this.options.quality));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.setClearColor(0x02060d, 1);
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 1.2;
    this.controls.maxDistance = 16;

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.holoMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color(this.color) },
        uTime: { value: 0 },
        uFresnel: { value: 2.2 },
        uScanlines: { value: 28 },
        uFlicker: { value: 0.12 },
        uOpacity: { value: 0.92 }
      },
      vertexShader: HOLO_VERTEX,
      fragmentShader: HOLO_FRAGMENT,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending
    });
    this.wireMaterial = new THREE.MeshBasicMaterial({
      color: this.color, wireframe: true, transparent: true,
      opacity: 0.2, blending: THREE.AdditiveBlending
    });

    this.particles = this.#createParticles(this.options.maxParticles);
    this.scene.add(this.particles);
    this.projector = this.#createProjector();
    this.scene.add(this.projector);
    this.setModel(this.options.model ?? "torus");

    this.ghostCameras = [0, 1, 2, 3].map((index) => {
      const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 200);
      const positions = [[0, 0.1, 4.6], [4.6, 0.1, 0], [0, 0.1, -4.6], [-4.6, 0.1, 0]];
      camera.position.set(...positions[index]);
      camera.lookAt(0, 0, 0);
      return camera;
    });

    this.resizeObserver = typeof ResizeObserver !== "undefined"
      ? new ResizeObserver(() => this.resize())
      : null;
    this.resizeObserver?.observe(this.container);
    this.windowResize = () => this.resize();
    window.addEventListener("resize", this.windowResize, { passive: true });
    this.visibilityHandler = () => { this.wasPaused = this.paused; if (document.hidden) this.paused = true; else this.paused = !!this.wasPaused; };
    document.addEventListener("visibilitychange", this.visibilityHandler);
    this.contextLost = (event) => { event.preventDefault(); this.paused = true; this.#status("WebGL context lost; waiting for browser recovery."); };
    this.contextRestored = () => { this.resize(); this.#status("WebGL context restored."); };
    this.renderer.domElement.addEventListener("webglcontextlost", this.contextLost);
    this.renderer.domElement.addEventListener("webglcontextrestored", this.contextRestored);
  }

  #pixelRatio(quality) {
    const device = window.devicePixelRatio || 1;
    return quality === "low" ? Math.min(device, 0.85) : quality === "high" ? Math.min(device, 1.8) : Math.min(device, 1.25);
  }

  #status(message) { this.onStatus?.(message); }

  #createParticles(count) {
    const positions = new Float32Array(count * 3);
    const phases = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const radius = 0.65 + Math.random() * 1.8;
      const angle = Math.random() * Math.PI * 2;
      positions.set([Math.cos(angle) * radius, (Math.random() - 0.5) * 3, Math.sin(angle) * radius], i * 3);
      phases[i] = Math.random() * Math.PI * 2;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("aPhase", new THREE.BufferAttribute(phases, 1));
    const material = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(this.color) } },
      vertexShader: `
        uniform float uTime; attribute float aPhase; varying float vAlpha;
        void main() {
          vec3 p = position;
          p.y = mod(p.y + uTime * 0.18 + 1.5, 3.0) - 1.5;
          p.xz *= 1.0 + 0.025 * sin(uTime + aPhase);
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = clamp(7.0 / max(-mv.z, 0.5), 1.0, 5.0);
          vAlpha = 0.3 + 0.7 * (0.5 + 0.5 * sin(uTime * 2.0 + aPhase));
        }`,
      fragmentShader: `
        uniform vec3 uColor; varying float vAlpha;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float glow = pow(1.0 - d * 2.0, 2.0);
          gl_FragColor = vec4(uColor * 1.3, glow * vAlpha * 0.75);
        }`,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    });
    return new THREE.Points(geometry, material);
  }

  #createProjector() {
    const group = new THREE.Group();
    const cone = new THREE.Mesh(
      new THREE.CylinderGeometry(1.3, 0.35, 2.1, 48, 1, true),
      new THREE.MeshBasicMaterial({ color: this.color, transparent: true, opacity: 0.055, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    cone.position.y = -0.1;
    group.add(cone);
    const ringMaterial = new THREE.MeshBasicMaterial({ color: this.color, transparent: true, opacity: 0.55, side: THREE.DoubleSide, blending: THREE.AdditiveBlending });
    [0.45, 0.78, 1.15].forEach((radius, i) => {
      const ring = new THREE.Mesh(new THREE.RingGeometry(radius, radius + 0.025, 72), ringMaterial.clone());
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = -1.25 + i * 0.002;
      group.add(ring);
    });
    group.position.y = -0.15;
    return group;
  }

  setModel(name) {
    this.#clearRoot();
    const group = new THREE.Group();
    const mat = this.holoMaterial;
    if (name === "torus" || name === "torus-knot") {
      group.add(new THREE.Mesh(new THREE.TorusKnotGeometry(0.75, 0.22, 160, 20), mat));
    } else if (name === "planet") {
      group.add(new THREE.Mesh(new THREE.SphereGeometry(0.92, 48, 48), mat));
      const ring = new THREE.Mesh(new THREE.RingGeometry(1.18, 1.42, 96), mat);
      ring.rotation.x = 0.72; group.add(ring);
    } else if (name === "cube") {
      group.add(new THREE.Mesh(new THREE.BoxGeometry(1.3, 1.3, 1.3), mat));
      const core = new THREE.Mesh(new THREE.OctahedronGeometry(0.55), this.wireMaterial);
      core.name = "innerCore"; group.add(core);
    } else if (name === "reactor") {
      [0, 1, 2].forEach((i) => {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(0.7 + i * 0.15, 0.045, 16, 72), mat);
        ring.rotation.set(i * 0.8, i * 0.55, i * 0.35); ring.name = `ring${i}`; group.add(ring);
      });
      group.add(new THREE.Mesh(new THREE.IcosahedronGeometry(0.28, 1), this.wireMaterial));
    } else if (name === "helix") {
      const points = Array.from({ length: 220 }, (_, i) => {
        const t = i / 219 * Math.PI * 10;
        return new THREE.Vector3(Math.cos(t) * 0.55, (i / 219 - 0.5) * 2.1, Math.sin(t) * 0.55);
      });
      group.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), 440, 0.035, 8, false), mat));
    } else {
      throw new TypeError(`Unknown built-in model: ${name}`);
    }
    this.root.add(group);
    this.modelName = name;
    return this;
  }

  #clearRoot() {
    this.root.traverse((node) => {
      if (node !== this.root && node.geometry) node.geometry.dispose();
    });
    this.root.clear();
  }

  async loadModelFile(file) {
    if (!file) throw new TypeError("A model file is required");
    const extension = file.name.split(".").pop().toLowerCase();
    let object;
    if (extension === "obj") {
      const text = await file.text();
      object = new OBJLoader().parse(text);
    } else if (extension === "glb") {
      const buffer = await file.arrayBuffer();
      const result = await new GLTFLoader().parseAsync(buffer, "");
      object = result.scene;
    } else if (extension === "gltf") {
      const json = JSON.parse(await file.text());
      const external = [...(json.buffers ?? []), ...(json.images ?? [])].some((entry) => entry.uri && !entry.uri.startsWith("data:"));
      if (external) throw new Error("This GLTF references external assets. Package it as a GLB first.");
      const result = await new GLTFLoader().parseAsync(json, "");
      object = result.scene;
    } else {
      throw new Error("Supported formats: GLB, self-contained GLTF, OBJ");
    }
    const bounds = new THREE.Box3().setFromObject(object);
    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());
    object.position.sub(center);
    object.scale.setScalar(2 / Math.max(size.x, size.y, size.z, 0.001));
    object.traverse((node) => {
      if (!node.isMesh) return;
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      node.material = materials.map(() => this.holoMaterial);
      if (node.material.length === 1) node.material = node.material[0];
    });
    this.#clearRoot();
    this.root.add(object);
    this.modelName = file.name;
    this.#status(`Loaded ${file.name}`);
    return this;
  }

  updateUniforms(values = {}) {
    const uniforms = this.holoMaterial.uniforms;
    if (values.color !== undefined) this.setColor(values.color);
    if (values.fresnelPower !== undefined) uniforms.uFresnel.value = THREE.MathUtils.clamp(values.fresnelPower, 0.25, 8);
    if (values.scanlineDensity !== undefined) uniforms.uScanlines.value = THREE.MathUtils.clamp(values.scanlineDensity, 1, 120);
    if (values.flickerSpeed !== undefined) uniforms.uFlicker.value = THREE.MathUtils.clamp(values.flickerSpeed / 100, 0, 0.8);
    if (values.opacity !== undefined) uniforms.uOpacity.value = THREE.MathUtils.clamp(values.opacity, 0.02, 1);
    return this;
  }

  setColor(color) {
    this.color = color;
    this.holoMaterial.uniforms.uColor.value.set(color);
    this.wireMaterial.color.set(color);
    this.particles.material.uniforms.uColor.value.set(color);
    this.projector.traverse((node) => node.material?.color?.set?.(color));
    return this;
  }

  setMode(mode) {
    if (!["standard", "peppers-ghost"].includes(mode)) throw new TypeError("mode must be standard or peppers-ghost");
    this.mode = mode;
    this.controls.enabled = mode === "standard";
    return this;
  }

  setQuality(quality) {
    if (!["low", "balanced", "high"].includes(quality)) throw new TypeError("quality must be low, balanced, or high");
    this.renderer.setPixelRatio(this.#pixelRatio(quality));
    this.resize();
    return this;
  }

  setAutoRotate(enabled) { this.autoRotate = !!enabled; return this; }
  setParticlesVisible(enabled) { this.particles.visible = !!enabled; return this; }
  setParticleDensity(ratio) { this.particles.geometry.setDrawRange(0, Math.floor(this.particles.geometry.attributes.position.count * THREE.MathUtils.clamp(ratio, 0, 1))); return this; }
  setProjectorVisible(enabled) { this.projector.visible = !!enabled; return this; }
  setPaused(paused) { this.paused = !!paused; return this; }
  setBackground(color) { this.scene.background = new THREE.Color(color); return this; }
  resetCamera() { this.camera.position.set(0, 1.2, 4.5); this.controls.target.set(0, 0, 0); this.controls.update(); return this; }

  resize() {
    if (this.disposed) return;
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  captureFrame(filename = "novaris-holo.png") {
    const anchor = document.createElement("a");
    anchor.href = this.renderer.domElement.toDataURL("image/png");
    anchor.download = filename;
    anchor.click();
  }

  #renderGhost() {
    const width = this.renderer.domElement.width / this.renderer.getPixelRatio();
    const height = this.renderer.domElement.height / this.renderer.getPixelRatio();
    const size = Math.min(width, height) * 0.34;
    const cx = width / 2, cy = height / 2, offset = size * 0.84;
    const views = [
      { x: cx - size / 2, y: cy + offset - size / 2, camera: this.ghostCameras[0] },
      { x: cx + offset - size / 2, y: cy - size / 2, camera: this.ghostCameras[1] },
      { x: cx - size / 2, y: cy - offset - size / 2, camera: this.ghostCameras[2] },
      { x: cx - offset - size / 2, y: cy - size / 2, camera: this.ghostCameras[3] }
    ];
    this.renderer.setScissorTest(true);
    this.renderer.setClearColor(0x02060d, 1);
    this.renderer.clear();
    for (const view of views) {
      view.camera.aspect = 1;
      view.camera.updateProjectionMatrix();
      const y = height - view.y - size;
      this.renderer.setViewport(view.x, y, size, size);
      this.renderer.setScissor(view.x, y, size, size);
      this.renderer.render(this.scene, view.camera);
    }
    this.renderer.setScissorTest(false);
  }

  #renderFrame(time) {
    if (this.disposed) return;
    this.raf = requestAnimationFrame((next) => this.#renderFrame(next));
    if (this.paused || document.hidden) return;
    const delta = this.lastFrame ? Math.min((time - this.lastFrame) / 1000, 0.05) : 0;
    this.lastFrame = time;
    this.elapsed += delta;
    this.holoMaterial.uniforms.uTime.value = this.elapsed;
    this.particles.material.uniforms.uTime.value = this.elapsed;
    this.root.position.y = Math.sin(this.elapsed * 1.35) * 0.07;
    if (this.autoRotate) this.root.rotation.y += delta * 0.38;
    const core = this.root.getObjectByName("innerCore");
    if (core) { core.rotation.x += delta * 0.7; core.rotation.y += delta * 0.9; }
    this.projector.rotation.y = this.elapsed * 0.08;
    this.controls.update();
    if (this.mode === "peppers-ghost") this.#renderGhost();
    else this.renderer.render(this.scene, this.camera);
    this.frameCount++;
    if (time - this.fpsWindowStart >= 500) {
      this.onTelemetry?.({ fps: Math.round(this.frameCount * 1000 / (time - this.fpsWindowStart)), calls: this.renderer.info.render.calls, mode: this.mode });
      this.frameCount = 0;
      this.fpsWindowStart = time;
    }
  }

  start() {
    if (this.started || this.disposed) return this;
    this.started = true;
    this.raf = requestAnimationFrame((time) => this.#renderFrame(time));
    return this;
  }

  getCapabilities() {
    return {
      webgl2: !!this.renderer.capabilities.isWebGL2,
      maxTextureSize: this.renderer.capabilities.maxTextureSize,
      projectionModes: ["standard", "peppers-ghost"],
      modelFormats: ["glb", "self-contained gltf", "obj"],
      freeSpaceHolography: false
    };
  }

  getState() {
    return { mode: this.mode, model: this.modelName, quality: this.renderer.getPixelRatio(), paused: this.paused, autoRotate: this.autoRotate };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver?.disconnect();
    window.removeEventListener("resize", this.windowResize);
    document.removeEventListener("visibilitychange", this.visibilityHandler);
    this.renderer.domElement.removeEventListener("webglcontextlost", this.contextLost);
    this.renderer.domElement.removeEventListener("webglcontextrestored", this.contextRestored);
    this.#clearRoot();
    this.holoMaterial.dispose();
    this.wireMaterial.dispose();
    this.particles.geometry.dispose();
    this.particles.material.dispose();
    this.projector.traverse((node) => { node.geometry?.dispose(); if (node.material) (Array.isArray(node.material) ? node.material : [node.material]).forEach((material) => material.dispose()); });
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
