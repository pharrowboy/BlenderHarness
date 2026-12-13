// Realtime 3D viewer: shows the GLB the harness exports after every step.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const DARK = { grid: 0x69748a, gridCenter: 0x5ad1c0, shadow: 0.36 };
const LIGHT = { grid: 0xb3bac6, gridCenter: 0x2a9d8f, shadow: 0.22 };

function niceStep(span, target = 10) {
  if (!(span > 0)) return 1;
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (raw <= m * mag) return m * mag;
  return 10 * mag;
}

export class Viewer {
  constructor(canvas, container) {
    this.canvas = canvas;
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping ?? THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    this.scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.03).texture;
    this.scene.environmentIntensity = 0.85;

    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
    this.camera.position.set(1.4, 1.0, 2.4);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.zoomToCursor = true;
    this.controls.addEventListener('change', () => this.invalidate());
    this.controls.addEventListener('start', () => { this.userMoved = true; this.flight = null; container.classList.add('drag'); });
    this.controls.addEventListener('end', () => container.classList.remove('drag'));

    this.key = new THREE.DirectionalLight(0xffffff, 2.2);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.02;
    this.scene.add(this.key, this.key.target);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8892a6, 0.5));

    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: DARK.shadow }));
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    this.scene.add(this.ground);

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.grid = null;
    this.model = null;
    this.loader = new GLTFLoader();
    this.token = 0;
    this.userMoved = false;
    this.flight = null;
    this.opts = { wire: false, clay: false, grid: true, rotate: false, light: false };
    this.bounds = { center: new THREE.Vector3(0, 0.5, 0), radius: 1, size: new THREE.Vector3(1, 1, 1), minY: 0 };
    this.clayMaterial = new THREE.MeshStandardMaterial({ color: 0xc8ccd3, roughness: 0.75, metalness: 0 });
    this.dirty = true;
    this.lastFrame = performance.now();

    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.buildGrid();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  invalidate() { this.dirty = true; }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const hgt = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, hgt, false);
    this.camera.aspect = w / hgt;
    this.camera.updateProjectionMatrix();
    this.invalidate();
  }

  frame() {
    const now = performance.now();
    const dt = Math.min((now - this.lastFrame) / 1000, 0.1);
    this.lastFrame = now;
    if (this.flight) {
      const f = this.flight;
      f.t = Math.min(1, f.t + dt / f.duration);
      const k = 1 - (1 - f.t) ** 3;
      this.camera.position.lerpVectors(f.fromPos, f.toPos, k);
      this.controls.target.lerpVectors(f.fromTarget, f.toTarget, k);
      if (f.t >= 1) this.flight = null;
      this.dirty = true;
    }
    if (this.opts.rotate && !this.flight) {
      const offset = this.camera.position.clone().sub(this.controls.target);
      offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), dt * 0.45);
      this.camera.position.copy(this.controls.target).add(offset);
      this.dirty = true;
    }
    if (this.controls.update() || this.dirty) {
      this.dirty = false;
      this.renderer.render(this.scene, this.camera);
    }
  }

  // ---------------------------------------------------------------- content

  buildGrid() {
    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }
    const palette = this.opts.light ? LIGHT : DARK;
    const span = Math.max(this.bounds.size.x, this.bounds.size.z, this.bounds.size.y * 0.6, 1e-3);
    const step = niceStep(span * 1.5, 14);
    const cells = Math.max(10, Math.ceil((span * 3.4) / step / 2) * 2);
    this.grid = new THREE.GridHelper(cells * step, cells, palette.gridCenter, palette.grid);
    this.grid.material.transparent = true;
    this.grid.material.opacity = this.opts.light ? 0.6 : 0.42;
    this.grid.position.y = this.bounds.minY - step * 1e-4;
    this.grid.visible = this.opts.grid;
    this.gridStep = step;
    this.scene.add(this.grid);
    this.ground.scale.setScalar(cells * step);
    this.ground.position.y = this.bounds.minY;
    this.ground.material.opacity = palette.shadow;
  }

  disposeModel() {
    if (!this.model) return;
    this.root.remove(this.model);
    this.model.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      const mats = o.userData.original || o.material;
      for (const m of Array.isArray(mats) ? mats : mats ? [mats] : []) {
        for (const v of Object.values(m)) if (v && v.isTexture) v.dispose();
        if (m !== this.clayMaterial) m.dispose();
      }
    });
    this.model = null;
  }

  clear() {
    this.token++;
    this.disposeModel();
    this.userMoved = false;
    this.invalidate();
  }

  // Load a GLB and swap it in. Returns false when a newer request superseded this one.
  async load(url, { fit = 'auto' } = {}) {
    const token = ++this.token;
    let gltf;
    try {
      gltf = await this.loader.loadAsync(url);
    } catch (err) {
      if (token === this.token) throw err;
      return false;
    }
    if (token !== this.token) return false;
    const first = !this.model;
    const before = this.bounds;
    this.disposeModel();
    const model = gltf.scene;
    const sharp = this.renderer.capabilities.getMaxAnisotropy();
    model.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = true;
      o.receiveShadow = true;
      o.userData.original = o.material;
      // texture maps stay crisp on surfaces seen at a flat angle
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        for (const v of Object.values(m || {})) if (v && v.isTexture) v.anisotropy = sharp;
      }
      if (this.opts.clay) o.material = this.clayMaterial;
    });
    this.root.add(model);
    this.model = model;
    if (this.opts.wire) this.buildWires();
    this.measure();
    this.buildGrid();
    this.aimLight();
    const grew = before.radius > 0 && (Math.abs(this.bounds.radius - before.radius) / before.radius > 0.3
      || this.bounds.center.distanceTo(before.center) > before.radius * 0.35);
    if (fit === true || first || (fit === 'auto' && (!this.userMoved || grew))) this.fit(!first);
    this.invalidate();
    return true;
  }

  measure() {
    const box = new THREE.Box3();
    this.model.updateWorldMatrix(true, true);
    this.model.traverse((o) => { if (o.isMesh) box.expandByObject(o); });
    if (box.isEmpty()) box.set(new THREE.Vector3(-0.5, 0, -0.5), new THREE.Vector3(0.5, 1, 0.5));
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    this.bounds = { center: sphere.center.clone(), radius: Math.max(sphere.radius, 1e-4), size: box.getSize(new THREE.Vector3()), minY: box.min.y };
  }

  aimLight() {
    const { center, radius } = this.bounds;
    this.key.target.position.copy(center);
    this.key.position.copy(center).add(new THREE.Vector3(0.55, 1.25, 0.9).multiplyScalar(radius * 3));
    const cam = this.key.shadow.camera;
    cam.left = cam.bottom = -radius * 1.6;
    cam.right = cam.top = radius * 1.6;
    cam.near = radius * 0.2;
    cam.far = radius * 8;
    cam.updateProjectionMatrix();
    this.key.shadow.normalBias = radius * 0.01;
  }

  fly(direction, animate = true) {
    const { center, radius } = this.bounds;
    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const fit = radius / Math.sin(Math.min(fov, 2 * Math.atan(Math.tan(fov / 2) * this.camera.aspect)) / 2);
    const toPos = center.clone().add(direction.clone().normalize().multiplyScalar(fit * 1.12));
    this.camera.near = Math.max(radius / 200, 1e-4);
    this.camera.far = radius * 200;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = radius * 0.05;
    this.controls.maxDistance = radius * 40;
    if (animate) {
      this.flight = { t: 0, duration: 0.45, fromPos: this.camera.position.clone(), toPos,
        fromTarget: this.controls.target.clone(), toTarget: center.clone() };
    } else {
      this.camera.position.copy(toPos);
      this.controls.target.copy(center);
      this.flight = null;
    }
    this.invalidate();
  }

  fit(animate = true) {
    let dir = this.camera.position.clone().sub(this.controls.target);
    if (!this.userMoved || dir.lengthSq() < 1e-9) dir = new THREE.Vector3(0.52, 0.34, 0.8);
    this.fly(dir, animate);
  }

  // Blender-style camera angles: azimuth 0 = front (subject front faces Blender -Y = three +Z).
  setView(azimuthDeg, elevationDeg) {
    const az = THREE.MathUtils.degToRad(azimuthDeg);
    const el = THREE.MathUtils.degToRad(elevationDeg);
    this.userMoved = true;
    this.fly(new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)), true);
  }

  // The wireframe overlay is only built when it is asked for: on a mesh of a million triangles it takes a
  // noticeable moment and a lot of memory, and most models are never looked at that way.
  buildWires() {
    if (!this.model) return;
    const meshes = [];
    this.model.traverse((o) => { if (o.isMesh && !o.children.some((c) => c.userData.wire)) meshes.push(o); });
    for (const o of meshes) {
      const wire = new THREE.LineSegments(new THREE.WireframeGeometry(o.geometry),
        new THREE.LineBasicMaterial({ color: 0x0b0d10, transparent: true, opacity: 0.35 }));
      wire.userData.wire = true;
      wire.raycast = () => {};
      o.add(wire);
    }
  }

  set(option, value) {
    this.opts[option] = value;
    if (option === 'grid' && this.grid) this.grid.visible = value;
    if (option === 'light') this.buildGrid();
    if (option === 'wire' && value) this.buildWires();
    if ((option === 'wire' || option === 'clay') && this.model) {
      this.model.traverse((o) => {
        if (o.userData.wire) o.visible = this.opts.wire;
        else if (o.isMesh) o.material = this.opts.clay ? this.clayMaterial : o.userData.original;
      });
    }
    this.invalidate();
  }

  get hasModel() { return !!this.model; }
}
