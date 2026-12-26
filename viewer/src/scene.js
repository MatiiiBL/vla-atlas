// Builds a three.js scene from a packed scene (viewer/tools/pack-scene.mjs, format vla-atlas-scene/2)
// and poses it per step. MuJoCo is z-up with (w, x, y, z) quaternions; three.js takes (x, y, z, w).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { MeshoptDecoder } from "meshoptimizer/decoder";

const Z_TO_Y = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);

function mjQuat(q) {
  return new THREE.Quaternion(q[1], q[2], q[3], q[0]);
}

const half = (s) => (s > 0 ? s : 10); // a plane of size 0 is unbounded in MuJoCo: drawn 20 m wide

// How MuJoCo lays a 2D texture on a geom without uvs of its own, as a three.js texture repeat and offset: centred,
// first row at +y (three's v runs the other way), texrepeat times across the geom or, texuniform, every 2 / texrepeat m.
export function textureTransform(g, mat) {
  const [rx, ry] = [0, 1].map((i) => mat.texrepeat[i] * (mat.texuniform ? (g.type === "plane" ? half(g.size[i]) : g.size[i] || g.size[0]) : 1));
  return { repeat: [rx, -ry], offset: [-rx / 2 - 0.5, ry / 2 - 0.5] };
}

// MuJoCo draws a geom in its own rgba unless that is the default grey and it has a material.
export function drawnColour(g, mat) {
  return mat && [0.5, 0.5, 0.5, 1].every((v, i) => g.rgba[i] === v) ? mat.rgba : g.rgba;
}

function primitive(g) {
  const s = g.size;
  switch (g.type) {
    case "plane":
      return new THREE.PlaneGeometry(2 * half(s[0]), 2 * half(s[1]));
    case "box":
      return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    case "sphere":
      return new THREE.SphereGeometry(s[0], 24, 16);
    case "ellipsoid": {
      const geo = new THREE.SphereGeometry(1, 24, 16);
      geo.scale(s[0], s[1], s[2]);
      return geo;
    }
    case "cylinder": {
      const geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 32);
      geo.applyQuaternion(Z_TO_Y);
      return geo;
    }
    case "capsule": {
      const geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 24);
      geo.applyQuaternion(Z_TO_Y);
      return geo;
    }
    default:
      return null;
  }
}

// Decodes one mesh: meshoptimizer vertex/index codecs over quantized attributes (see pack-scene.mjs).
function meshGeometry(layout, buffer) {
  const n = layout.vertices;
  const stream = (spec, filter) => {
    const out = new Uint8Array(n * spec.stride);
    MeshoptDecoder.decodeVertexBuffer(out, n, spec.stride, new Uint8Array(buffer, spec.offset, spec.length), filter);
    return out;
  };
  const geo = new THREE.BufferGeometry();
  const P = layout.position;
  const qp = new Uint16Array(stream(P).buffer);
  const pos = new Float32Array(n * 3);
  for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) pos[3 * v + a] = P.min[a] + qp[4 * v + a] * P.scale;
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  if (layout.normal) {
    const qn = new Int8Array(stream(layout.normal, layout.normal.filter).buffer);
    const nor = new Float32Array(n * 3);
    for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) nor[3 * v + a] = qn[4 * v + a] / 127;
    geo.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  }
  if (layout.uv) {
    const U = layout.uv;
    const qu = new Uint16Array(stream(U).buffer);
    const uv = new Float32Array(n * 2);
    for (let v = 0; v < n; v++) for (let a = 0; a < 2; a++) uv[2 * v + a] = U.min[a] + qu[2 * v + a] * U.scale;
    geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  }
  const I = layout.index;
  const idx = new Uint8Array(layout.count * I.size);
  MeshoptDecoder.decodeIndexBuffer(idx, layout.count, I.size, new Uint8Array(buffer, I.offset, I.length));
  geo.setIndex(new THREE.BufferAttribute(I.size === 2 ? new Uint16Array(idx.buffer) : new Uint32Array(idx.buffer), 1));
  if (!layout.normal) geo.computeVertexNormals();
  return geo;
}

export class Replay {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xd9d9d6);
    this.camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.01, 50);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.bodies = [];
    this.lights = [];
    this.mode = "orbit";
    this.poses = null;
    this.nbody = 0;
    this.root = new THREE.Group();
    this.scene.add(this.root);
    const loop = () => {
      this.resize();
      if (this.mode === "orbit") this.controls.update();
      this.renderer.render(this.scene, this.mode === "policy" ? this.policyCam : this.camera);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    const c = this.renderer.domElement;
    if (c.width !== Math.floor(w * this.renderer.getPixelRatio()) || c.height !== Math.floor(h * this.renderer.getPixelRatio())) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      if (this.policyCam) {
        this.policyCam.aspect = w / h;
        this.policyCam.updateProjectionMatrix();
      }
    }
  }

  async load(baseUrl) {
    this.wantedUrl = baseUrl;
    if (this.loadedUrl === baseUrl) return; // runs that share a scene keep it
    const [scene, buffer] = await Promise.all([
      fetch(`${baseUrl}/scene.json`).then((r) => r.json()),
      fetch(`${baseUrl}/meshes.bin`).then((r) => r.arrayBuffer()),
      MeshoptDecoder.ready,
    ]);
    // Another run was picked meanwhile, or an overlapping request for this same scene has already shown it.
    if (this.wantedUrl !== baseUrl || this.loadedUrl === baseUrl) return;
    if (scene.format !== "vla-atlas-scene/2") throw new Error(`unsupported scene format ${scene.format}`);
    this.poses = null; // the previous scene's episode: its bodies are not this scene's
    this.root.clear();
    this.sceneData = scene;
    const loader = new THREE.TextureLoader();
    const textures = {};
    const byFile = {};
    for (const [id, t] of Object.entries(scene.textures)) {
      if (!byFile[t.file]) {
        const tex = loader.load(`${baseUrl}/${t.file}`);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        tex.flipY = false;
        byFile[t.file] = tex;
      }
      textures[id] = byFile[t.file];
    }
    const geoCache = {};
    this.matMeshes = {};
    this.bodies = scene.bodies.map(() => {
      const g = new THREE.Group();
      g.matrixAutoUpdate = true;
      this.root.add(g);
      return g;
    });
    for (const g of scene.geoms) {
      let geo;
      if (g.type === "mesh") {
        geoCache[g.mesh] ??= meshGeometry(scene.meshes[g.mesh], buffer);
        geo = geoCache[g.mesh];
      } else {
        geo = primitive(g);
      }
      if (!geo) continue;
      const mat = scene.materials[g.material];
      const rgba = drawnColour(g, mat);
      const params = {
        color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace),
        roughness: mat ? Math.max(0.25, 1 - mat.shininess) : 0.8,
        metalness: 0.0,
        transparent: rgba[3] < 1,
        opacity: rgba[3],
        side: g.type === "plane" ? THREE.DoubleSide : THREE.FrontSide,
      };
      if (mat && mat.texture !== null && textures[mat.texture]) {
        const usesUv = g.type === "mesh" ? !!scene.meshes[g.mesh].uv : true;
        if (usesUv) {
          let tex = textures[mat.texture];
          if (g.type !== "mesh") {
            tex = tex.clone();
            tex.needsUpdate = true;
            const { repeat, offset } = textureTransform(g, mat);
            tex.repeat.set(...repeat);
            tex.offset.set(...offset);
          }
          params.map = tex;
        } else {
          const m = scene.textures[mat.texture].mean_rgb;
          params.color.multiply(new THREE.Color().setRGB(m[0], m[1], m[2], THREE.SRGBColorSpace));
        }
      }
      if (!params.map && mat && mat.mean_rgb && (mat.texture === null || g.type === "mesh")) {
        if (mat.texture === null) {
          const m = mat.mean_rgb;
          params.color.multiply(new THREE.Color().setRGB(m[0], m[1], m[2], THREE.SRGBColorSpace));
        }
      }
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial(params));
      if (g.material >= 0) (this.matMeshes[g.material] ??= []).push(mesh);
      mesh.position.set(...g.pos);
      mesh.quaternion.copy(mjQuat(g.quat));
      this.bodies[g.body].add(mesh);
    }
    this.nbody = scene.bodies.length;
    this.setupLights(scene, 1.0);
    this.setupCameras(scene);
    this.loadedUrl = baseUrl;
  }

  setupLights(scene, scale) {
    for (const l of this.lights) this.root.remove(l);
    this.lights = [];
    const amb = new THREE.AmbientLight(0xffffff, 0.9 * scale);
    const head = new THREE.DirectionalLight(0xffffff, 0.8 * scale);
    head.position.set(1.5, 0, 3);
    this.lights.push(amb, head);
    for (const l of scene.lights) {
      const d = l.diffuse;
      const light = new THREE.PointLight(new THREE.Color(d[0], d[1], d[2]), 2.2 * scale, 0, 0);
      light.position.set(...l.pos);
      this.lights.push(light);
    }
    for (const l of this.lights) this.root.add(l);
  }

  // The colour factor: give these MuJoCo materials one flat colour (no texture), or restore them (rgb null).
  setMaterialColour(materials, rgb) {
    for (const id of materials ?? []) {
      for (const mesh of this.matMeshes?.[id] ?? []) {
        const mat = mesh.material;
        mat.userData.stock ??= { color: mat.color.clone(), map: mat.map };
        if (rgb) {
          mat.color.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace); // display values, as in load()
          mat.map = null;
        } else {
          mat.color.copy(mat.userData.stock.color);
          mat.map = mat.userData.stock.map;
        }
        mat.needsUpdate = true;
      }
    }
  }

  // The camera factor moves the policy camera (MuJoCo pos and wxyz quat, in its body's frame, which is the
  // world for agentview). null restores the stock pose from the scene file.
  setCameraPose(pos, quat) {
    this.camOverride = pos && quat ? { pos, quat } : null;
  }

  setLightScale(scale) {
    if (this.sceneData) this.setupLights(this.sceneData, scale);
  }

  setupCameras(scene) {
    const cam = scene.cameras.find((c) => c.name === "agentview") ?? scene.cameras[0];
    this.policyCamSpec = cam;
    this.policyCam = new THREE.PerspectiveCamera(cam ? cam.fovy : 45, this.camera.aspect, 0.01, 50);
  }

  setEpisode(poses, nbody) {
    this.poses = poses;
    this.nbody = nbody;
    this.setStep(0);
    // Frame the orbit camera on where things move: the robot and objects at step 0.
    const box = new THREE.Box3();
    for (let b = 1; b < nbody; b++) {
      const o = b * 7;
      const p = new THREE.Vector3(poses[o], poses[o + 1], poses[o + 2]);
      if (p.length() < 5) box.expandByPoint(p);
    }
    const c = box.getCenter(new THREE.Vector3());
    this.controls.target.copy(c);
    if (!this.framed) {
      this.camera.position.set(c.x + 1.25, c.y + 0.9, c.z + 0.85);
      this.framed = true;
    }
  }

  setStep(t) {
    if (!this.poses) return;
    const stride = this.nbody * 7;
    const base = t * stride;
    const P = this.poses;
    for (let b = 0; b < this.nbody; b++) {
      const o = base + b * 7;
      const body = this.bodies[b];
      body.position.set(P[o], P[o + 1], P[o + 2]);
      body.quaternion.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3]);
    }
    const cam = this.policyCamSpec;
    if (cam && this.policyCam) {
      const o = base + cam.body * 7;
      const bq = new THREE.Quaternion(P[o + 4], P[o + 5], P[o + 6], P[o + 3]);
      const cp = this.camOverride?.pos ?? cam.pos;
      const cq = this.camOverride?.quat ?? cam.quat;
      const pos = new THREE.Vector3(...cp).applyQuaternion(bq).add(new THREE.Vector3(P[o], P[o + 1], P[o + 2]));
      this.policyCam.position.copy(pos);
      this.policyCam.quaternion.copy(bq.multiply(mjQuat(cq)));
    }
  }

  setMode(mode) {
    this.mode = mode;
    this.controls.enabled = mode === "orbit";
  }
}
