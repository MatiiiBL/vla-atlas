// Packs a raw scene export (atlas/export_scene.py: scene.json + meshes.bin + tex_*.png) for the web.
//
//   node tools/pack-scene.mjs RAW_DIR OUT_DIR [--frame frame.json] [--angle 0.00025] [--min-error 0.0001]
//
// Per mesh:
//   1. normals: meshes stored with flat per-face normals (MuJoCo renders the robot, the cookie box and
//      the ramekin that way, finely tessellated) get smooth normals with a 35 degree crease instead, so
//      that simplification does not turn fine facets into coarse ones; smooth meshes keep their normals;
//   2. weld identical vertices, then simplify with meshoptimizer up to an absolute error that grows with
//      the mesh's distance from the policy camera (`--angle` radians; with --frame), so far objects get
//      simpler geometry; without --frame every mesh gets --min-error;
//   3. quantize (positions to the mesh's bounding box, normals octahedral 8-bit, uvs to their range) and
//      encode with meshoptimizer's vertex/index codecs (EXT_meshopt_compression's codec, decoded in the
//      browser by meshoptimizer's decoder).
// Textures: identical images are stored once; photographic ones are re-encoded as JPEG (ffmpeg) when
// that is smaller than the PNG.
//
// --frame is a JSON file {"poses": [[x, y, z, qw, qx, qy, qz], ...]}: every body's world pose at the
// first step of an episode, from which mesh-to-camera distances are measured.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync, copyFileSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { MeshoptSimplifier } from "meshoptimizer/simplifier";

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const [RAW, OUT] = args.filter((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--")));
if (!RAW || !OUT) {
  console.error("usage: node tools/pack-scene.mjs RAW_DIR OUT_DIR [--frame frame.json] [--angle rad] [--min-error m]");
  process.exit(2);
}
const ANGLE = Number(opt("--angle", "0.00025")); // radians of view per unit distance (~0.2 px at 1000 px, 45 deg)
const MIN_ERROR = Number(opt("--min-error", "0.0001")); // metres
const MAX_ERROR = Number(opt("--max-error", "0.003")); // metres
const CREASE_COS = Math.cos((35 * Math.PI) / 180);
const VERTEX_CODEC_VERSION = 1;

await MeshoptEncoder.ready;
await MeshoptSimplifier.ready;

const scene = JSON.parse(readFileSync(join(RAW, "scene.json"), "utf8"));
const bin = readFileSync(join(RAW, "meshes.bin"));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const f32 = (spec) => new Float32Array(buffer, spec.offset, spec.length);
const u32 = (spec) => new Uint32Array(buffer, spec.offset, spec.length);

// ---------- world-space distances from the policy camera ----------
function quatRotate(q, v) {
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
function worldPoint(pose, local) {
  const r = quatRotate(pose.slice(3, 7), local);
  return [pose[0] + r[0], pose[1] + r[1], pose[2] + r[2]];
}
const meshDistance = {};
const framePath = opt("--frame", null);
if (framePath) {
  const poses = JSON.parse(readFileSync(framePath, "utf8")).poses;
  const cam = scene.cameras.find((c) => c.name === "agentview") ?? scene.cameras[0];
  const camPos = worldPoint(poses[cam.body], cam.pos);
  for (const g of scene.geoms) {
    if (g.type !== "mesh") continue;
    const p = worldPoint(poses[g.body], g.pos);
    const d = Math.hypot(p[0] - camPos[0], p[1] - camPos[1], p[2] - camPos[2]);
    meshDistance[g.mesh] = Math.min(meshDistance[g.mesh] ?? Infinity, d);
  }
}

// ---------- geometry helpers ----------
function faceNormals(P, I) {
  const nf = I.length / 3;
  const FN = new Float64Array(nf * 3);
  const area = new Float64Array(nf);
  for (let f = 0; f < nf; f++) {
    const a = I[3 * f], b = I[3 * f + 1], c = I[3 * f + 2];
    const ux = P[3 * b] - P[3 * a], uy = P[3 * b + 1] - P[3 * a + 1], uz = P[3 * b + 2] - P[3 * a + 2];
    const vx = P[3 * c] - P[3 * a], vy = P[3 * c + 1] - P[3 * a + 1], vz = P[3 * c + 2] - P[3 * a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz);
    area[f] = l / 2;
    if (l > 0) FN.set([nx / l, ny / l, nz / l], 3 * f);
  }
  return { FN, area };
}

const posKey = (P, v) => `${Math.round(P[3 * v] * 1e6)},${Math.round(P[3 * v + 1] * 1e6)},${Math.round(P[3 * v + 2] * 1e6)}`;

// Fraction of triangle corners whose normal equals the face's own normal: ~1 for flat-shaded meshes.
function flatFraction(P, N, I) {
  const { FN } = faceNormals(P, I);
  let flat = 0;
  for (let k = 0; k < I.length; k++) {
    const f = Math.floor(k / 3), v = I[k];
    const c = N[3 * v] * FN[3 * f] + N[3 * v + 1] * FN[3 * f + 1] + N[3 * v + 2] * FN[3 * f + 2];
    if (c > 0.9995) flat++;
  }
  return flat / I.length;
}

// Per-corner smooth normals: area-weighted mean of the face normals around the corner's position,
// over the faces within the crease angle of the corner's own face. Returns unindexed corner normals.
function creasedCornerNormals(P, I) {
  const { FN, area } = faceNormals(P, I);
  const groups = new Map();
  for (let k = 0; k < I.length; k++) {
    const key = posKey(P, I[k]);
    let g = groups.get(key);
    if (!g) groups.set(key, (g = []));
    g.push(Math.floor(k / 3));
  }
  const CN = new Float32Array(I.length * 3);
  for (let k = 0; k < I.length; k++) {
    const f = Math.floor(k / 3);
    const faces = groups.get(posKey(P, I[k]));
    let x = 0, y = 0, z = 0;
    for (const h of faces) {
      const c = FN[3 * f] * FN[3 * h] + FN[3 * f + 1] * FN[3 * h + 1] + FN[3 * f + 2] * FN[3 * h + 2];
      if (c >= CREASE_COS) {
        x += FN[3 * h] * area[h];
        y += FN[3 * h + 1] * area[h];
        z += FN[3 * h + 2] * area[h];
      }
    }
    const l = Math.hypot(x, y, z) || 1;
    CN.set([x / l, y / l, z / l], 3 * k);
  }
  return CN;
}

// Unindexed corners (position, normal, uv) -> welded indexed vertices.
function weld(P, N, U, I, cornerN) {
  const map = new Map();
  const pos = [], nor = [], uv = [], idx = new Uint32Array(I.length);
  for (let k = 0; k < I.length; k++) {
    const v = I[k];
    const n = cornerN ? [cornerN[3 * k], cornerN[3 * k + 1], cornerN[3 * k + 2]] : N ? [N[3 * v], N[3 * v + 1], N[3 * v + 2]] : null;
    const t = U ? [U[2 * v], U[2 * v + 1]] : null;
    let key = posKey(P, v);
    if (n) key += `|${Math.round(n[0] * 1e3)},${Math.round(n[1] * 1e3)},${Math.round(n[2] * 1e3)}`;
    if (t) key += `|${Math.round(t[0] * 1e5)},${Math.round(t[1] * 1e5)}`;
    let id = map.get(key);
    if (id === undefined) {
      id = pos.length / 3;
      map.set(key, id);
      pos.push(P[3 * v], P[3 * v + 1], P[3 * v + 2]);
      if (n) nor.push(...n);
      if (t) uv.push(...t);
    }
    idx[k] = id;
  }
  // drop triangles that welding made degenerate
  const keep = [];
  for (let f = 0; f < idx.length; f += 3) {
    const a = idx[f], b = idx[f + 1], c = idx[f + 2];
    if (a !== b && b !== c && a !== c) keep.push(a, b, c);
  }
  return {
    P: new Float32Array(pos),
    N: nor.length ? new Float32Array(nor) : null,
    U: uv.length ? new Float32Array(uv) : null,
    I: new Uint32Array(keep),
  };
}

// ---------- quantization + encoding ----------
const chunks = [];
let offset = 0;
function push(bytes) {
  const spec = { offset, length: bytes.length };
  chunks.push(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  offset += bytes.length;
  return spec;
}
const bitsFor = (range, step) => Math.max(8, Math.min(16, Math.ceil(Math.log2(range / step + 1))));

function encodeMesh(m, error) {
  const n = m.P.length / 3;
  // positions: uint16 x4 (w unused), one scale for all axes
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) {
    lo[a] = Math.min(lo[a], m.P[3 * v + a]);
    hi[a] = Math.max(hi[a], m.P[3 * v + a]);
  }
  const extent = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1e-6;
  const pbits = bitsFor(extent, error / 4);
  const pmax = 2 ** pbits - 1;
  const q = new Uint16Array(n * 4);
  for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) q[4 * v + a] = Math.round(((m.P[3 * v + a] - lo[a]) / extent) * pmax);
  const out = {
    vertices: n,
    count: m.I.length,
    position: { ...push(MeshoptEncoder.encodeVertexBufferLevel(new Uint8Array(q.buffer), n, 8, 2, VERTEX_CODEC_VERSION)),
      stride: 8, bits: pbits, min: lo.map((x) => +x.toFixed(7)), scale: extent / pmax },
  };
  if (m.N) {
    const src = new Float32Array(n * 4);
    for (let v = 0; v < n; v++) src.set([m.N[3 * v], m.N[3 * v + 1], m.N[3 * v + 2], 0], 4 * v);
    const oct = MeshoptEncoder.encodeFilterOct(src, n, 4, 8);
    out.normal = { ...push(MeshoptEncoder.encodeVertexBufferLevel(oct, n, 4, 2, VERTEX_CODEC_VERSION)), stride: 4, filter: "OCTAHEDRAL" };
  }
  if (m.U) {
    const ulo = [Infinity, Infinity], uhi = [-Infinity, -Infinity];
    for (let v = 0; v < n; v++) for (let a = 0; a < 2; a++) {
      ulo[a] = Math.min(ulo[a], m.U[2 * v + a]);
      uhi[a] = Math.max(uhi[a], m.U[2 * v + a]);
    }
    const range = Math.max(uhi[0] - ulo[0], uhi[1] - ulo[1]) || 1e-6;
    const ubits = bitsFor(range, 1 / 4096); // 1/8 texel of a 512 px texture
    const umax = 2 ** ubits - 1;
    const qu = new Uint16Array(n * 2);
    for (let v = 0; v < n; v++) for (let a = 0; a < 2; a++) qu[2 * v + a] = Math.round(((m.U[2 * v + a] - ulo[a]) / range) * umax);
    out.uv = { ...push(MeshoptEncoder.encodeVertexBufferLevel(new Uint8Array(qu.buffer), n, 4, 2, VERTEX_CODEC_VERSION)),
      stride: 4, bits: ubits, min: ulo.map((x) => +x.toFixed(7)), scale: range / umax };
  }
  const isize = n <= 65535 ? 2 : 4;
  const ib = isize === 2 ? new Uint16Array(m.I) : m.I;
  out.index = { ...push(MeshoptEncoder.encodeIndexBuffer(new Uint8Array(ib.buffer, ib.byteOffset, ib.byteLength), m.I.length, isize)), size: isize };
  return out;
}

// ---------- meshes ----------
const packed = {};
const byOffset = {};
const report = [];
for (const [id, layout] of Object.entries(scene.meshes)) {
  const k = layout.position.offset;
  if (byOffset[k]) {
    packed[id] = { ...packed[byOffset[k]], name: layout.name };
    continue;
  }
  byOffset[k] = id;
  const P = f32(layout.position);
  const N = layout.normal ? f32(layout.normal) : null;
  const U = layout.uv ? f32(layout.uv) : null;
  const I = u32(layout.index);
  const flat = N ? flatFraction(P, N, I) : 1;
  const cornerN = flat > 0.9 ? creasedCornerNormals(P, I) : null;
  let m = weld(P, N, U, I, cornerN);
  const dist = meshDistance[id];
  const error = dist === undefined ? MIN_ERROR : Math.min(MAX_ERROR, Math.max(MIN_ERROR, ANGLE * dist));
  const [simplified] = MeshoptSimplifier.simplify(m.I, m.P, 3, 0, error, ["ErrorAbsolute"]);
  m.I = simplified;
  // vertex cache + fetch order (also drops vertices simplification left unused)
  const [remap, unique] = MeshoptEncoder.reorderMesh(m.I, true, false);
  const pick = (src, w) => {
    if (!src) return null;
    const dst = new Float32Array(unique * w);
    for (let v = 0; v < remap.length; v++) if (remap[v] !== 0xffffffff) for (let a = 0; a < w; a++) dst[remap[v] * w + a] = src[v * w + a];
    return dst;
  };
  m = { P: pick(m.P, 3), N: pick(m.N, 3), U: pick(m.U, 2), I: m.I };
  const enc = encodeMesh(m, error);
  packed[id] = { name: layout.name, ...enc, source_triangles: layout.count / 3, error_m: +error.toPrecision(3),
    normals: cornerN ? "creased (source was flat-shaded)" : N ? "source" : "none" };
  report.push({ name: layout.name, dist: dist === undefined ? null : +dist.toFixed(2), error_mm: +(error * 1e3).toFixed(3),
    tris: [layout.count / 3, m.I.length / 3], bytes: Object.values(enc).reduce((s, x) => s + (x?.length ?? 0), 0) });
}

// ---------- textures ----------
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
const textures = {};
const byHash = {};
for (const [id, t] of Object.entries(scene.textures)) {
  const src = join(RAW, t.file);
  const hash = createHash("sha256").update(readFileSync(src)).digest("hex").slice(0, 12);
  if (!byHash[hash]) {
    const jpg = join(OUT, `tex_${hash}.jpg`);
    execFileSync("ffmpeg", ["-v", "error", "-y", "-i", src, "-q:v", "3", jpg]);
    if (statSync(jpg).size < 0.8 * statSync(src).size) byHash[hash] = `tex_${hash}.jpg`;
    else {
      rmSync(jpg);
      copyFileSync(src, join(OUT, `tex_${hash}.png`));
      byHash[hash] = `tex_${hash}.png`;
    }
  }
  textures[id] = { ...t, file: byHash[hash] };
}

const meshBytes = Buffer.concat(chunks);
writeFileSync(join(OUT, "meshes.bin"), meshBytes);
const out = {
  ...scene,
  format: "vla-atlas-scene/2",
  meshes: packed,
  textures,
  meshes_bytes: meshBytes.length,
  packing: {
    tool: "viewer/tools/pack-scene.mjs (meshoptimizer 1.3.0)",
    vertex_codec_version: VERTEX_CODEC_VERSION,
    error: framePath ? { angle_rad: ANGLE, min_m: MIN_ERROR, max_m: MAX_ERROR, from: "agentview camera" } : { fixed_m: MIN_ERROR },
  },
};
writeFileSync(join(OUT, "scene.json"), JSON.stringify(out));
const tris = report.reduce((s, r) => [s[0] + r.tris[0], s[1] + r.tris[1]], [0, 0]);
console.log(JSON.stringify({ out: OUT, meshes_bin: meshBytes.length, textures: Object.keys(byHash).length, triangles: tris,
  meshes: report.sort((a, b) => b.bytes - a.bytes) }));
