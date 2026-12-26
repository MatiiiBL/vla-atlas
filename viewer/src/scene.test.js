import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { Replay, drawnColour, textureTransform } from "./scene.js";

const hex = (r, g, b) => new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace).getHexString();

test("the recoloured bowl is drawn in the colour MuJoCo gives it, and restored", () => {
  // MuJoCo writes rgba to the image as it is, so its numbers are display (sRGB) values, as load() reads them.
  const material = new THREE.MeshStandardMaterial({ color: 0x202020 });
  const replay = Object.assign(Object.create(Replay.prototype), { matMeshes: { 3: [{ material }] } });
  replay.setMaterialColour([3], [0.1, 0.55, 0.12]);
  assert.equal(material.color.getHexString(), hex(0.1, 0.55, 0.12));
  replay.setMaterialColour([3], null);
  assert.equal(material.color.getHexString(), "202020");
});

// Where MuJoCo samples a 2D texture at local (x, y) of a plane or a box's top: s = R x / width - 1/2, and t the
// other way up, with R repeats across the geom: texrepeat, or texrepeat x half-size when texuniform.
function check(size, material, R, type = "plane") {
  const { repeat, offset } = textureTransform({ type, size }, material);
  for (const [x, y] of [[-1, 1], [1, 1], [0.3, -0.7]]) {
    const u = (x + 1) / 2, v = (y + 1) / 2; // three's own uv there
    const s = u * repeat[0] + offset[0], t = v * repeat[1] + offset[1];
    assert.ok(Math.abs(s - ((R[0] * x) / 2 - 0.5)) < 1e-9, `s at ${x},${y}`);
    assert.ok(Math.abs(t - ((-R[1] * y) / 2 - 0.5)) < 1e-9, `t at ${x},${y}`);
  }
}

test("a texture on a plane or box is the way up MuJoCo draws it, as often as it does", () => {
  check([3, 2, 0.1], { texrepeat: [2, 2], texuniform: true }, [6, 4]); // robosuite's floor: it was 12 x 8
  check([0.4, 0.2, 0.1], { texrepeat: [1, 3], texuniform: false }, [1, 3]);
  check([0, 0, 0.1], { texrepeat: [2, 2], texuniform: true }, [20, 20]); // an unbounded plane is drawn 20 m wide
  check([0.1, 0, 0], { texrepeat: [2, 2], texuniform: true }, [0.2, 0.2], "sphere"); // one size, the radius: not unbounded
});

test("a geom's own colour wins over its material's, as in MuJoCo", () => {
  const white = { rgba: [1, 1, 1, 1] };
  assert.deepEqual(drawnColour({ rgba: [0.9, 0.1, 0.1, 1] }, white), [0.9, 0.1, 0.1, 1]);
  assert.deepEqual(drawnColour({ rgba: [0.5, 0.5, 0.5, 1] }, white), white.rgba);
  assert.deepEqual(drawnColour({ rgba: [0.5, 0.5, 0.5, 1] }, undefined), [0.5, 0.5, 0.5, 1]);
});

test("a scene that arrives late does not replace the same scene, already shown", async (t) => {
  const scene = { format: "vla-atlas-scene/2", textures: {}, materials: {}, meshes: {}, geoms: [], bodies: [{}], lights: [], cameras: [] };
  const waiting = []; // scene.json requests, answered by hand
  t.mock.method(globalThis, "fetch", (url) => url.endsWith("meshes.bin")
    ? Promise.resolve({ arrayBuffer: async () => new ArrayBuffer(0) })
    : new Promise((ok) => waiting.push(() => ok({ json: async () => scene }))));
  const replay = Object.assign(Object.create(Replay.prototype), { root: new THREE.Group(), lights: [], setupCameras() {} });
  const loads = ["b", "c", "b"].map((url) => replay.load(url));
  waiting[2]();
  await loads[2];
  replay.poses = "the episode on screen";
  waiting[1]();
  waiting[0]();
  await Promise.all(loads);
  assert.equal(replay.loadedUrl, "b");
  assert.equal(replay.poses, "the episode on screen");
});
