"""Export a compiled MuJoCo model's visual geometry for the browser replay.

Output, in one directory:
  scene.json    bodies, visual geoms (type, size, local pose, material),
                materials, lights, cameras, and where each mesh is in meshes.bin
  meshes.bin    per mesh: float32 positions (3), normals (3), uvs (2, if any),
                then uint32 triangle indices; identical meshes are stored once
  tex_<i>.png   the 2D textures the visual materials use

The replay moves bodies, not geoms: an episode stores each body's world pose
per step (poses.npy, see atlas/sweep.py) and the viewer places geoms at their fixed
offsets inside their body. Quaternions are MuJoCo's (w, x, y, z).

Visual geoms are the ones a camera draws: robosuite puts them in group 1,
collision-only geoms in group 0; anything with alpha 0 is skipped too.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

GEOM_TYPES = {
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}
VISUAL_GROUPS = (1,)
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], np.float32)  # a geom with any other colour is drawn in it, material or not
TEXROLE_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)


def _name(m: mujoco.MjModel, obj: mujoco.mjtObj, i: int) -> str:
    return mujoco.mj_id2name(m, obj, i) or ""


def _r(a, nd=5) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def _texture_png(m: mujoco.MjModel, t: int, path: Path, max_side: int = 512) -> dict:
    w, h, c = int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_nchannel[t])
    adr = int(m.tex_adr[t])
    data = np.asarray(m.tex_data[adr: adr + w * h * c], dtype=np.uint8).reshape(h, w, c)
    img = Image.fromarray(data[..., :3] if c >= 3 else data[..., 0])
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    img.save(path, optimize=True)
    mean = data[..., :3].reshape(-1, 3).mean(0) / 255.0 if c >= 3 else np.repeat(data.mean() / 255.0, 3)
    return {"file": path.name, "width": img.width, "height": img.height, "mean_rgb": _r(mean, 4)}


def _mesh_arrays(m: mujoco.MjModel, k: int) -> dict[str, np.ndarray]:
    """Indexed triangles. MuJoCo indexes positions, normals and uvs separately per face corner;
    each distinct (position, normal, uv) triple becomes one vertex here."""
    vadr, fadr, fnum = int(m.mesh_vertadr[k]), int(m.mesh_faceadr[k]), int(m.mesh_facenum[k])
    corners = [np.asarray(m.mesh_face[fadr: fadr + fnum]).reshape(-1)]
    nnum, tnum = int(m.mesh_normalnum[k]), int(m.mesh_texcoordnum[k])
    if nnum:
        corners.append(np.asarray(m.mesh_facenormal[fadr: fadr + fnum]).reshape(-1))
    if tnum:
        corners.append(np.asarray(m.mesh_facetexcoord[fadr: fadr + fnum]).reshape(-1))
    keys = np.stack(corners, axis=1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    verts = np.asarray(m.mesh_vert[vadr: vadr + int(m.mesh_vertnum[k])])
    out = {"position": verts[uniq[:, 0]].astype(np.float32)}
    col = 1
    if nnum:
        nadr = int(m.mesh_normaladr[k])
        out["normal"] = np.asarray(m.mesh_normal[nadr: nadr + nnum])[uniq[:, col]].astype(np.float32)
        col += 1
    if tnum:
        tadr = int(m.mesh_texcoordadr[k])
        out["uv"] = np.asarray(m.mesh_texcoord[tadr: tadr + tnum])[uniq[:, col]].astype(np.float32)
    out["index"] = inverse.reshape(-1).astype(np.uint32)
    return out


def export_scene(m: mujoco.MjModel, out_dir: Path, stock: bool = False) -> dict:
    """stock=True records that the model had no factor applied (the sweep exports it that way)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    geoms, used_meshes, used_mats = [], set(), set()
    for g in range(m.ngeom):
        gtype = GEOM_TYPES.get(int(m.geom_type[g]))
        if gtype is None or int(m.geom_group[g]) not in VISUAL_GROUPS:
            continue
        mat = int(m.geom_matid[g])
        own = mat < 0 or not np.array_equal(m.geom_rgba[g], DEFAULT_RGBA)
        if (m.geom_rgba[g] if own else m.mat_rgba[mat])[3] <= 0.0:
            continue
        geom = {
            "name": _name(m, mujoco.mjtObj.mjOBJ_GEOM, g),
            "body": int(m.geom_bodyid[g]),
            "type": gtype,
            "size": _r(m.geom_size[g]),
            "pos": _r(m.geom_pos[g]),
            "quat": _r(m.geom_quat[g]),
            "material": mat,
            "rgba": _r(m.geom_rgba[g], 4),
        }
        if gtype == "mesh":
            geom["mesh"] = int(m.geom_dataid[g])
            used_meshes.add(geom["mesh"])
        if mat >= 0:
            used_mats.add(mat)
        geoms.append(geom)

    textures, materials = {}, {}
    for mat in sorted(used_mats):
        texids = np.atleast_1d(m.mat_texid[mat])
        tex = int(texids[TEXROLE_RGB]) if texids.size > TEXROLE_RGB else int(texids[0])
        entry = {
            "name": _name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat),
            "rgba": _r(m.mat_rgba[mat], 4),
            "specular": round(float(m.mat_specular[mat]), 4),
            "shininess": round(float(m.mat_shininess[mat]), 4),
            "texrepeat": _r(m.mat_texrepeat[mat], 4),
            "texuniform": bool(m.mat_texuniform[mat]),
            "texture": None,
        }
        if tex >= 0:
            # Mean colour of any texture (cube ones included): the viewer's fallback tint.
            w, h, c = int(m.tex_width[tex]), int(m.tex_height[tex]), int(m.tex_nchannel[tex])
            px = np.asarray(m.tex_data[int(m.tex_adr[tex]): int(m.tex_adr[tex]) + w * h * c]).reshape(-1, c)
            entry["mean_rgb"] = _r(px[:, :3].mean(0) / 255.0 if c >= 3 else np.repeat(px.mean() / 255.0, 3), 4)
        if tex >= 0 and int(m.tex_type[tex]) == int(mujoco.mjtTexture.mjTEXTURE_2D):
            if tex not in textures:
                textures[tex] = _texture_png(m, tex, out_dir / f"tex_{tex}.png")
            entry["texture"] = tex
        materials[mat] = entry

    chunks, meshes, offset, seen = [], {}, 0, {}
    for k in sorted(used_meshes):
        arrays = _mesh_arrays(m, k)
        digest = hash(b"".join(a.tobytes() for a in arrays.values()))
        name = _name(m, mujoco.mjtObj.mjOBJ_MESH, k)
        if digest in seen:  # identical mesh data (e.g. two copies of one object): store once
            meshes[k] = dict(meshes[seen[digest]], name=name)
            continue
        seen[digest] = k
        layout = {"name": name, "count": int(arrays["index"].size), "vertices": int(arrays["position"].shape[0])}
        for key in ("position", "normal", "uv", "index"):
            if key in arrays:
                a = np.ascontiguousarray(arrays[key])
                layout[key] = {"offset": offset, "length": int(a.size)}
                chunks.append(a.tobytes())
                offset += a.nbytes
        meshes[k] = layout
    (out_dir / "meshes.bin").write_bytes(b"".join(chunks))

    bodies = [
        {"name": _name(m, mujoco.mjtObj.mjOBJ_BODY, b), "parent": int(m.body_parentid[b])}
        for b in range(m.nbody)
    ]
    lights = [
        {
            "name": _name(m, mujoco.mjtObj.mjOBJ_LIGHT, i),
            "pos": _r(m.light_pos[i]),
            "dir": _r(m.light_dir[i]),
            "diffuse": _r(m.light_diffuse[i], 4),
            "ambient": _r(m.light_ambient[i], 4),
            "directional": bool(m.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
            if hasattr(m, "light_type") else bool(m.light_directional[i]),
            "body": int(m.light_bodyid[i]),
        }
        for i in range(m.nlight)
    ]
    cameras = [
        {
            "name": _name(m, mujoco.mjtObj.mjOBJ_CAMERA, i),
            "body": int(m.cam_bodyid[i]),
            "pos": _r(m.cam_pos[i]),
            "quat": _r(m.cam_quat[i]),
            "fovy": round(float(m.cam_fovy[i]), 3),
        }
        for i in range(m.ncam)
    ]
    scene = {
        "format": "vla-atlas-scene/1",
        "stock": stock,
        "bodies": bodies,
        "geoms": geoms,
        "materials": {str(k): v for k, v in materials.items()},
        "textures": {str(k): v for k, v in textures.items()},
        "meshes": {str(k): v for k, v in meshes.items()},
        "lights": lights,
        "headlight": {
            "ambient": _r(m.vis.headlight.ambient, 4),
            "diffuse": _r(m.vis.headlight.diffuse, 4),
        },
        "cameras": cameras,
        "meshes_bytes": offset,
    }
    (out_dir / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    return scene
