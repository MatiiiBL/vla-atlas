"""A scanned room as a static background for LIBERO scenes (part C: the route, before Matías's own scan).

    convert_scan(glb, name)  ->  ~/vla-atlas-data/rooms/<name>/{room.obj, room.png, room.json}
    install_room(env, room)  ->  the next (hard) reset of a LIBERO env builds its scene inside the room

What the conversion does, and why:
- glTF is Y-up; MuJoCo is Z-up. The node transforms are applied, then Y-up becomes Z-up.
- Gravity: the scan is assumed gravity-aligned (phone scanners are: ARKit's world frame has Y up). The floor
  height is the lowest well-populated level of upward-facing triangles; it becomes z = 0.
- Yaw: walls are turned to the x/y axes, from the area-weighted histogram of horizontal normal directions
  (mod 90 degrees), and the room is centred on its bounding box.
- Collision: MuJoCo collides a mesh geom as its convex hull, so the scan is visual only (group 1,
  contype=conaffinity=0). Collision comes from boxes: the floor, four walls at the bounding box, and one box
  per piece of furniture, found as connected regions of a 5 cm height map that rise more than
  `furniture_min_h` above the floor (each box spans the region's extent, up to its 90th-percentile height).
  Walls are placed where the most wall-facing surface is, not at the bounding box: scans reach past their
  walls through doorways and windows.
  That is the "simple proxy" route; RoomPlan's own boxes would replace the height-map step for a real scan.
- Appearance: the scan's texture has the room's light baked in (its glTF material is unlit), so the MuJoCo
  material is mostly emissive and only weakly lit by LIBERO's lights.
"""
from __future__ import annotations

import io
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

import atlas.paths as P

ROOMS_DIR = P.DATA / "rooms"
COMPONENT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8, 5122: np.int16, 5120: np.int8}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


# ---------- GLB reading (enough for one-buffer scans: triangles, one base-colour texture) ----------
def read_glb(path: Path) -> dict[str, Any]:
    data = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2 binary")
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20:20 + jlen])
    blen, _ = struct.unpack_from("<II", data, 20 + jlen)
    binary = data[28 + jlen: 28 + jlen + blen]

    def view(i: int) -> bytes:
        v = gltf["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return binary[o: o + v["byteLength"]]

    def accessor(i: int) -> np.ndarray:
        a = gltf["accessors"][i]
        values = stored(a)
        if a.get("normalized"):  # integers that stand for 0..1 (unsigned) or -1..1 (signed), e.g. texture coordinates
            return np.maximum(values.astype(np.float32) / np.iinfo(values.dtype).max, -1.0)
        return values

    def stored(a: dict) -> np.ndarray:
        v = gltf["bufferViews"][a["bufferView"]]
        n, dt = NCOMP[a["type"]], np.dtype(COMPONENT[a["componentType"]])
        stride = v.get("byteStride", n * dt.itemsize)
        raw = view(a["bufferView"])[a.get("byteOffset", 0):]
        if stride == n * dt.itemsize:
            return np.frombuffer(raw, dt, a["count"] * n).reshape(a["count"], n).copy()
        rows = [np.frombuffer(raw, dt, n, k * stride) for k in range(a["count"])]
        return np.stack(rows)

    def node_matrix(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # column-major
        m = np.eye(4)
        if "scale" in node:
            m = np.diag([*node["scale"], 1.0]) @ m
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            rm = np.eye(4)
            rm[:3, :3] = r
            m = rm @ m
        if "translation" in node:
            m[:3, 3] += node["translation"]
        return m

    positions, normals, uvs, faces, offset = [], [], [], [], 0
    material = None

    def visit(i: int, parent: np.ndarray) -> None:
        nonlocal offset, material
        node = gltf["nodes"][i]
        world = parent @ node_matrix(node)
        if "mesh" in node:
            for prim in gltf["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                p = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                positions.append(p @ world[:3, :3].T + world[:3, 3])
                if "NORMAL" in prim["attributes"]:
                    nrm = accessor(prim["attributes"]["NORMAL"]).astype(np.float64) @ np.linalg.inv(world[:3, :3])
                    normals.append(nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12))
                uvs.append(accessor(prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in prim["attributes"]
                           else np.zeros((len(p), 2), np.float32))
                idx = accessor(prim["indices"]).reshape(-1, 3) if "indices" in prim else np.arange(len(p)).reshape(-1, 3)
                faces.append(idx.astype(np.int64) + offset)
                offset += len(p)
                if material is None and "material" in prim:
                    material = prim["material"]
        for c in node.get("children", []):
            visit(c, world)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    image = None
    if material is not None:
        tex = gltf["materials"][material].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if tex is not None:
            img = gltf["images"][gltf["textures"][tex["index"]]["source"]]
            image = Image.open(io.BytesIO(view(img["bufferView"]))).convert("RGB")
    P_ = np.concatenate(positions) @ Y_UP_TO_Z_UP.T
    N_ = np.concatenate(normals) @ Y_UP_TO_Z_UP.T if len(normals) == len(positions) else None
    return {"position": P_, "normal": N_, "uv": np.concatenate(uvs), "faces": np.concatenate(faces),
            "image": image, "asset": gltf.get("asset", {})}


# ---------- alignment, height map, proxies ----------
def _face_normals(Pz: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(Pz[F[:, 1]] - Pz[F[:, 0]], Pz[F[:, 2]] - Pz[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / a.clip(1e-12)[:, None], a / 2


def align(Pz: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """Floor height and the yaw that turns the walls to the axes."""
    fn, area = _face_normals(Pz, F)
    centroid_z = Pz[F].mean(axis=1)[:, 2]
    up = fn[:, 2] > 0.9
    hist, edges = np.histogram(centroid_z[up], bins=np.arange(Pz[:, 2].min() - 0.02, Pz[:, 2].max() + 0.02, 0.02),
                               weights=area[up])
    # lowest bin holding at least a quarter of the largest bin's upward-facing area: the floor
    k = int(np.argmax(hist >= 0.25 * hist.max()))
    floor_z = float(np.median(centroid_z[up & (centroid_z >= edges[k]) & (centroid_z < edges[k + 1])]))
    vertical = np.abs(fn[:, 2]) < 0.2
    ang = np.degrees(np.arctan2(fn[vertical, 1], fn[vertical, 0])) % 90.0
    h, e = np.histogram(ang, bins=180, range=(0, 90), weights=area[vertical])
    h = np.convolve(np.concatenate([h[-3:], h, h[:3]]), np.ones(7) / 7, mode="valid")  # circular smoothing
    # Clean walls fall into one or two bins, so the smoothed peak is a flat top several bins wide. Take its centre:
    # argmax is its first bin, up to 1.5 degrees low.
    first = last = int(np.argmax(h))
    top, n = h[first] * (1 - 1e-9), len(h)
    while last - first < n and h[(first - 1) % n] >= top:
        first -= 1
    while last - first < n and h[(last + 1) % n] >= top:
        last += 1
    yaw = 0.5 * ((first + last) / 2 % n) + 0.25  # bins are 0.5 degrees wide
    if yaw > 45:
        yaw -= 90
    return {"floor_z": floor_z, "wall_angle_deg": yaw}


def height_map(Pz: np.ndarray, F: np.ndarray, cell: float, max_h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Max height above the floor per cell, from points sampled on every triangle below max_h."""
    tri = Pz[F]
    # sample each triangle at its corners, edge midpoints and centroid (cells are larger than most triangles)
    samples = np.concatenate([tri.reshape(-1, 3), ((tri + np.roll(tri, 1, axis=1)) / 2).reshape(-1, 3),
                              tri.mean(axis=1)])
    samples = samples[samples[:, 2] < max_h]
    lo = Pz[:, :2].min(axis=0)
    shape = np.ceil((Pz[:, :2].max(axis=0) - lo) / cell).astype(int) + 1
    ij = np.floor((samples[:, :2] - lo) / cell).astype(int)
    hm = np.full(shape, -1.0)
    np.maximum.at(hm, (ij[:, 0], ij[:, 1]), samples[:, 2])
    return hm, lo, shape


def wall_planes(Pr: np.ndarray, F: np.ndarray) -> dict:
    """Wall positions along x and y: the strongest area-weighted peak of wall-facing surface in the outer
    40% on each side (a scan reaches past its walls through doors and windows, so the bounding box is not
    the room). Falls back to the bounding box where no wall was seen."""
    fn, area = _face_normals(Pr, F)
    cen = Pr[F].mean(axis=1)
    out, seen = {}, {}
    for ax, name in ((0, "x"), (1, "y")):
        sel = (np.abs(fn[:, ax]) > 0.9) & (cen[:, 2] > 0.3)
        lo, hi = float(Pr[:, ax].min()), float(Pr[:, ax].max())
        hist, edges = np.histogram(cen[sel, ax], bins=np.arange(lo, hi + 0.02, 0.02), weights=area[sel])
        mids = (edges[:-1] + edges[1:]) / 2
        span = hi - lo
        res = []
        for side in (mids < lo + 0.4 * span, mids > hi - 0.4 * span):
            h = np.where(side, hist, 0)
            k = int(np.argmax(h))
            # a wall: at least 0.5 m^2 of surface facing along this axis at that position
            res.append((float(mids[k]), bool(h[k] >= 0.5)))
        out[name] = [res[0][0] if res[0][1] else lo, res[1][0] if res[1][1] else hi]
        seen[name] = [res[0][1], res[1][1]]
    return {"x": [round(v, 4) for v in out["x"]], "y": [round(v, 4) for v in out["y"]], "seen": seen}


def furniture_boxes(hm: np.ndarray, lo: np.ndarray, cell: float, min_h: float, min_cells: int = 6) -> list[dict]:
    occupied = hm > min_h
    labels, n = ndimage.label(occupied)
    boxes = []
    for k in range(1, n + 1):
        cells = np.argwhere(labels == k)
        if len(cells) < min_cells:
            continue
        top = float(np.percentile(hm[labels == k], 90))
        (i0, j0), (i1, j1) = cells.min(axis=0), cells.max(axis=0) + 1
        x0, y0 = lo + np.array([i0, j0]) * cell
        x1, y1 = lo + np.array([i1, j1]) * cell
        boxes.append({"name": f"furniture{len(boxes)}", "center": [(x0 + x1) / 2, (y0 + y1) / 2, top / 2],
                      "half": [(x1 - x0) / 2, (y1 - y0) / 2, top / 2], "cells": int(len(cells))})
    return boxes


def convert_scan(glb: Path, name: str, out_root: Path = ROOMS_DIR, source: dict | None = None,
                 furniture_min_h: float = 0.15, wall_band: float = 0.15) -> dict:
    scan = read_glb(glb)
    Pz, F = scan["position"], scan["faces"]
    al = align(Pz, F)
    c, s = math.cos(math.radians(-al["wall_angle_deg"])), math.sin(math.radians(-al["wall_angle_deg"]))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Pr = Pz @ R.T
    Pr[:, 2] -= al["floor_z"]
    center = (Pr[:, :2].min(axis=0) + Pr[:, :2].max(axis=0)) / 2
    Pr[:, :2] -= center
    lo, hi = Pr.min(axis=0), Pr.max(axis=0)

    walls = wall_planes(Pr, F)
    cell = 0.05
    hm, hm_lo, _ = height_map(Pr, F, cell, max_h=2.0)
    # furniture: only cells at least `wall_band` inside the walls (the walls themselves rise there)
    xs = hm_lo[0] + (np.arange(hm.shape[0]) + 0.5) * cell
    ys = hm_lo[1] + (np.arange(hm.shape[1]) + 0.5) * cell
    inside = (((xs > walls["x"][0] + wall_band) & (xs < walls["x"][1] - wall_band))[:, None]
              & ((ys > walls["y"][0] + wall_band) & (ys < walls["y"][1] - wall_band))[None, :])
    boxes = furniture_boxes(np.where(inside, hm, -1.0), hm_lo, cell, furniture_min_h)
    t = 0.1
    height = float(hi[2])
    (x0, x1), (y0, y1) = walls["x"], walls["y"]
    statics = [
        {"name": "floor", "center": [0, 0, -t / 2], "half": [(hi[0] - lo[0]) / 2 + t, (hi[1] - lo[1]) / 2 + t, t / 2]},
        {"name": "wall_xneg", "center": [x0 - t / 2, (y0 + y1) / 2, height / 2], "half": [t / 2, (y1 - y0) / 2, height / 2]},
        {"name": "wall_xpos", "center": [x1 + t / 2, (y0 + y1) / 2, height / 2], "half": [t / 2, (y1 - y0) / 2, height / 2]},
        {"name": "wall_yneg", "center": [(x0 + x1) / 2, y0 - t / 2, height / 2], "half": [(x1 - x0) / 2, t / 2, height / 2]},
        {"name": "wall_ypos", "center": [(x0 + x1) / 2, y1 + t / 2, height / 2], "half": [(x1 - x0) / 2, t / 2, height / 2]},
    ]

    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    uv = scan["uv"].astype(np.float64)
    with open(out / "room.obj", "w") as f:
        f.write(f"# {name}: converted by atlas/room.py; z up, metres, floor at z=0\n")
        f.write("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in Pr))
        # glTF puts the uv origin at the image's top left, OBJ at the bottom left
        f.write("".join(f"vt {u:.5f} {1 - v:.5f}\n" for u, v in uv))
        f.write("".join(f"f {a}/{a} {b}/{b} {c_}/{c_}\n" for a, b, c_ in F + 1))
    if scan["image"] is not None:
        scan["image"].save(out / "room.png")
    info = {
        "name": name,
        "source": source or {},
        "glb_asset": scan["asset"],
        "triangles": int(len(F)),
        "vertices": int(len(Pz)),
        "texture": list(scan["image"].size) if scan["image"] is not None else None,
        "alignment": {**al, "center_xy_removed": center.round(4).tolist()},
        "bbox": {"min": lo.round(4).tolist(), "max": hi.round(4).tolist()},
        "walls": walls,
        "height_map": {"cell_m": cell, "origin": hm_lo.round(4).tolist(), "shape": list(hm.shape)},
        "collision": {"boxes": statics + boxes, "furniture_min_h": furniture_min_h, "wall_band_m": wall_band},
    }
    np.save(out / "height_map.npy", hm.astype(np.float32))
    (out / "room.json").write_text(json.dumps(info, indent=1))
    return info


# ---------- putting a room into a LIBERO scene ----------
# LIBERO's arena pieces the room replaces (its floor stays for collision, invisible).
LIBERO_WALLS = ("wall_leftcorner_visual", "wall_rightcorner_visual", "wall_left_visual", "wall_right_visual",
                "wall_rear_visual", "wall_front_visual")


def _s(v) -> str:
    return " ".join(f"{float(x):.5g}" for x in v)


def add_room_to_model(model, room_dir: Path, pose: dict, emission: float = 0.7, collision: str | None = None) -> None:
    """Edit a robosuite ManipulationTask before it is compiled: hide LIBERO's walls and floor, add the scan
    (visual only) and its collision proxy, under one static body at `pose` ({"pos": [x, y, z], "yaw_deg": a,
    "collision": ...}). collision="boxes": floor, walls and one box per furniture region; "heightfield": the
    5 cm height map as a MuJoCo hfield (follows seats and backs; overhangs become solid), plus the walls."""
    info = json.loads((room_dir / "room.json").read_text())
    collision = collision or pose.get("collision", "boxes")
    wb, asset = model.worldbody, model.asset
    for g in list(wb.findall("geom")):
        if g.get("name") in LIBERO_WALLS:
            wb.remove(g)
        elif g.get("name") == "floor":  # keep its collision, stop drawing it
            g.attrib.pop("material", None)
            g.set("rgba", "0 0 0 0")
    # a scan is not watertight: "shell" inertia avoids MuJoCo's volume check (the body is static anyway)
    ET.SubElement(asset, "mesh", name="room_scan", file=str(room_dir / "room.obj"), inertia="shell")
    if (room_dir / "room.png").exists():
        ET.SubElement(asset, "texture", name="room_tex", type="2d", file=str(room_dir / "room.png"))
        ET.SubElement(asset, "material", name="room_mat", texture="room_tex", emission=f"{emission:g}",
                      specular="0", shininess="0", reflectance="0")
    yaw = math.radians(pose.get("yaw_deg", 0.0))
    body = ET.SubElement(wb, "body", name="room", pos=_s(pose.get("pos", [0, 0, 0])),
                         quat=_s([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
    ET.SubElement(body, "geom", name="room_visual", type="mesh", mesh="room_scan", group="1", contype="0",
                  conaffinity="0", **({"material": "room_mat"} if (room_dir / "room.png").exists() else {}))
    boxes = info["collision"]["boxes"]
    if collision == "heightfield":
        hm = np.load(room_dir / "height_map.npy").clip(0.0, None)  # unsampled cells (-1) are floor
        cell, (ox, oy) = info["height_map"]["cell_m"], info["height_map"]["origin"]
        nx, ny = hm.shape
        top = float(hm.max())
        ET.SubElement(asset, "hfield", name="room_hfield", nrow=str(ny), ncol=str(nx),
                      size=_s([(nx - 1) * cell / 2, (ny - 1) * cell / 2, top, 0.05]),
                      # MuJoCo reads elevation rows like image rows: the first row is at +y (checked with mj_ray)
                      elevation=" ".join(f"{v / top:.4f}" for v in hm.T[::-1].ravel()))
        ET.SubElement(body, "geom", name="room_heightfield", type="hfield", hfield="room_hfield", group="0",
                      pos=_s([ox + cell / 2 + (nx - 1) * cell / 2, oy + cell / 2 + (ny - 1) * cell / 2, 0]),
                      rgba="0 0 0 0", friction="1 0.005 0.0001")
        boxes = [b for b in boxes if b["name"].startswith("wall")]
    elif collision != "boxes":
        raise ValueError(f"collision must be 'boxes' or 'heightfield', not {collision!r}")
    for b in boxes:
        ET.SubElement(body, "geom", name=f"room_{b['name']}", type="box", group="0", pos=_s(b["center"]),
                      size=_s(b["half"]), rgba="0 0 0 0", friction="1 0.005 0.0001")


def install_room(robosuite_env, name: str, pose: dict | None = None) -> None:
    """From the next (hard) reset on, build the env's scene inside room `name` (ROOMS_DIR/<name>), at `pose`
    or at the placement stored in its room.json."""
    room_dir = ROOMS_DIR / name
    pose = pose or json.loads((room_dir / "room.json").read_text())["placement"]
    original = robosuite_env._load_model

    def load_with_room():
        original()
        add_room_to_model(robosuite_env.model, room_dir, pose)

    robosuite_env._load_model = load_with_room
