"""Part C route test: a phone-scanned room as the background of a LIBERO scene.

  python scripts/room_test.py convert            # the pinned GLB (README.md, "Run it") -> ~/vla-atlas-data/rooms/<name>/ (OBJ, PNG, boxes)
  python scripts/room_test.py place --yaw -90 --table-at 0.23 -0.19   # store a placement, render previews
  python scripts/room_test.py drop               # collision check: free objects dropped onto the room
  python scripts/run_sweep.py --run-id room1-livingroom --factor background --levels 1 --init-states 0 1 2 3
  python scripts/room_test.py report             # pair with the stock episodes (same seeds) -> results/

Outputs go to ~/vla-atlas-data/rooms/<name>/ (not in git); `drop` and `place` also print what they measured.
"""
import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

import atlas.paths as P
from atlas import room

NAME = "living_room_1scanaday"
SOURCE = {
    "title": "Day 6: Living room - 1scanaday",
    "author": "Emm (edemaistre)",
    "url": "https://sketchfab.com/3d-models/day-6-living-room-1scanaday-0502edd28d574a0a856ac4c582a93029",
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "licence_checked": "Sketchfab API record api.sketchfab.com/v3/models/0502edd28d574a0a856ac4c582a93029 "
                       "(license.slug 'by', CC BY 4.0), and the GLB's own asset.extras, 2026-12-02",
    "capture": "iPhone 12 Pro LiDAR with 3D Scanner App (the author's description)",
    "download": "https://huggingface.co/datasets/allenai/objaverse/resolve/556637099bf4fa79ea7b239d0d9c328b8a2e9ac8/"
                "glbs/000-083/0502edd28d574a0a856ac4c582a93029.glb",
    "sha256": "856b379b7791cfcb7bd2f0de1b4f02bd3dc3c6f8f4d3dbf2a89126cdee92d972",
}
GLB = P.DATA / "room_test" / "source" / "living_room_1scanaday.glb"


def cmd_convert(a):
    if not GLB.exists():
        raise SystemExit(f"no scan at {GLB}; download it there (3.4 MB) from\n  {SOURCE['download']}")
    if hashlib.sha256(GLB.read_bytes()).hexdigest() != SOURCE["sha256"]:  # room.json will say it came from SOURCE
        raise SystemExit(f"{GLB} is not the pinned scan (its sha256 is not {SOURCE['sha256']}); download it again from\n"
                         f"  {SOURCE['download']}")
    info = room.convert_scan(GLB, NAME, source=SOURCE)
    print(json.dumps({k: info[k] for k in ("triangles", "vertices", "texture", "alignment", "bbox", "walls")}))
    for b in info["collision"]["boxes"]:
        print(b["name"], np.round(b["center"], 2).tolist(), np.round(b["half"], 2).tolist())


def cmd_place(a):
    """Store a placement: LIBERO's table centre (world 0, 0) lands on room point --table-at, turned by --yaw."""
    d = room.ROOMS_DIR / NAME
    info = json.loads((d / "room.json").read_text())
    th = math.radians(a.yaw)
    rx, ry = a.table_at
    pos = [-(math.cos(th) * rx - math.sin(th) * ry), -(math.sin(th) * rx + math.cos(th) * ry), 0.0]
    info["placement"] = {"pos": [round(v, 4) for v in pos], "yaw_deg": a.yaw, "table_at_room_xy": [rx, ry],
                         "collision": a.collision}
    (d / "room.json").write_text(json.dumps(info, indent=1))
    print("placement", info["placement"])

    from atlas import integration
    from atlas.sweep import SweepConfig, make_vector_env

    integration.register()
    cfg = SweepConfig(run_id="room-preview", factor="background", levels=[1.0])
    vec = make_vector_env(cfg, 1.0, a.init_state)
    vec.reset(seed=[1000])
    inner = vec._envs[0]
    sim = inner._env.sim
    tiles = [vec.render()[0]]  # the policy's own image (LIBERO's 180-degree turn included)
    for cam in ("frontview", "sideview"):
        tiles.append(np.ascontiguousarray(sim.render(width=360, height=360, camera_name=cam)[::-1]))
    m = inner.atlas_model()
    out = d / f"preview_yaw{a.yaw:g}.png"
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out)
    print("saved", out, "nbody", m.nbody, "ngeom", m.ngeom)
    vec.close()


def cmd_drop(a):
    """Drop free objects onto the room's collision boxes (no LIBERO, no robot) and see where they settle."""
    import mujoco

    d = room.ROOMS_DIR / NAME
    info = json.loads((d / "room.json").read_text())
    hm = np.load(d / "height_map.npy")
    hm_o, cell = np.array(info["height_map"]["origin"]), info["height_map"]["cell_m"]
    boxes = {b["name"]: b for b in info["collision"]["boxes"]}

    def top_of(name):
        b = boxes[name]
        return b["center"][2] + b["half"][2]

    # (label, xy in room coordinates, half-size): a cube, a bowl-sized flat cylinder, a ball
    drops = [("floor_cube", [0.5, 0.75], "box"), ("floor_ball", [-0.6, 0.7], "sphere")]
    for nm in ("furniture4", "furniture5", "furniture1"):  # sofa, coffee table, armchair in this scan
        if nm in boxes:
            drops.append((f"{nm}_cyl", boxes[nm]["center"][:2], "cylinder"))
    root = ET.Element("mujoco", model="room_drop")
    ET.SubElement(root, "option", timestep="0.002")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="0 0 2.4", dir="0 0 -1", diffuse="0.5 0.5 0.5")

    class _M:  # the minimal model interface add_room_to_model edits
        pass

    model = _M()
    model.worldbody, model.asset = wb, asset
    room.add_room_to_model(model, d, {"pos": [0, 0, 0], "yaw_deg": 0}, collision=a.collision)
    for label, xy, kind in drops:
        body = ET.SubElement(wb, "body", name=label, pos=f"{xy[0]} {xy[1]} 1.6")
        ET.SubElement(body, "freejoint")
        size = {"box": "0.04 0.04 0.04", "sphere": "0.04", "cylinder": "0.07 0.03"}[kind]
        ET.SubElement(body, "geom", type=kind, size=size, rgba="0.9 0.2 0.1 1", mass="0.2")
    ET.SubElement(wb, "camera", name="overview", pos="0 -1.2 2.3", xyaxes="1 0 0 0 0.8 0.6")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    dd = mujoco.MjData(m)
    for _ in range(int(2.5 / m.opt.timestep)):
        mujoco.mj_step(m, dd)
    rows = []
    for label, xy, kind in drops:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, label)
        z = float(dd.xpos[bid][2])
        half = {"box": 0.04, "sphere": 0.04, "cylinder": 0.03}[kind]
        proxy = (top_of(label[:-4]) if label.endswith("_cyl") else 0.0) if a.collision == "boxes" else None
        i, j = ((np.array(dd.xpos[bid][:2]) - hm_o) / cell).astype(int)
        scan_top = float(hm[i - 1:i + 2, j - 1:j + 2].max())  # the scan's surface around the object
        rows.append({"object": label, "collision": a.collision, "rest_bottom_z": round(z - half, 3),
                     "box_top_z": None if proxy is None else round(proxy, 3),
                     "scan_surface_z_3x3_max": round(scan_top, 3), "speed": round(float(np.linalg.norm(
                         dd.cvel[bid][3:])), 4)})
    for r in rows:
        print(r)
    try:
        with mujoco.Renderer(m, 480, 640) as rnd:
            rnd.update_scene(dd, camera="overview")
            Image.fromarray(rnd.render()).save(d / f"drop_{a.collision}.png")
            print("saved", d / f"drop_{a.collision}.png")
    except Exception as e:  # rendering is a nice-to-have here
        print("render skipped:", e)
    (d / f"drop_{a.collision}.json").write_text(json.dumps(rows, indent=1))


def cmd_report(a):
    """Pair each room episode with the stock episode of the same initial state and seed; write
    results/<run>/comparison.json and frames.jpg (first policy frame, stock above, room below)."""
    import subprocess

    from PIL import ImageDraw

    repo = Path(__file__).resolve().parents[1]
    runs = P.DATA / "runs"

    def load(run, level):
        out = {}
        for line in (runs / run / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e["level"] == level:
                meta = json.loads((runs / run / "episodes" / e["episode_id"] / "meta.json").read_text())
                out[(e["init_state"], e["seed"])] = meta
        return out

    room_eps, stock_eps = load(a.run, 1.0), load(a.stock_run, 1.0)  # stock: lighting x1.0

    def flips(meta):
        g = np.sign(np.array(meta["actions"])[:, 6])
        return int((g[1:] != g[:-1]).sum())

    rows = []
    for key in sorted(room_eps):
        r, s_ = room_eps[key], stock_eps.get(key)
        rows.append({"init_state": key[0], "seed": key[1],
                     "stock": None if s_ is None else {"success": s_["success"], "steps": s_["n_steps"],
                                                        "gripper_flips": flips(s_), "episode": s_["episode_id"]},
                     "room": {"success": r["success"], "steps": r["n_steps"], "gripper_flips": flips(r),
                              "episode": r["episode_id"], "wall_s": r["wall_s"]}})
    out = repo / "results" / a.run
    out.mkdir(parents=True, exist_ok=True)
    summary = {"run": a.run, "paired_with": f"{a.stock_run} (lighting 1.0 = stock scene, same seeds)",
               "room_successes": sum(x["room"]["success"] for x in rows),
               "stock_successes": sum(bool(x["stock"] and x["stock"]["success"]) for x in rows),
               "n": len(rows), "rows": rows}
    (out / "comparison.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    for x in rows:
        print(x["init_state"], x["seed"], "stock", x["stock"], "| room", x["room"])

    size = 180

    def first(run, ep):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(runs / run / "episodes" / ep / "agentview.mp4"),
                              "-frames:v", "1", "-vf", f"scale={size}:{size}", "-f", "rawvideo", "-pix_fmt",
                              "rgb24", "-"], capture_output=True, check=True).stdout
        return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(size, size, 3))

    pad, lab = 6, 20
    canvas = Image.new("RGB", (len(rows) * (size + pad) - pad, 2 * (size + lab)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, x in enumerate(rows):
        for j, (run, rec, name) in enumerate(((a.stock_run, x["stock"], "stock"), (a.run, x["room"], "room"))):
            if rec is None:
                continue
            canvas.paste(first(run, rec["episode"]), (i * (size + pad), j * (size + lab)))
            draw.text((i * (size + pad) + 2, j * (size + lab) + size + 4),
                      f"init {x['init_state']}, {name}: {'succeeded' if rec['success'] else 'failed'}", fill=(25, 25, 25))
    canvas.save(out / "frames.jpg", quality=88, optimize=True)
    print("wrote", out / "comparison.json", out / "frames.jpg")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    sub.add_parser("convert").set_defaults(fn=cmd_convert)
    pl = sub.add_parser("place")
    pl.add_argument("--yaw", type=float, required=True)
    pl.add_argument("--table-at", type=float, nargs=2, required=True)
    pl.add_argument("--init-state", type=int, default=0)
    pl.add_argument("--collision", choices=["boxes", "heightfield"], default="heightfield")
    pl.set_defaults(fn=cmd_place)
    dr = sub.add_parser("drop")
    dr.add_argument("--collision", choices=["boxes", "heightfield"], default="boxes")
    dr.set_defaults(fn=cmd_drop)
    rp = sub.add_parser("report")
    rp.add_argument("--run", default="room1-livingroom")
    rp.add_argument("--stock-run", default="slice1-lighting")
    rp.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
