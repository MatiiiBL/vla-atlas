"""An added in-path obstacle for the shield study (decided 2026-12-08: stock LIBERO-Spatial plus ONE added object).

Opt-in (SweepConfig.obstacle = "inpath"; default None leaves every scene stock). The object is a fixed body
(a box welded to the world, no joint): it adds no qpos/qvel, so LIBERO's recorded initial states still load
unchanged, and the arm cannot sweep it away. It is a top-level body named OBSTACLE_NAME, rendered (group 1)
and colliding (contype = conaffinity = 1), so atlas.safety.sim counts it as an obstacle: it gets segmentation
pixels, a depth-based sphere estimate and true-geometry distance/contact checks like the stock non-targets.

Placement (deterministic per task and initial state: computed from the object poses right after the initial
state is loaded, no randomness): on the table, on the straight line from the grasp target (LIBERO's
obj_of_interest[0], e.g. the black bowl) to the place target (obj_of_interest[1], the plate), at the point of
the free gap between their footprints nearest its middle that clears every object, its long horizontal side
across that line. Pilot 2026-12-08b
(unshielded, tasks 0-1): the carried bowl's centre moves on that line while the gripper is 1.0-1.09 m high
(table top 0.9), so a box rising to TOP_Z = 1.06 m stands in the transport path; it does not touch the
target, the place target or any other object at reset (CLEARANCE), and it is away from the grasp approach
(which comes from above the target). If the gap is too small (the target and the plate nearly touch, e.g.
task 0, whose gap is ~0) there is no in-path placement: `inpath_placement` returns None and the env raises,
so a scene list is checked before a pilot (scripts/safety_obstacle_check.py).

Footprints are horizontal circles: per body, max over its collision geoms of (horizontal distance from the
body origin + geom_rbound), a conservative bound.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

OBSTACLE_NAME = "atlas_obstacle"
KINDS = ("inpath",)
HALF_ALONG = 0.02  # m, half thickness along the target -> place line
HALF_ACROSS = 0.05  # m, half width across it
TOP_Z = 1.06  # m, world height of the box top (table top ~0.90)
CLEARANCE = 0.01  # m, minimum gap to every object's footprint at reset
RGBA = "0.85 0.35 0.1 1"
PARK = (0.0, 0.0, -2.0)  # below the floor until placed
TABLE_TOP = 0.90  # m, LIBERO-Spatial table top (table_collision, measured 2026-12-08; checked in place_obstacle)


@dataclass
class Footprint:
    name: str
    xy: np.ndarray
    r: float


def box_circle_gap(centre, yaw, half_along, half_across, xy, r) -> float:
    """Horizontal distance between a yawed rectangle (centre, yaw, half sides) and a circle (xy, r); < 0 if
    they overlap."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(xy, float) - np.asarray(centre, float)
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    q = np.abs(local) - np.array([half_along, half_across])
    outside = float(np.linalg.norm(np.maximum(q, 0.0)))
    inside = min(max(q[0], q[1]), 0.0)
    return outside + inside - r


def inpath_placement(target: Footprint, place: Footprint, others: list[Footprint],
                     half_along: float = HALF_ALONG, half_across: float = HALF_ACROSS,
                     clearance: float = CLEARANCE) -> dict | None:
    """Box centre (x, y) and yaw (rad, its 'along' axis on the target -> place line) in the middle of the
    free gap between the two footprints, or the nearest point to that middle on the line (5 mm steps) that
    stays `clearance` away from every footprint; None if there is none."""
    v = place.xy - target.xy
    dist = float(np.linalg.norm(v))
    if dist < 1e-9:
        return None
    u = v / dist
    gap = dist - target.r - place.r
    yaw = math.atan2(u[1], u[0])
    # candidates along the free gap, nearest to its middle first (5 mm steps); the first that clears all wins
    lo, hi = target.r + half_along, dist - place.r - half_along
    if hi < lo:
        return None
    mid = (lo + hi) / 2
    offsets = sorted(np.arange(lo, hi + 1e-9, 0.005), key=lambda s: (abs(s - mid), s))
    for s in offsets:
        centre = target.xy + u * s
        gaps = {f.name: box_circle_gap(centre, yaw, half_along, half_across, f.xy, f.r)
                for f in [target, place, *others]}
        if min(gaps.values()) >= clearance:
            return {"xy": centre, "yaw": yaw, "gap_m": gap, "along_m": float(s), "frac": float(s / dist),
                    "min_clearance_m": min(gaps.values()), "nearest": min(gaps, key=gaps.get)}
    return None


def add_obstacle_to_model(model) -> None:
    """Edit a robosuite ManipulationTask before compilation: one fixed box body, parked under the floor."""
    body = ET.SubElement(model.worldbody, "body", name=OBSTACLE_NAME, pos=" ".join(map(str, PARK)))
    hz = (TOP_Z - TABLE_TOP) / 2  # fixed at build: changing geom_size later would leave geom_aabb stale
    ET.SubElement(body, "geom", name=OBSTACLE_NAME + "_g", type="box", size=f"{HALF_ALONG} {HALF_ACROSS} {hz}",
                  group="1", contype="1", conaffinity="1", rgba=RGBA, friction="1 0.005 0.0001")


def install(robosuite_env) -> None:
    """From the next (hard) reset on, every model build includes the obstacle body (as atlas.room does)."""
    if getattr(robosuite_env, "_atlas_obstacle_installed", False):
        return
    original = robosuite_env._load_model

    def load_with_obstacle():
        original()
        add_obstacle_to_model(robosuite_env.model)

    robosuite_env._load_model = load_with_obstacle
    robosuite_env._atlas_obstacle_installed = True


def _top_bodies(model, data, of_interest):
    """Footprints of the target, the place target and every other free object (top-level, non-scene)."""
    import mujoco

    from atlas.safety.sim import SCENE_PREFIXES, _root_body

    fps: dict[int, list] = {}
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        b = _root_body(model, int(model.geom_bodyid[g]))
        if b == 0:
            continue
        fps.setdefault(b, []).append(g)
    out = {}
    for b, gs in fps.items():
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if name.startswith(SCENE_PREFIXES) or name == OBSTACLE_NAME:
            continue
        xy = data.xpos[b][:2].copy()
        r = max(float(np.linalg.norm(data.geom_xpos[g][:2] - xy)) + float(model.geom_rbound[g]) for g in gs)
        out[name] = Footprint(name, xy, r)
    target = place = None
    for name, f in out.items():
        if of_interest and (name == of_interest[0] or name.startswith(of_interest[0] + "_")):
            target = f
        elif len(of_interest) > 1 and (name == of_interest[1] or name.startswith(of_interest[1] + "_")):
            place = f
    others = [f for f in out.values() if f is not target and f is not place]
    return target, place, others


def table_top(model, data) -> float:
    import mujoco

    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
    if g < 0:
        from atlas import factors
        return factors.TABLE_Z
    return float(data.geom_xpos[g][2] + model.geom_size[g][2])


def place_obstacle(rs_env, of_interest: list[str], kind: str = "inpath") -> dict:
    """Move the installed obstacle to its in-path pose for the current (just loaded) scene; returns the
    placement record (for factor_info). Raises if this scene has no valid placement."""
    import mujoco

    from atlas.safety.sim import _model_data

    if kind not in KINDS:
        raise ValueError(f"obstacle must be one of {KINDS}, not {kind!r}")
    model, data = _model_data(rs_env)
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, OBSTACLE_NAME)
    if b < 0:
        raise RuntimeError("obstacle body missing: obstacle.install(env) must run before the reset")
    target, place, others = _top_bodies(model, data, of_interest)
    if target is None or place is None:
        raise RuntimeError(f"cannot find target/place bodies for obj_of_interest={of_interest}")
    p = inpath_placement(target, place, others)
    if p is None:
        raise RuntimeError(f"no in-path obstacle placement for this scene: target {target.name} and place "
                           f"{place.name} are {np.linalg.norm(place.xy - target.xy):.3f} m apart "
                           f"(footprints {target.r:.3f} + {place.r:.3f} m)")
    z0 = table_top(model, data)
    if abs(z0 - TABLE_TOP) > 0.005:
        raise RuntimeError(f"table top at {z0:.3f} m, the obstacle is sized for {TABLE_TOP} m")
    g = int(np.where(model.geom_bodyid == b)[0][0])
    hz = float(model.geom_size[g][2])
    model.body_pos[b] = [p["xy"][0], p["xy"][1], z0 + hz + 1e-4]
    model.body_quat[b] = [math.cos(p["yaw"] / 2), 0, 0, math.sin(p["yaw"] / 2)]
    mujoco.mj_forward(model, data)
    return {"kind": kind, "body": OBSTACLE_NAME, "pos": np.round(model.body_pos[b], 4).tolist(),
            "yaw_deg": round(math.degrees(p["yaw"]), 2), "half_size": np.round(model.geom_size[g], 4).tolist(),
            "target": target.name, "place": place.name, "gap_m": round(p["gap_m"], 4),
            "along_m": round(p["along_m"], 4), "frac": round(p["frac"], 3),
            "min_clearance_m": round(p["min_clearance_m"], 4), "nearest": p["nearest"]}
