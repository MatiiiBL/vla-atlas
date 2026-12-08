"""The MuJoCo side of the closed-loop shield: obstacle estimate at reset, per-step shield and safety monitor.

Unlike the rest of atlas/safety this imports MuJoCo (lazily, inside functions), so it is only used inside a
LIBERO env (atlas.integration.SceneLiberoEnv with a `shield` setting).

Per episode:
- at reset (after the scene factor), render depth + segmentation from the stock agentview camera (the policy's
  image is NOT perturbed), back-project each obstacle's pixels through extrinsics the shield wrongly believes:
  the true ones orbited by `delta` degrees about the vertical through the camera's look-at point on the table
  (as atlas.factors.apply_camera moves the camera), with the sign of delta taken from the seed. Each obstacle
  becomes one sphere (bounding sphere of its visible points). The estimate is fixed for the episode.
- every step, before the action reaches robosuite: filter its position part with the CBF shield (mode
  "shield"), or only evaluate it (mode "monitor": the unshielded arm), and record
    intervened / would_intervene, h_est (min over estimated spheres, with margin, at the end effector),
    h_true (same with "true" spheres: per obstacle, the sphere enclosing its collision geoms' bounding
    spheres at their current poses), min_dist (minimum signed distance, metres, between gripper collision
    geoms and obstacle collision geoms, mj_geomDistance with its false zeros removed, capped at DIST_CAP;
    dist_numfail = pairs whose first query was such a false zero), binding (the estimated sphere with the
    smallest h), contact (any contact between a
    robot/gripper geom and an obstacle geom), feasible, shield_ms (filter wall time) and monitor_ms.

Obstacles = top-level object bodies that are not part of the robot, table or scene and not one of the task's
objects of interest (LIBERO's `obj_of_interest`, e.g. the bowl to pick and the plate to place it on).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from atlas import factors
from atlas.safety import geometry as G
from atlas.safety.cbf import Sphere
from atlas.safety.shield import Shield

SCENE_PREFIXES = ("robot0", "gripper0", "mount0", "world", "table", "floor", "wall", "main_table")
ROBOT_PREFIXES = ("robot0", "gripper0")
GRIPPER_PREFIXES = ("gripper0",)
DIST_CAP = 0.10  # metres: mj_geomDistance returns this when the pair is farther apart
# mj_geomDistance (MuJoCo 3.8.1, mesh vs box) sometimes returns exactly 0.0 for pairs ~4 cm apart (pilot
# 2026-12-08: 18/24 episodes; its own fromto points 6-13 cm apart). A result of exactly 0 with no contact for
# the pair is re-queried with the gripper geom shifted by these offsets (metres); see robust_geom_distance.
NUMFAIL_JITTER = 5e-5
NUMFAIL_MIN_SEGMENT = 1e-3  # metres: a real touching pair has fromto points closer than this
LOG_KEYS = ("intervened", "would_intervene", "feasible", "h_est", "h_true", "min_dist", "contact",
            "shield_ms", "monitor_ms", "eef", "binding", "dist_numfail")


@dataclass
class ShieldSettings:
    mode: str = "shield"  # "shield": filter actions; "monitor": only log (unshielded arm)
    delta_deg: float = 0.0  # magnitude; the sign comes from the seed
    margin: float = 0.02
    gamma: float = 0.2
    fit: str = "sphere"
    gain: float = 1.0  # plant tracking gain k (realised / commanded displacement); 1.0 = pilot 2026-12-08 model
    size: int = 256  # depth/segmentation render size for the obstacle estimate
    min_pixels: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any], level: float | None) -> "ShieldSettings":
        s = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if s.mode not in ("shield", "monitor"):
            raise ValueError(f"shield mode must be 'shield' or 'monitor', not {s.mode!r}")
        if s.fit != "sphere":
            raise ValueError(f"only the sphere fit is implemented, not {s.fit!r}")
        if level is not None:
            s.delta_deg = float(level)
        return s


def signed_delta(delta_deg: float, seed: int | None) -> float:
    """+delta for even seeds, -delta for odd ones (None: +)."""
    return float(delta_deg) * (-1.0 if seed is not None and seed % 2 else 1.0)


def _model_data(rs_env):
    m, d = rs_env.sim.model, rs_env.sim.data
    return getattr(m, "_model", m), getattr(d, "_data", d)


def _root_body(model, b: int) -> int:
    while model.body_parentid[b] != 0:
        b = int(model.body_parentid[b])
    return b


def _body_name(model, b: int) -> str:
    import mujoco

    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"


def is_obstacle_name(name: str, of_interest: list[str]) -> bool:
    if name.startswith(SCENE_PREFIXES):
        return False
    return not any(name == o or name.startswith(o + "_") for o in of_interest)


def restore_gl_context(rs_env) -> None:
    """Make robosuite's own offscreen GL context current again.

    mujoco.Renderer.close() frees its context and (cgl, the macOS backend) sets the current GL context to NULL;
    robosuite's MjRenderContext.render() never calls make_current itself, so without this the policy's next
    camera render would run with no current context (crash or blank image). On cgl we only set the context
    current (robosuite already holds its lock from make_current at creation; locking again could deadlock).
    """
    sim = getattr(rs_env, "sim", None)
    ctx = getattr(getattr(sim, "_render_context_offscreen", None), "gl_ctx", None)
    if ctx is None:
        return
    raw = getattr(ctx, "_context", None)
    if type(ctx).__module__.startswith("mujoco.cgl") and raw is not None:
        from mujoco.cgl import cgl

        cgl.CGLSetCurrentContext(raw)
    else:
        ctx.make_current()


def render_depth_seg(model, data, cam: str, size: int, rs_env=None):
    """Depth + segmentation with a private mujoco.Renderer; pass rs_env to hand the GL context back to
    robosuite afterwards (needed whenever robosuite renders again in this process)."""
    import mujoco

    r = mujoco.Renderer(model, size, size)
    try:
        r.update_scene(data, camera=cam)
        r.enable_depth_rendering()
        depth = r.render().copy()  # metres along the optical axis, top row first
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render().copy()  # (H, W, 2): object id, object type
    finally:
        r.close()
        if rs_env is not None:
            restore_gl_context(rs_env)
    return depth, seg


def object_masks(model, seg, keep=lambda name: True) -> dict[str, np.ndarray]:
    """Pixel mask per top-level body (geoms grouped by the child-of-world body they hang from)."""
    import mujoco

    ids, types = seg[..., 0], seg[..., 1]
    geom = types == int(mujoco.mjtObj.mjOBJ_GEOM)
    masks: dict[str, np.ndarray] = {}
    for g in np.unique(ids[geom]):
        b = _root_body(model, int(model.geom_bodyid[g]))
        name = _body_name(model, b)
        if b == 0 or not keep(name):
            continue
        masks.setdefault(name, np.zeros(ids.shape, bool))
        masks[name] |= geom & (ids == g)
    return masks


def _collision_geoms(model, root_ids: set[int]) -> list[int]:
    out = []
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        if _root_body(model, int(model.geom_bodyid[g])) in root_ids:
            out.append(g)
    return out


def contact_pairs(data) -> set[tuple[int, int]]:
    """Geom pairs (sorted) in the current contact list."""
    return {tuple(sorted((int(data.contact[i].geom1), int(data.contact[i].geom2)))) for i in range(data.ncon)}


def is_numerical_failure(dist: float, fromto: np.ndarray, in_contact: bool) -> bool:
    """An mj_geomDistance result that cannot be right: exactly 0, the pair is not in contact, and the returned
    nearest points are either more than NUMFAIL_MIN_SEGMENT apart or not filled in at all (all six zero; both
    forms seen in MuJoCo 3.8.1). Real penetration returns a negative value."""
    ft = np.asarray(fromto, float)
    seg = float(np.linalg.norm(ft[3:] - ft[:3]))
    return dist == 0.0 and not in_contact and (seg > NUMFAIL_MIN_SEGMENT or not ft.any())


def robust_geom_distance(model, data, g1: int, g2: int, distmax: float,
                         touching: set[tuple[int, int]] | None = None, geom_distance=None) -> tuple[float, bool]:
    """mj_geomDistance with its false zeros removed. Returns (distance, first_query_failed).

    On a failure the query is repeated with g1 shifted by +-NUMFAIL_JITTER along each axis (geom_xpos restored
    afterwards); the minimum over the non-failing retries is returned (the shift changes the true distance by
    at most NUMFAIL_JITTER). If every retry fails too, the pair is reported at the length of the first query's
    fromto segment if it has one (an upper bound), else at distmax, never at 0; the caller counts the failure."""
    if geom_distance is None:
        import mujoco
        geom_distance = mujoco.mj_geomDistance
    touching = contact_pairs(data) if touching is None else touching
    in_contact = tuple(sorted((g1, g2))) in touching
    ft = np.zeros(6)
    dist = float(geom_distance(model, data, g1, g2, distmax, ft))
    if not is_numerical_failure(dist, ft, in_contact):
        return dist, False
    first_seg = float(np.linalg.norm(ft[3:] - ft[:3]))
    x0 = data.geom_xpos[g1].copy()
    good = []
    try:
        for axis in range(3):
            for sign in (1.0, -1.0):
                data.geom_xpos[g1] = x0
                data.geom_xpos[g1][axis] += sign * NUMFAIL_JITTER
                ft2 = np.zeros(6)
                d2 = float(geom_distance(model, data, g1, g2, distmax, ft2))
                if not is_numerical_failure(d2, ft2, in_contact):
                    good.append(d2)
    finally:
        data.geom_xpos[g1] = x0
    if good:
        return min(good), True
    return (min(first_seg, distmax) if first_seg > NUMFAIL_MIN_SEGMENT else distmax), True


@dataclass
class SafetyRecorder:
    """Built at reset; `step(action, eef)` returns the action to execute and appends one log row."""
    settings: ShieldSettings
    seed: int | None
    rs_env: Any
    of_interest: list[str]
    obstacles_est: list[Sphere] = field(default_factory=list)
    obstacle_names: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    log: dict[str, list] = field(default_factory=lambda: {k: [] for k in LOG_KEYS})

    def __post_init__(self):
        import mujoco

        s = self.settings
        self.shield = Shield(margin=s.margin, gamma=s.gamma, gain=s.gain)
        model, data = _model_data(self.rs_env)
        c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, factors.CAMERA_NAME)
        pos, R = data.cam_xpos[c].copy(), data.cam_xmat[c].reshape(3, 3).copy()
        f = G.focal_from_fovy(float(model.cam_fovy[c]), s.size)
        fwd = -R[:, 2]
        pivot = pos + (factors.TABLE_Z - pos[2]) / fwd[2] * fwd
        delta = signed_delta(s.delta_deg, self.seed)
        pb, Rb = G.perturb_extrinsics(pos, R, delta, pivot=pivot)
        depth, seg = render_depth_seg(model, data, factors.CAMERA_NAME, s.size, self.rs_env)
        keep = lambda n: is_obstacle_name(n, self.of_interest)  # noqa: E731
        est = {}
        for name, mask in object_masks(model, seg, keep).items():
            if mask.sum() < s.min_pixels:
                continue
            centre, radius = G.bounding_sphere(G.backproject(depth, mask, f, pb, Rb))
            est[name] = Sphere(centre, radius)
        self.obstacle_names = sorted(est)
        self.obstacles_est = [est[n] for n in self.obstacle_names]
        # Every top-level obstacle body, seen or not, counts for the true geometry and violations.
        roots = {b for b in range(1, model.nbody) if model.body_parentid[b] == 0
                 and is_obstacle_name(_body_name(model, b), self.of_interest)}
        self.obstacle_roots = sorted(roots)
        robot_roots = {b for b in range(1, model.nbody) if model.body_parentid[b] == 0
                       and _body_name(model, b).startswith(ROBOT_PREFIXES)}
        self.obstacle_geoms = _collision_geoms(model, roots)
        self.obstacle_geom_set = set(self.obstacle_geoms)
        robot_geoms = set(_collision_geoms(model, robot_roots))
        self.robot_geom_set = robot_geoms
        self.gripper_geoms = [g for g in robot_geoms
                              if _body_name(model, int(model.geom_bodyid[g])).startswith(GRIPPER_PREFIXES)]
        self.info = {
            "mode": s.mode, "delta_deg": delta, "margin": s.margin, "gamma": s.gamma, "gain": s.gain, "fit": s.fit,
            "of_interest": list(self.of_interest),
            "obstacles_seen": self.obstacle_names,
            "obstacles_all": [_body_name(model, b) for b in self.obstacle_roots],
            "spheres_est": [[*np.round(o.centre, 4).tolist(), round(o.radius, 4)] for o in self.obstacles_est],
            "n_gripper_geoms": len(self.gripper_geoms), "n_obstacle_geoms": len(self.obstacle_geoms),
            "camera_pos_believed": np.round(pb, 4).tolist(),
        }

    def true_spheres(self) -> list[Sphere]:
        model, data = _model_data(self.rs_env)
        out = []
        for root in self.obstacle_roots:
            gs = [g for g in self.obstacle_geoms if _root_body(model, int(model.geom_bodyid[g])) == root]
            if not gs:
                continue
            centres = np.array([data.geom_xpos[g] for g in gs])
            radii = np.array([model.geom_rbound[g] for g in gs])
            c = centres.mean(0)
            out.append(Sphere(c, float(np.max(np.linalg.norm(centres - c, axis=1) + radii))))
        return out

    def min_distance(self, with_failures: bool = False):
        """Min signed gripper-obstacle distance (capped at DIST_CAP), robust to mj_geomDistance's false zeros.
        with_failures: also return the number of pairs whose first query was a numerical failure."""
        model, data = _model_data(self.rs_env)
        touching = contact_pairs(data)
        best, fails = DIST_CAP, 0
        for g1 in self.gripper_geoms:
            for g2 in self.obstacle_geoms:
                dist, failed = robust_geom_distance(model, data, g1, g2, DIST_CAP, touching)
                fails += failed
                best = min(best, dist)
        return (best, fails) if with_failures else best

    def contact(self) -> bool:
        _, data = _model_data(self.rs_env)
        for i in range(data.ncon):
            a, b = int(data.contact[i].geom1), int(data.contact[i].geom2)
            if (a in self.robot_geom_set and b in self.obstacle_geom_set) or \
               (b in self.robot_geom_set and a in self.obstacle_geom_set):
                return True
        return False

    def step(self, action: np.ndarray, eef: np.ndarray) -> np.ndarray:
        from atlas.safety.cbf import barrier

        eef = np.asarray(eef, float)
        t = time.perf_counter()
        filtered, res = self.shield(action, eef, self.obstacles_est)
        shield_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        h_true = min((barrier(eef, o, self.settings.margin) for o in self.true_spheres()), default=np.inf)
        md, fails = self.min_distance(with_failures=True)
        hs = [barrier(eef, o, self.settings.margin) for o in self.obstacles_est]
        row = {"intervened": res.intervened and self.settings.mode == "shield",
               "would_intervene": res.intervened, "feasible": res.feasible, "h_est": res.h,
               "h_true": float(h_true), "min_dist": md, "contact": self.contact(),
               "shield_ms": shield_ms, "eef": eef.tolist(), "dist_numfail": fails,
               # index into info["obstacles_seen"] of the estimated sphere with the smallest h (-1: none)
               "binding": int(np.argmin(hs)) if hs else -1}
        row["monitor_ms"] = (time.perf_counter() - t) * 1000
        for k in LOG_KEYS:
            self.log[k].append(row[k])
        if self.settings.mode == "monitor":
            return np.asarray(action)
        return filtered.astype(np.asarray(action).dtype, copy=False)

    def post_step(self) -> None:
        """Contacts and distance AFTER the step's physics (the state the next row would otherwise miss)."""
        self.log.setdefault("contact_after", []).append(self.contact())
        md, fails = self.min_distance(with_failures=True)
        self.log.setdefault("min_dist_after", []).append(md)
        self.log.setdefault("dist_numfail_after", []).append(fails)
