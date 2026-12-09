"""Offline step 1 of the camera-miscalibration safety study: obstacle-localisation error vs extrinsic error.

For each LIBERO initial state of a task (no policy, no rollout: reset only), render depth and segmentation
from the stock agentview camera, back-project each object's pixels to world points with
  (a) the true extrinsics and (b) extrinsics the shield wrongly believes: rotated by delta degrees about the
  world vertical (in place, or orbiting the table look-at point like atlas.factors.apply_camera), and/or
  translated,
take each object's bounding sphere (centroid + max distance of the visible points), and report the centre error of (b) against (a) and against the object's MuJoCo
body position. (a) vs body position is the error with a perfect calibration (visible-surface bias).

Renders with mujoco.Renderer directly (depth in metres; segmentation = (object id, object type) per pixel),
not through robosuite's render path. CPU only, a few seconds per initial state.

  nice -n 15 python scripts/safety_offline_geometry.py --task 0 --n-init 5 --deltas 0 0.5 1 2 5 10 \
      --out results/safety/offline_geometry_task0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import atlas.paths as P  # noqa: E402

P.point_libero_at_assets()

from atlas import factors  # noqa: E402
from atlas.safety import geometry as G  # noqa: E402

ROBOT_PREFIXES = ("robot0", "gripper0", "mount0", "world", "table", "floor", "wall")


def render(model, data, cam: str, size: int, rs_env=None):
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
            from atlas.safety.sim import restore_gl_context

            restore_gl_context(rs_env)  # robosuite renders again on the next reset
    return depth, seg


def object_masks(model, seg) -> dict[str, np.ndarray]:
    """Pixel mask per top-level object body (geoms grouped by the child-of-world body they hang from)."""
    import mujoco

    ids, types = seg[..., 0], seg[..., 1]
    geom = types == int(mujoco.mjtObj.mjOBJ_GEOM)
    masks: dict[str, np.ndarray] = {}
    for g in np.unique(ids[geom]):
        b = int(model.geom_bodyid[g])
        while model.body_parentid[b] != 0:
            b = int(model.body_parentid[b])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
        if name.startswith(ROBOT_PREFIXES) or b == 0:
            continue
        masks.setdefault(name, np.zeros(ids.shape, bool))
        masks[name] |= geom & (ids == g)
    return masks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-init", type=int, default=5)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0, 0.5, 1, 2, 5, 10])
    ap.add_argument("--translations-mm", type=float, nargs="+", default=[0, 5, 10, 20])
    ap.add_argument("--min-pixels", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import mujoco
    from atlas.finetune.render import make_env

    env = make_env(a.task, a.suite)
    rows = []
    for i in range(a.n_init):
        env.reset(seed=i)  # stock camera (make_env sets no factor). The seed does NOT pick the init state:
        # LiberoEnv steps through init states on each reset (make_env already used one), so record the id.
        init_id = env.atlas_init_state_id()
        model, data = env.atlas_model(), env._env.sim.data
        data = getattr(data, "_data", data)
        c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, factors.CAMERA_NAME)
        pos, R = data.cam_xpos[c].copy(), data.cam_xmat[c].reshape(3, 3).copy()
        f = G.focal_from_fovy(float(model.cam_fovy[c]), a.size)
        fwd = -R[:, 2]
        pivot = pos + (factors.TABLE_Z - pos[2]) / fwd[2] * fwd
        depth, seg = render(model, data, factors.CAMERA_NAME, a.size, env._env)
        for name, mask in object_masks(model, seg).items():
            if mask.sum() < a.min_pixels:
                continue
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            c_ref, r_ref = G.bounding_sphere(G.backproject(depth, mask, f, pos, R))
            base = {"init": i, "init_state_id": init_id, "object": name, "pixels": int(mask.sum()), "radius": r_ref,
                    "range_m": float(np.linalg.norm(c_ref - pos)),
                    "err_true_vs_body": float(np.linalg.norm(c_ref - data.xpos[body]))}
            for mode in ("in_place", "orbit"):
                for d in a.deltas:
                    pb, Rb = G.perturb_extrinsics(pos, R, d, pivot=None if mode == "in_place" else pivot)
                    cb, _ = G.bounding_sphere(G.backproject(depth, mask, f, pb, Rb))
                    rows.append({**base, "mode": mode, "delta_deg": d, "t_mm": 0.0,
                                 "err_m": float(np.linalg.norm(cb - c_ref))})
            for t in a.translations_mm:
                for axis in range(3):
                    tv = np.zeros(3)
                    tv[axis] = t / 1000
                    pb, Rb = G.perturb_extrinsics(pos, R, 0.0, translation=tv)
                    cb, _ = G.bounding_sphere(G.backproject(depth, mask, f, pb, Rb))
                    rows.append({**base, "mode": f"translate_{'xyz'[axis]}", "delta_deg": 0.0, "t_mm": t,
                                 "err_m": float(np.linalg.norm(cb - c_ref))})
        print(f"init {i}: {len(rows)} rows", flush=True)

    summary = {}
    for r in rows:
        k = f"{r['mode']}|{r['delta_deg']}|{r['t_mm']}"
        summary.setdefault(k, []).append(r["err_m"])
    summary = {k: {"n": len(v), "median_m": float(np.median(v)), "max_m": float(np.max(v))}
               for k, v in summary.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"settings": {k: str(v) for k, v in vars(a).items()},
                                 "summary": summary, "rows": rows}, indent=1))
    for k, s in summary.items():
        print(f"{k:28s} n={s['n']:4d} median={1000 * s['median_m']:.1f} mm max={1000 * s['max_m']:.1f} mm")


if __name__ == "__main__":
    main()
