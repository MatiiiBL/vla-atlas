"""Checks for the 2026-12-08 shield fix (fit box_extruded + gripper reach), no policy.

  offline: per task and calibration init state, reset with the in-path box, fit at delta=0, and check that the
           estimated sphere of each obstacle body contains all its collision geoms (box corners / rbound).
  replay:  replay recorded actions of unshielded episodes through the new shield at delta=0.
"""
from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety_obstacle_check import make_env, replay, reset_to  # noqa: E402

NEW = {"mode": "shield", "delta_deg": 0.0, "margin": 0.02, "gamma": 0.2, "gain": 0.27}


def geom_far(m, d, g, c):
    """Largest distance from c to geom g (exact corners for boxes, centre + rbound otherwise)."""
    import mujoco
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        s = m.geom_size[g]
        R = d.geom_xmat[g].reshape(3, 3)
        cs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        return float(np.linalg.norm(cs @ R.T + d.geom_xpos[g] - c, axis=1).max())
    return float(np.linalg.norm(d.geom_xpos[g] - c) + m.geom_rbound[g])


def offline(tasks, inits, fit):
    from atlas.safety.sim import _collision_geoms, _model_data
    import mujoco
    rows = []
    for t in tasks:
        env = make_env(t, shield={**NEW, "fit": fit})
        for i in inits:
            reset_to(env, i, 0)
            rec = env.safety
            m, d = _model_data(env._env.env)
            for name, sph in zip(rec.obstacle_names, rec.obstacles_est):
                b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
                far = max(geom_far(m, d, g, sph.centre) for g in _collision_geoms(m, {b}))
                rows.append({"task": t, "init": i, "obj": name, "r": sph.radius, "shortfall": far - sph.radius})
        env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["offline", "replay"])
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 5, 7])
    ap.add_argument("--inits", type=int, nargs="+", default=list(range(25)))
    ap.add_argument("--episodes", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "offline":
        res = {}
        for fit in ("sphere", "box_extruded"):
            rows = offline(a.tasks, a.inits, fit)
            sf = np.array([r["shortfall"] for r in rows])
            res[fit] = {"n": len(rows), "frac_contained": float((sf <= 0).mean()),
                        "worst_shortfall_mm": round(1000 * float(sf.max()), 1),
                        "median_r_mm": round(1000 * float(np.median([r["r"] for r in rows])), 1),
                        "worst": sorted(rows, key=lambda r: -r["shortfall"])[:5]}
            print(fit, json.dumps({k: v for k, v in res[fit].items() if k != "worst"}), flush=True)
    else:
        import safety_obstacle_check as C
        base = C.make_env
        C.make_env = lambda task, obstacle="inpath", shield=None, suite="libero_spatial": base(
            task, obstacle, {**NEW, "fit": "box_extruded", "reach": os.environ.get("REACH", "fingers")}, suite)
        res = []
        for ep in a.episodes:
            r = replay(ep)
            res.append(r)
            print(json.dumps({k: r[k] for k in ("episode", "robot_contact_any_substep", "substeps_with_contact",
                                                  "first_contact_step", "substep_min_dist_min", "replay_success")}),
                  flush=True)
    a.out.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
