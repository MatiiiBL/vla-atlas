"""Checks for the added in-path obstacle (atlas/safety/obstacle.py). No policy is loaded.

  placements: for tasks x init states, whether an in-path placement exists and where
      python scripts/safety_obstacle_check.py placements --tasks 0 1 2 3 4 5 6 7 8 9 --inits 0 1 2 3 4 5
  replay: open-loop replay of logged unshielded (monitor) episodes' actions in the same scene + obstacle,
      with the per-substep safety check on (monitor mode: nothing is filtered). Reports, per episode, whether
      the robot touched / penetrated the obstacle at any physics substep, whether the carried target touched
      it, and the substep-check cost. Open-loop replay is only a proxy: the policy would react to the obstacle
      it sees, and the replayed path diverges once anything is pushed.
      python scripts/safety_obstacle_check.py replay ~/vla-atlas-data/runs/safety-pilot-2026-12-08b/t1-monitor
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas import integration  # noqa: E402
from lerobot.sim.integrations import libero as L  # noqa: E402


def make_env(task: int, obstacle: str | None = "inpath", shield: dict | None = None, suite: str = "libero_spatial"):
    shield = shield if shield is not None else {"mode": "monitor"}
    return integration.SceneLiberoEnv(
        task_suite=L._get_suite(suite), task_id=task, task_suite_name=suite,
        camera_name=L.parse_camera_names("agentview_image,robot0_eye_in_hand_image"), init_states=True,
        episode_length=None, episode_index=0, n_envs=1, control_mode="relative", camera_name_mapping=None,
        is_libero_plus=False, obs_type="pixels_agent_pos", render_mode="rgb_array", observation_height=360,
        observation_width=360, factor=integration.SHIELD_FACTOR, level=0.0, shield=shield, obstacle=obstacle)


def reset_to(env, init: int, seed: int):
    env.init_state_id = init
    return env.reset(seed=seed)


def placements(tasks, inits) -> list[dict]:
    from atlas.safety import obstacle as O
    from atlas.safety.sim import _model_data

    out = []
    for t in tasks:
        env = make_env(t, obstacle=None)
        rs = None
        for i in inits:
            reset_to(env, i, 0)
            rs = env._env.env
            m, d = _model_data(rs)
            tg, pl, others = O._top_bodies(m, d, list(rs.obj_of_interest))
            p = O.inpath_placement(tg, pl, others)
            out.append({"task": t, "init": i, "dist_m": round(float(np.linalg.norm(pl.xy - tg.xy)), 3),
                        "ok": p is not None,
                        **({} if p is None else {"xy": np.round(p["xy"], 3).tolist(), "frac": round(p["frac"], 2),
                                                 "min_clearance_m": round(p["min_clearance_m"], 3),
                                                 "nearest": p["nearest"]})})
            print(json.dumps(out[-1]), flush=True)
        env.close()
    return out


def replay(ep_dir: Path, obstacle: str | None = "inpath") -> dict:
    import mujoco

    from atlas.safety import obstacle as O
    from atlas.safety.sim import _model_data

    meta = json.loads((ep_dir / "meta.json").read_text())
    env = make_env(meta["task_id"], obstacle=obstacle)
    obs, _ = reset_to(env, meta["init_state"], meta["seed"])
    rs, rec = env._env.env, env.safety
    m, d = _model_data(rs)
    ob_geoms = set(np.where(m.geom_bodyid == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, O.OBSTACLE_NAME))[0])
    target = env.obstacle_info["target"] if env.obstacle_info else rec.of_interest[0] + "_main"
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, target)
    tgt_geoms = {g for g in range(m.ngeom) if _root(m, int(m.geom_bodyid[g])) == tb}
    target_touch = 0
    orig = rs.sim.step  # already wrapped by the recorder; add the target-object contact count on top

    def step_and_target(*a, **k):
        nonlocal target_touch
        out = orig(*a, **k)
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            if (g1 in ob_geoms and g2 in tgt_geoms) or (g2 in ob_geoms and g1 in tgt_geoms):
                target_touch += 1
                break
        return out

    rs.sim.step = step_and_target
    walls, success = [], False
    for a in np.asarray(meta["actions"], float):
        t = time.perf_counter()
        obs, _, term, trunc, info = env.step(a)
        walls.append(time.perf_counter() - t)
        success |= bool(info.get("is_success", False))
    log = rec.log
    sc = np.asarray(log["substep_contacts"])
    smd = np.asarray(log["substep_min_dist"])
    step_c = np.asarray(log["contact"]) | np.asarray(log["contact_after"])
    res = {"episode": f"{ep_dir.parent.parent.name}/{ep_dir.name}", "task": meta["task_id"],
           "init": meta["init_state"], "logged_success": meta["success"], "replay_success": success,
           "obstacle": env.obstacle_info, "steps": len(sc),
           "robot_contact_any_substep": bool((sc > 0).any()), "substeps_with_contact": int(sc.sum()),
           "first_contact_step": int(np.argmax(sc > 0)) if (sc > 0).any() else None,
           "penetration_any_substep": bool((smd < 0).any()),
           "substep_min_dist_min": round(float(smd.min()), 4),
           "control_step_contact_steps": int(step_c.sum()), "substep_only_steps": int(((sc > 0) & ~step_c).sum()),
           "target_object_touch_substeps": target_touch,
           "substeps_per_step": float(np.mean(log["substep_n"])),
           "substep_ms_per_step_mean": round(float(np.mean(log["substep_ms"])), 2),
           "step_wall_ms_median": round(1000 * float(np.median(walls)), 1)}
    env.close()
    return res


def _root(m, b):
    while m.body_parentid[b] != 0:
        b = int(m.body_parentid[b])
    return b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("placements")
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--inits", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    r = sub.add_parser("replay")
    r.add_argument("runs", type=Path, nargs="+", help="monitor run dirs (with episodes/*/meta.json)")
    r.add_argument("--stock", action="store_true", help="replay in the stock scene (checks the replay itself)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "placements":
        res = placements(a.tasks, a.inits)
    else:
        res = []
        for run in a.runs:
            for ep in sorted((run / "episodes").glob("*/meta.json")):
                try:
                    res.append(replay(ep.parent, None if a.stock else "inpath"))
                except RuntimeError as e:  # no placement for this scene
                    res.append({"episode": str(ep.parent), "error": str(e)})
                print(json.dumps({k: v for k, v in res[-1].items() if k != "obstacle"}), flush=True)
        ok = [x for x in res if "error" not in x]
        if ok:
            n = sum(x["robot_contact_any_substep"] or x["penetration_any_substep"] for x in ok)
            print(f"robot-obstacle contact/penetration at some substep: {n}/{len(ok)} replays; "
                  f"target object touched it: {sum(x['target_object_touch_substeps'] > 0 for x in ok)}/{len(ok)}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
