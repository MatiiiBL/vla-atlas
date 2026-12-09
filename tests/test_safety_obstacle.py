"""The added in-path obstacle (atlas/safety/obstacle.py) and the per-physics-substep collision check
(atlas/safety/sim.py substeps, atlas/safety/pilot.py), decided 2026-12-08.

Synthetic data, except the opt-in scripted LIBERO checks at the end (ATLAS_SIM_TESTS=1, ~1 min, no policy).
"""
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atlas.safety import obstacle as O  # noqa: E402
from atlas.safety import pilot  # noqa: E402


# --- placement geometry ------------------------------------------------------------------------------------
def test_box_circle_gap_axis_aligned_and_rotated():
    # box 2 x 5 cm half sides at origin; circle r=1 cm at x=5 cm: gap = 5 - 2 - 1 = 2 cm
    assert O.box_circle_gap([0, 0], 0.0, 0.02, 0.05, [0.05, 0], 0.01) == pytest.approx(0.02)
    # rotated 90 degrees: the 5 cm side now faces +x
    assert O.box_circle_gap([0, 0], math.pi / 2, 0.02, 0.05, [0.08, 0], 0.01) == pytest.approx(0.02)
    # corner: circle at (0.05, 0.08), nearest point the corner (0.02, 0.05)
    assert O.box_circle_gap([0, 0], 0.0, 0.02, 0.05, [0.05, 0.08], 0.0) == pytest.approx(math.hypot(0.03, 0.03))
    # overlapping centre: negative
    assert O.box_circle_gap([0, 0], 0.0, 0.02, 0.05, [0.0, 0.0], 0.01) < 0


def _fp(name, x, y, r):
    return O.Footprint(name, np.array([x, y], float), r)


def test_placement_in_the_middle_of_the_free_gap_across_the_line():
    t, p = _fp("bowl", -0.2, 0.3, 0.07), _fp("plate", 0.1, 0.2, 0.08)
    res = O.inpath_placement(t, p, [])
    u = (p.xy - t.xy) / np.linalg.norm(p.xy - t.xy)
    # centre on the line, equidistant from the two footprints
    d_t = np.dot(res["xy"] - t.xy, u) - t.r
    d_p = np.dot(p.xy - res["xy"], u) - p.r
    assert abs(d_t - d_p) <= 0.005 + 1e-9
    w = res["xy"] - t.xy
    assert abs(u[0] * w[1] - u[1] * w[0]) < 1e-9
    assert res["yaw"] == pytest.approx(math.atan2(u[1], u[0]))
    assert res["min_clearance_m"] >= O.CLEARANCE


def test_placement_slides_along_the_line_away_from_a_third_object_and_is_deterministic():
    t, p = _fp("bowl", -0.2, 0.0, 0.07), _fp("plate", 0.2, 0.0, 0.08)
    free = O.inpath_placement(t, p, [])
    blocker = _fp("cookies", free["xy"][0], 0.09, 0.04)  # just across the line from the middle
    moved = O.inpath_placement(t, p, [blocker])
    assert moved is not None and abs(moved["xy"][0] - free["xy"][0]) > 0.01
    assert O.box_circle_gap(moved["xy"], moved["yaw"], O.HALF_ALONG, O.HALF_ACROSS, blocker.xy, blocker.r) >= O.CLEARANCE
    again = O.inpath_placement(t, p, [blocker])
    np.testing.assert_array_equal(moved["xy"], again["xy"])


def test_no_placement_when_target_and_place_nearly_touch():
    # task 0 geometry (2026-12-08): bowl r 0.068 and plate r 0.083 only 0.117 m apart
    assert O.inpath_placement(_fp("bowl", -0.063, 0.202, 0.068), _fp("plate", 0.053, 0.205, 0.083), []) is None


def test_no_placement_when_the_whole_gap_is_blocked():
    t, p = _fp("bowl", -0.2, 0.0, 0.07), _fp("plate", 0.2, 0.0, 0.08)
    assert O.inpath_placement(t, p, [_fp("cabinet", 0.0, 0.0, 0.3)]) is None


def test_model_edit_adds_one_fixed_colliding_visible_box():
    model = SimpleNamespace(worldbody=ET.Element("worldbody"))
    O.add_obstacle_to_model(model)
    (body,) = model.worldbody.findall("body")
    assert body.get("name") == O.OBSTACLE_NAME
    assert body.find("joint") is None and body.find("freejoint") is None  # no qpos: init states still load
    g = body.find("geom")
    assert g.get("type") == "box" and g.get("contype") == "1" and g.get("conaffinity") == "1"
    assert g.get("group") == "1"  # robosuite renders group 1 (visual), so the policy sees it
    hx, hy, hz = map(float, g.get("size").split())
    assert O.TABLE_TOP + 2 * hz == pytest.approx(O.TOP_Z)


def test_install_wraps_load_model_once():
    calls = []
    env = SimpleNamespace(model=SimpleNamespace(worldbody=ET.Element("worldbody")))
    env._load_model = lambda: calls.append(1)
    O.install(env)
    O.install(env)
    env._load_model()
    assert calls == [1] and len(env.model.worldbody.findall("body")) == 1


def test_obstacle_body_is_in_the_shield_obstacle_set():
    from atlas.safety.sim import is_obstacle_name

    assert is_obstacle_name(O.OBSTACLE_NAME, ["akita_black_bowl_1", "plate_1"])


def test_config_key_ignores_absent_obstacle():
    from atlas.sweep import config_key  # imports lerobot; skipped below if missing

    old = {"run_id": "x", "shield": {"mode": "monitor"}}
    assert config_key({**old, "obstacle": None}) == config_key(old)
    assert config_key({**old, "obstacle": "inpath"}) != config_key(old)


# --- substep check in the pilot summaries --------------------------------------------------------------------
def _log(n=5, **over):
    log = {"contact": [False] * n, "contact_after": [False] * n, "min_dist": [0.05] * n,
           "min_dist_after": [0.05] * n}
    log.update(over)
    return log


def test_substep_contact_or_penetration_alone_is_a_violation():
    base = pilot.episode_safety(_log())
    assert not base["violation"] and not base["substep_checked"]
    c = pilot.episode_safety(_log(substep_n=[25] * 5, substep_contacts=[0, 0, 3, 0, 0],
                                  substep_min_dist=[0.05] * 5, substep_ms=[7.0] * 5))
    assert c["violation"] and c["violation_contact"] and c["first_violation_step"] == 2
    assert c["substep_only_violation_steps"] == 1 and c["substep_contact_steps"] == 1
    d = pilot.episode_safety(_log(substep_n=[25] * 5, substep_contacts=[0] * 5,
                                  substep_min_dist=[0.05, 0.05, 0.05, -0.001, 0.05], substep_ms=[7.0] * 5))
    assert d["violation"] and d["violation_dist"] and not d["violation_contact"]
    assert d["substep_min_dist_min"] == pytest.approx(-0.001)
    assert d["substep_ms_mean"] == pytest.approx(7.0)


def test_substep_violation_already_seen_at_the_step_is_not_substep_only():
    log = _log(contact=[False, True, False, False, False], substep_n=[25] * 5,
               substep_contacts=[0, 2, 0, 0, 0], substep_min_dist=[0.05] * 5, substep_ms=[1.0] * 5)
    assert pilot.substep_only_violations(log) == 0
    assert pilot.episode_safety(log)["violation_steps"] == 1


def test_log_arrays_keeps_substep_counts_integer():
    a = pilot.log_arrays({"substep_n": [25, 25], "substep_contacts": [0, 1], "substep_min_dist": [0.1, 0.02]})
    assert a["substep_contacts"].dtype == np.int64 and a["substep_min_dist"].dtype == np.float64


# --- arms with and without the obstacle -----------------------------------------------------------------------
def _rec(mode, level, init, success, obstacle=None, wall=100.0, n=100):
    r = {"safety_mode": mode, "level": level, "task_id": 1, "init_state": init, "success": success,
         "wall_s": wall, "n_steps": n, "step_ms_median": 500.0,
         "safety": {"violation": False, "shield_ms_mean": 0.1}}
    if obstacle:
        r["obstacle"] = obstacle
    return r


def test_arm_names_and_baselines_separate_the_scenes():
    assert pilot.arm_name(_rec("monitor", 0, 0, True)) == "unshielded"
    assert pilot.arm_name(_rec("monitor", 0, 0, True, "inpath")) == "unshielded inpath"
    assert pilot.arm_name(_rec("shield", 5, 0, True, "inpath")) == "shield d=5 inpath"
    assert pilot.baseline_arm("shield d=5 inpath") == "unshielded inpath"
    assert pilot.baseline_arm("shield d=5") == "unshielded"


def test_overhead_is_paired_with_the_unshielded_arm_of_the_same_scene():
    rs = [_rec("monitor", 0, 0, True, wall=100), _rec("monitor", 0, 0, True, "inpath", wall=200),
          _rec("shield", 2, 0, True, "inpath", wall=210)]
    s = pilot.summarize_arms(rs)
    assert s["shield d=2 inpath"]["per_step_wall_ratio"] == pytest.approx(1.05)


def test_obstacle_success_effect_is_paired_and_separate():
    rs = [_rec("monitor", 0, i, ok) for i, ok in enumerate([True, True, False, True])]
    rs += [_rec("monitor", 0, i, ok, "inpath") for i, ok in enumerate([True, False, True])]
    rs += [_rec("shield", 5, 0, False, "inpath")]  # shield arms do not enter it
    e = pilot.obstacle_success_effect(rs)
    assert e == {"pairs": 3, "success_stock": 2, "success_obstacle": 2, "lost": 1, "gained": 1, "drop": 0.0}
    assert pilot.obstacle_success_effect([_rec("monitor", 0, 0, True)]) is None


# --- scripted LIBERO checks (opt-in) -------------------------------------------------------------------------
sim_only = pytest.mark.skipif(os.environ.get("ATLAS_SIM_TESTS") != "1", reason="set ATLAS_SIM_TESTS=1")


@pytest.fixture(scope="module")
def task1_env():
    pytest.importorskip("libero")
    sys.path.insert(0, str(REPO / "scripts"))
    from safety_obstacle_check import make_env, reset_to

    env = make_env(1)
    reset_to(env, 0, 59000)
    yield env, reset_to
    env.close()


@sim_only
def test_live_obstacle_placed_seen_and_init_state_unchanged(task1_env):
    import mujoco

    env, reset_to = task1_env
    info = env.obstacle_info
    assert info["target"] == "akita_black_bowl_1_main" and info["place"] == "plate_1_main"
    assert info["min_clearance_m"] >= O.CLEARANCE
    assert O.OBSTACLE_NAME in env.safety.info["obstacles_seen"]  # segmented + depth-estimated
    assert O.OBSTACLE_NAME in env.safety.info["obstacles_all"]
    m, d = env.atlas_model(), env._env.sim.data
    d = getattr(d, "_data", d)
    assert len(env._init_states[0]) == 1 + m.nq + m.nv  # LIBERO state layout unchanged by the obstacle
    # no contact with anything at reset
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, O.OBSTACLE_NAME)
    og = set(np.where(m.geom_bodyid == b)[0])
    assert not any(int(d.contact[i].geom1) in og or int(d.contact[i].geom2) in og for i in range(d.ncon))
    # deterministic: the same init state gives the same placement
    pos = list(info["pos"])
    reset_to(env, 0, 59000)
    assert env.obstacle_info["pos"] == pos


@sim_only
def test_live_substep_check_catches_a_push_and_matches_full_distance(task1_env):
    """Scripted P-control: gripper above the obstacle, then down into it. Expect substep contacts, 25
    substeps per control step, and the prefiltered substep distance equal to the full pairwise one."""
    import mujoco

    env, reset_to = task1_env
    obs, _ = reset_to(env, 0, 59000)
    rec = env.safety
    m = env.atlas_model()
    d = getattr(env._env.sim.data, "_data", env._env.sim.data)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, O.OBSTACLE_NAME)
    for t in range(80):
        eef = obs["robot_state"]["eef"]["pos"]
        tgt = d.xpos[b] + np.array([0, 0, 0.25 if t < 40 else 0.0])
        obs, *_ = env.step(np.r_[np.clip((tgt - eef) * 10, -1, 1), 0, 0, 0, -1])
        if t % 10 == 0:
            assert rec.min_distance(prefilter=True) == pytest.approx(rec.min_distance(), abs=1e-9)
    log = rec.log
    assert set(log["substep_n"]) == {25}
    assert sum(log["substep_contacts"]) > 0
    assert min(log["substep_min_dist"]) <= 0.0
    assert pilot.episode_safety(log)["violation"]
