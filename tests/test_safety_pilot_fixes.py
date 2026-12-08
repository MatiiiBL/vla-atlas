"""Regression tests for the defects found in the safety pilot of 2026-12-08 (research/safety/PILOT_2026-12-08.md):

1. mj_geomDistance false zeros (exactly 0.0 for pairs ~4 cm apart, no contact) were logged as min_dist = 0 and
   made min_dist_min 0.0 in 18/24 episodes -> sim.robust_geom_distance, pilot.clean_distance.
2. The shield's single-integrator model assumed the plant moves the full commanded offset; it moves ~22% ->
   Shield.gain (default 1 = old behaviour).
3. Episode wall-time overhead was confounded by failed episodes running to max steps -> per-step ratio.
4. No per-obstacle binding statistics -> pilot.binding_rows; plant tracking gain -> pilot.tracking_gain.
5. Spurious matmul FP warnings in geometry.backproject.

Synthetic data only, except the opt-in scripted LIBERO check at the end (ATLAS_SIM_TESTS=1, < 2 min, no policy).
"""
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atlas.safety import geometry as G  # noqa: E402
from atlas.safety import pilot  # noqa: E402
from atlas.safety import sim as S  # noqa: E402
from atlas.safety.cbf import Sphere  # noqa: E402
from atlas.safety.shield import Shield  # noqa: E402


# --- 1. false zeros ----------------------------------------------------------------------------------------
class _FakeGeomDistance:
    """Stands in for mujoco.mj_geomDistance: true distance = |xpos[g1] - xpos[g2]| - 0.1, except that the
    first `n_fail` calls return exactly 0 with a long fromto segment (the MuJoCo 3.8.1 failure)."""

    def __init__(self, n_fail=1, penetrate=False):
        self.n_fail, self.calls, self.penetrate = n_fail, 0, penetrate

    def __call__(self, model, data, g1, g2, distmax, fromto):
        self.calls += 1
        a, b = data.geom_xpos[g1], data.geom_xpos[g2]
        if self.calls <= self.n_fail:
            fromto[:3], fromto[3:] = a, a + np.array([0.1, 0, 0])  # 10 cm apart, as in the pilot
            return 0.0
        d = float(np.linalg.norm(a - b)) - 0.1
        if self.penetrate:
            d = -0.005
        fromto[:3], fromto[3:] = a, b
        return min(d, distmax)


def _data(sep=0.141):
    return SimpleNamespace(geom_xpos=np.array([[0.0, 0, 1], [sep, 0, 1]]), ncon=0, contact=[])


def test_false_zero_is_detected_and_replaced_by_a_jittered_requery():
    data, f = _data(), _FakeGeomDistance(n_fail=1)
    x0 = data.geom_xpos.copy()
    d, failed = S.robust_geom_distance(None, data, 0, 1, 0.1, touching=set(), geom_distance=f)
    assert failed and d == pytest.approx(0.041, abs=S.NUMFAIL_JITTER + 1e-9)
    assert np.array_equal(data.geom_xpos, x0)  # geom positions restored


def test_the_old_min_distance_would_have_logged_zero():
    """What the pilot did: take the raw result. This is the bug the robust query removes."""
    f = _FakeGeomDistance(n_fail=1)
    assert f(None, _data(), 0, 1, 0.1, np.zeros(6)) == 0.0


class _FakeNoFromto(_FakeGeomDistance):
    """Second failure form seen live: 0.0 with fromto left all zero."""

    def __call__(self, model, data, g1, g2, distmax, fromto):
        d = super().__call__(model, data, g1, g2, distmax, fromto)
        if self.calls <= self.n_fail:
            fromto[:] = 0
        return d


def test_false_zero_without_witness_points_is_detected():
    d, failed = S.robust_geom_distance(None, _data(), 0, 1, 0.1, touching=set(), geom_distance=_FakeNoFromto(1))
    assert failed and d == pytest.approx(0.041, abs=1e-4)
    d, failed = S.robust_geom_distance(None, _data(), 0, 1, 0.1, touching=set(), geom_distance=_FakeNoFromto(99))
    assert failed and d == 0.1


def test_all_retries_failing_reports_an_upper_bound_not_zero():
    d, failed = S.robust_geom_distance(None, _data(), 0, 1, 0.1, touching=set(),
                                       geom_distance=_FakeGeomDistance(n_fail=99))
    assert failed and d == pytest.approx(0.1)


def test_zero_in_contact_and_real_penetration_are_kept():
    d, failed = S.robust_geom_distance(None, _data(), 0, 1, 0.1, touching={(0, 1)},
                                       geom_distance=_FakeGeomDistance(n_fail=1))
    assert d == 0.0 and not failed
    d, failed = S.robust_geom_distance(None, _data(), 0, 1, 0.1, touching=set(),
                                       geom_distance=_FakeGeomDistance(n_fail=0, penetrate=True))
    assert d == pytest.approx(-0.005) and not failed


@pytest.mark.parametrize("dist, seg, contact, expect", [
    (0.0, 0.1, False, True), (0.0, 0.0005, False, False), (0.0, 0.1, True, False), (0.0, None, False, True),
    (1e-9, 0.1, False, False), (-0.002, 0.1, False, False)])
def test_numerical_failure_rule(dist, seg, contact, expect):
    ft = np.zeros(6) if seg is None else np.r_[0.1, 0, 1, 0.1 + seg, 0, 1]  # None: fromto not filled in
    assert S.is_numerical_failure(dist, ft, contact) is expect


def _log(min_dist, contact=None, min_dist_after=None, contact_after=None):
    n = len(min_dist)
    return {"intervened": [False] * n, "would_intervene": [False] * n, "feasible": [True] * n,
            "h_est": [0.01] * n, "h_true": [0.01] * n, "min_dist": list(min_dist),
            "contact": list(contact or [False] * n), "shield_ms": [0.1] * n, "monitor_ms": [1.0] * n,
            "eef": [[0, 0, 1]] * n, "contact_after": list(contact_after or [False] * n),
            "min_dist_after": list(min_dist_after or [0.05] * n)}


def test_legacy_false_zeros_do_not_set_the_clearance():
    """Pilot pattern (t1-monitor init00): 0.0413, 0.0, 0.0413 with no contact."""
    s = pilot.episode_safety(_log([0.0413, 0.0, 0.0413], min_dist_after=[0.0, 0.0413, 0.05]))
    assert s["min_dist_min"] == 0.0  # raw, as logged
    assert s["clearance_min"] == pytest.approx(0.0413) and s["dist_false_zeros"] == 2
    assert s["violation"] is False


def test_zero_with_contact_is_real():
    s = pilot.episode_safety(_log([0.03, 0.0, 0.03], contact=[False, True, False]))
    assert s["clearance_min"] == 0.0 and s["dist_false_zeros"] == 0
    assert s["violation_contact"] and not s["violation_dist"]


def test_violation_split_by_contact_and_distance():
    s = pilot.episode_safety(_log([0.03, -0.004, 0.03, 0.03], contact_after=[False, False, False, True]))
    assert s["violation_contact_steps"] == 1 and s["violation_dist_steps"] == 1 and s["violation_steps"] == 2
    assert s["clearance_min"] == pytest.approx(-0.004)
    assert s["frac_clear_lt_2cm"] == pytest.approx(0.25) and s["frac_clear_lt_5cm"] == pytest.approx(1.0)


# --- 2. plant gain ---------------------------------------------------------------------------------------
def test_gain_one_is_the_old_shield():
    p, ob, a = np.array([0.0, 0, 1.0]), [Sphere(np.array([0.3, 0, 1.0]), 0.05)], np.r_[1.0, 0, 0, 0, 0, 0, -1]
    o1, r1 = Shield(0.02, 0.2)(a, p, ob)
    o2, r2 = Shield(0.02, 0.2, gain=1.0)(a, p, ob)
    assert np.allclose(o1, o2) and r1.intervened == r2.intervened


def test_gain_scales_the_decay_rate_on_the_commanded_offset():
    """Pilot regime: eef ~16 cm outside the inflated sphere, 41 mm commanded toward it. With gain 1 the row
    binds (the old over-intervention); with the measured k = 0.27 (gamma_cmd = 0.74) it does not."""
    c, r, m = np.array([0.3, 0, 1.0]), 0.05, 0.02
    p = np.array([0.3 - (r + m) - 0.16, 0, 1.0])
    a = np.r_[0.82, 0, 0, 0, 0, 0, -1]  # 0.041 m along +x
    assert Shield(m, 0.2)(a, p, [Sphere(c, r)])[1].intervened
    assert not Shield(m, 0.2, gain=0.27)(a, p, [Sphere(c, r)])[1].intervened
    # and the realised-motion condition actually holds: h(p + k u) >= (1 - gamma) h(p)
    out, _ = Shield(m, 0.2, gain=0.27)(a, p, [Sphere(c, r)])
    h = lambda q: float((q - c) @ (q - c) - (r + m) ** 2)  # noqa: E731
    assert h(p + 0.27 * out[:3] * 0.05) >= 0.8 * h(p)


@pytest.mark.parametrize("gamma, gain", [(0.2, 0.0), (0.2, 1.5), (0.5, 0.3)])
def test_invalid_gain_rejected(gamma, gain):
    with pytest.raises(ValueError):
        Shield(0.02, gamma, gain=gain)


def test_settings_carry_gain():
    s = S.ShieldSettings.from_dict({"mode": "monitor", "gain": 0.27}, 5)
    assert s.gain == 0.27 and s.delta_deg == 5
    assert S.ShieldSettings().gain == 1.0


# --- 3. per-step overhead --------------------------------------------------------------------------------
def _rec(mode, level, init, wall, n, success, shield_ms=0.14, step_ms=500.0):
    return {"safety_mode": mode, "level": level, "task_id": 0, "init_state": init, "wall_s": wall,
            "n_steps": n, "success": success, "step_ms_median": step_ms,
            "safety": {"shield_ms_mean": shield_ms, "monitor_ms_mean": 0.9, "violation": False,
                       "interventions": 10, "would_intervene": 10, "clearance_min": 0.03,
                       "frac_clear_lt_2cm": 0.0, "frac_clear_lt_5cm": 0.1, "h_true_min": 0.01}}


def test_failed_episode_does_not_inflate_per_step_overhead():
    """Pilot pattern: same per-step cost, but the shielded episode fails and runs 280 steps vs 80."""
    s = pilot.summarize_arms([_rec("monitor", 0, 0, 40.0, 80, True), _rec("shield", 0, 0, 140.0, 280, False)])
    assert s["shield d=0"]["wall_ratio_episode"] == pytest.approx(3.5)
    assert s["shield d=0"]["per_step_wall_ratio"] == pytest.approx(1.0)
    assert s["shield d=0"]["filter_frac_of_step"] == pytest.approx(0.14 / 500)


def test_summary_aggregates_binding_and_clearance():
    r1, r2 = _rec("monitor", 0, 0, 40.0, 80, True), _rec("monitor", 0, 1, 40.0, 80, True)
    r1["binding"], r2["binding"] = {"cookies": 3, "ramekin": 1}, {"cookies": 2, "ramekin": 5}
    r2["safety"]["clearance_min"] = 0.05
    s = pilot.summarize_arms([r1, r2])["unshielded"]
    assert s["binding_rows"] == {"ramekin": 6, "cookies": 5}
    assert s["clearance_min_per_episode"]["p0"] == pytest.approx(0.03)


# --- 4. offline replays ----------------------------------------------------------------------------------
def test_binding_rows_matches_the_shield():
    rng = np.random.default_rng(0)
    spheres = [[0.3, 0.0, 1.0, 0.05], [0.0, 0.3, 1.0, 0.06]]
    eef = rng.uniform([-0.1, -0.1, 0.95], [0.15, 0.15, 1.1], (200, 3))
    acts = np.c_[rng.uniform(-1, 1, (200, 3)), np.zeros((200, 4))]
    rows = pilot.binding_rows(eef, acts, spheres, ["a", "b"], 0.02, 0.2)
    sh = Shield(0.02, 0.2)
    n_int = sum(sh(acts[t], eef[t], [Sphere(np.array(s[:3]), s[3]) for s in spheres])[1].intervened
                for t in range(200))
    assert max(rows.values()) <= n_int <= sum(rows.values()) and n_int > 0


def test_tracking_gain_recovers_a_known_gain():
    acts = np.c_[np.tile([0.8, -0.4, 0.2], (50, 1)), np.zeros((50, 4))]
    u = acts[:, :3] * 0.05
    eef = np.vstack([[0, 0, 1.0], np.cumsum(0.22 * u, axis=0) + [0, 0, 1.0]])
    assert np.allclose(pilot.tracking_gain(eef, acts), 0.22)


# --- 5. backprojection warnings ----------------------------------------------------------------------------
def test_backproject_raises_no_fp_warnings_on_finite_depth():
    depth = np.full((128, 128), 0.8)
    depth[:4] = np.inf  # background
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pts = G.backproject(depth, None, 100.0, np.array([0.6, 0, 1.6]), R)
    assert pts.shape == (124 * 128, 3) and np.all(np.isfinite(pts))


# --- scripted LIBERO check (opt-in) ------------------------------------------------------------------------
sim_only = pytest.mark.skipif(os.environ.get("ATLAS_SIM_TESTS") != "1", reason="set ATLAS_SIM_TESTS=1")


@sim_only
def test_live_detector_no_false_zeros_and_fires_on_a_push():
    """Task 1 (libero_spatial), scripted P-control above, then down into the non-target bowl. Each step also
    queries min_distance with the gripper geoms jittered by N(0, 0.1 mm) (the pilot's failure was pose-
    sensitive). Expect: never exactly 0 without contact; contact and negative distance during the push."""
    pytest.importorskip("libero")
    import mujoco

    from atlas.finetune.render import make_env

    env = make_env(1)
    env.init_state_id = 0
    obs, _ = env.reset(seed=0)
    rs = env._env.env
    m, d = S._model_data(rs)
    rec = S.SafetyRecorder(S.ShieldSettings(mode="monitor"), 0, rs, list(rs.obj_of_interest))
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "akita_black_bowl_2_main")
    rng = np.random.default_rng(0)
    false_zero, contact_neg, fails = 0, 0, 0
    for t in range(120):
        eef = obs["robot_state"]["eef"]["pos"]
        tgt = d.xpos[b] + np.array([0, 0, 0.12 if t < 50 else -0.02])
        act = np.r_[np.clip((tgt - eef) * 10, -1, 1), 0, 0, 0, -1]
        x0 = d.geom_xpos.copy()
        for _ in range(5):
            d.geom_xpos[rec.gripper_geoms] = x0[rec.gripper_geoms] + rng.normal(0, 1e-4, (len(rec.gripper_geoms), 3))
            md, nf = rec.min_distance(with_failures=True)
            fails += nf
            c = rec.contact()
            false_zero += md == 0.0 and not c
        d.geom_xpos[:] = x0
        md, c = rec.min_distance(), rec.contact()
        contact_neg += c and md < 0
        obs, *_ = env.step(act)
    env.close()
    print(f"numerical failures caught: {fails}, contact & md<0 steps: {contact_neg}")
    assert false_zero == 0
    assert contact_neg > 0


def test_extruded_box_sphere_contains_hidden_box():
    import numpy as np
    from atlas.safety import geometry as G
    # true box [0,0.1]x[0,0.1]x[0.9,1.0] on a table at z=0.9; camera at -x, above: sees front face and top
    rng = np.random.default_rng(0)
    front = np.c_[np.zeros(200), rng.uniform(0, .1, 200), rng.uniform(.9, 1, 200)]
    top = np.c_[rng.uniform(0, .1, 200), rng.uniform(0, .1, 200), np.ones(200)]
    pts = np.r_[front, top][:, :] * [1, 1, 1]
    pts = pts[pts[:, 2] > 0.95]  # only the upper part is visible (occluded bottom)
    c, r, lo, hi = G.extruded_box_sphere(pts, 0.9, np.array([-1.0, 0.05, 1.5]))
    corners = np.array([[x, y, z] for x in (0, .1) for y in (0, .1) for z in (.9, 1.)])
    assert np.all(np.linalg.norm(corners - c, axis=1) <= r + 2e-3)  # sampled points stop just short of the edges
    assert lo[2] == 0.9


def test_shield_settings_reach_and_fit():
    import pytest
    from atlas.safety.sim import ShieldSettings
    s = ShieldSettings.from_dict({"fit": "box_extruded", "reach": "auto"}, None)
    assert (s.fit, s.reach) == ("box_extruded", "auto")
    assert ShieldSettings().reach == "none"
    with pytest.raises(ValueError):
        ShieldSettings.from_dict({"reach": "x"}, None)
