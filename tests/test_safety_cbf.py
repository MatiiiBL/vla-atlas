"""Tests for the CBF shield prototype (atlas/safety), on synthetic data only: no MuJoCo, robosuite or lerobot."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atlas.safety import geometry as G  # noqa: E402
from atlas.safety.cbf import Sphere, barrier, cbf_filter, constraint, hildreth, project_halfspace  # noqa: E402
from atlas.safety.shield import OSC_POS_SCALE, Shield  # noqa: E402

H = W = 128
FOVY = 45.0


def render_sphere(centre, radius, pos, R, f, h=H, w=W):
    """Ray-traced depth (along the optical axis) and mask of one sphere, MuJoCo camera conventions."""
    v, u = np.mgrid[0:h, 0:w]
    dirs_c = np.stack([(u + 0.5 - w / 2) / f, -(v + 0.5 - h / 2) / f, -np.ones_like(u, float)], -1)
    dirs = dirs_c @ R.T  # world direction per pixel, with unit depth along the axis
    oc = pos - centre
    a = (dirs ** 2).sum(-1)
    bq = 2 * dirs @ oc
    disc = bq ** 2 - 4 * a * (oc @ oc - radius ** 2)
    mask = disc >= 0
    t = np.where(mask, (-bq - np.sqrt(np.where(mask, disc, 0))) / (2 * a), np.inf)
    return np.where(mask, t, np.inf), mask  # t is the depth because dirs have unit -z component


def scene(dist=1.2):
    centre = np.array([0.1, 0.05, 0.95])
    pos = centre + np.array([dist, 0.0, 0.5 * dist]) / np.sqrt(1.25)
    R = G.look_at(pos, centre)
    return centre, 0.04, pos, R, G.focal_from_fovy(FOVY, H)


def test_project_inverts_backproject():
    centre, r, pos, R, f = scene()
    depth, mask = render_sphere(centre, r, pos, R, f)
    pts = G.backproject(depth, mask, f, pos, R)
    u, v, d = G.project(pts, f, H, W, pos, R)
    vv, uu = np.nonzero(mask)
    assert np.allclose(u, uu) and np.allclose(v, vv) and np.allclose(d, depth[mask])


def test_zero_error_backprojection_recovers_centre():
    centre, r, pos, R, f = scene()
    depth, mask = render_sphere(centre, r, pos, R, f)
    assert mask.sum() > 50
    c, rad = G.fit_sphere_lsq(G.backproject(depth, mask, f, pos, R))
    assert np.linalg.norm(c - centre) < 1e-6 and abs(rad - r) < 1e-6
    # The bounding sphere of the visible cap is biased towards the camera but still holds the visible points.
    cb, rb = G.bounding_sphere(G.backproject(depth, mask, f, pos, R))
    assert np.linalg.norm(cb - centre) < r


@pytest.mark.parametrize("deg", [0.5, 1.0, 2.0, 5.0])
def test_yaw_error_moves_centre_by_distance_times_tan(deg):
    # A horizontal camera, so the yaw is about an axis through the optical centre, perpendicular to the ray.
    centre, r = np.array([0.0, 0.0, 1.0]), 0.04
    pos = np.array([1.5, 0.0, 1.0])
    R = G.look_at(pos, centre)
    f = G.focal_from_fovy(FOVY, H)
    depth, mask = render_sphere(centre, r, pos, R, f)
    pos_b, R_b = G.perturb_extrinsics(pos, R, yaw_deg=deg)
    c, _ = G.fit_sphere_lsq(G.backproject(depth, mask, f, pos_b, R_b))
    err = np.linalg.norm(c - centre)
    dist = np.linalg.norm(pos - centre)
    assert err == pytest.approx(2 * dist * np.sin(np.deg2rad(deg) / 2), rel=1e-6)
    assert err == pytest.approx(dist * np.tan(np.deg2rad(deg)), rel=1e-2)  # chord vs tan: 0.3% apart at 5 degrees


def test_orbit_about_pivot_matches_apply_camera_geometry():
    centre, r, pos, R, f = scene()
    pivot = centre.copy()
    pos_b, R_b = G.perturb_extrinsics(pos, R, yaw_deg=10, pivot=pivot)
    assert np.linalg.norm(pos_b - pivot) == pytest.approx(np.linalg.norm(pos - pivot))
    assert pos_b[2] == pytest.approx(pos[2])
    depth, mask = render_sphere(centre, r, pos, R, f)
    c, _ = G.fit_sphere_lsq(G.backproject(depth, mask, f, pos_b, R_b))
    assert np.linalg.norm(c - centre) < 1e-6  # the pivot itself does not move under an orbit


def test_translation_error_shifts_points():
    centre, r, pos, R, f = scene()
    depth, mask = render_sphere(centre, r, pos, R, f)
    t = np.array([0.01, -0.02, 0.005])
    pos_b, R_b = G.perturb_extrinsics(pos, R, translation=t)
    c, _ = G.fit_sphere_lsq(G.backproject(depth, mask, f, pos_b, R_b))
    assert np.allclose(c - centre, t, atol=1e-6)


def test_ellipsoid_encloses_points():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) * [0.05, 0.02, 0.01] + [0.1, 0.2, 0.9]
    c, A = G.bounding_ellipsoid(pts)
    q = np.einsum("ni,ij,nj->n", pts - c, A, pts - c)
    assert q.max() <= 1 + 1e-9


def run_loop(p0, goal, true_obs, est_obs, margin, steps=200, gamma=0.5, gain=0.3, rng=None):
    """Closed loop: proportional reach to `goal`, filtered against the estimate; returns min true h."""
    p = np.array(p0, float)
    hmin = np.inf
    for _ in range(steps):
        u_ref = np.clip(gain * (goal - p), -0.05, 0.05)
        if rng is not None:
            u_ref = u_ref + rng.normal(scale=0.01, size=3)
        res = cbf_filter(p, u_ref, est_obs, margin, gamma)
        p = p + res.u
        hmin = min(hmin, min(barrier(p, o) for o in true_obs))
    return hmin, p


def test_cbf_keeps_h_nonnegative_with_perfect_geometry():
    rng = np.random.default_rng(1)
    obs = [Sphere(np.array([0.0, 0.0, 0.0]), 0.1)]
    for _ in range(20):
        p0 = np.array([-0.4, 0.0, 0.0]) + rng.normal(scale=0.03, size=3)
        hmin, _ = run_loop(p0, np.array([0.4, 0.0, 0.0]), obs, obs, 0.0, rng=rng)
        assert hmin >= -1e-12


def test_cbf_two_obstacles_with_hildreth():
    obs = [Sphere(np.array([0.0, 0.06, 0.0]), 0.08), Sphere(np.array([0.0, -0.06, 0.0]), 0.08)]
    hmin, _ = run_loop([-0.4, 0.0, 0.0], np.array([0.4, 0.0, 0.0]), obs, obs, 0.0)
    assert hmin >= -1e-9


def test_margin_covers_localisation_error():
    true = Sphere(np.array([0.0, 0.0, 0.0]), 0.1)
    e = 0.03
    est = [Sphere(true.centre + np.array([0.0, e, 0.0]), true.radius)]  # estimate shifted sideways by e
    p0, goal = np.array([-0.4, -0.01, 0.0]), np.array([0.4, -0.01, 0.0])
    h_unsafe, _ = run_loop(p0, goal, [true], est, margin=0.0)
    assert h_unsafe < 0  # with no margin the miscalibrated shield lets the arm into the true obstacle
    for m in (e, 1.5 * e):
        h_safe, _ = run_loop(p0, goal, [true], est, margin=m)
        assert h_safe >= -1e-12


def test_hildreth_matches_closed_form_on_one_constraint():
    rng = np.random.default_rng(2)
    for _ in range(50):
        u_ref, a, b = rng.normal(size=3), rng.normal(size=3), rng.normal()
        u1 = project_halfspace(u_ref, a, b)
        u2, ok = hildreth(u_ref, a[None], np.array([b]))
        assert ok and np.allclose(u1, u2, atol=1e-9)


def test_constraint_is_sufficient_for_discrete_cbf():
    rng = np.random.default_rng(3)
    o = Sphere(np.zeros(3), 0.1)
    for _ in range(200):
        p = rng.normal(size=3) * 0.3
        if barrier(p, o) < 0:
            continue
        a, b = constraint(p, o, 0.0, 0.5)
        u = project_halfspace(rng.normal(size=3) * 0.1, a, b)
        assert barrier(p + u, o) >= 0.5 * barrier(p, o) - 1e-12


def test_shield_scales_and_passes_rotation_and_gripper():
    sh = Shield(margin=0.0)
    eef = np.array([-0.2, 0.0, 0.0])
    obs = [Sphere(np.zeros(3), 0.1)]
    far = sh(np.array([0.0, 0.0, 1.0, 0.1, -0.2, 0.3, -1.0]), eef, obs)
    assert not far[1].intervened and np.allclose(far[0], [0, 0, 1, 0.1, -0.2, 0.3, -1])
    act = np.array([1.0, 0.0, 0.0, 0.1, -0.2, 0.3, -1.0])
    p = eef.copy()
    for _ in range(40):
        out, res = sh(act, p, obs)
        assert np.all(np.abs(out[:3]) <= 1) and np.allclose(out[3:], act[3:])
        p = p + out[:3] * OSC_POS_SCALE
        assert barrier(p, obs[0]) >= -1e-9
    assert res.intervened and res.feasible


def test_hildreth_reports_infeasible():
    # u_x >= 1 and -u_x >= 0 cannot both hold.
    u, ok = hildreth(np.zeros(3), np.array([[1.0, 0, 0], [-1.0, 0, 0]]), np.array([1.0, 0.0]))
    assert not ok


def test_hildreth_matches_kkt_on_two_active_constraints():
    # min ||u - u_ref||^2 s.t. u_x >= 1, u_y >= 2: the optimum is the componentwise max.
    u_ref = np.array([0.0, 0.0, 0.3])
    u, ok = hildreth(u_ref, np.array([[1.0, 0, 0], [0, 1.0, 0]]), np.array([1.0, 2.0]))
    assert ok and np.allclose(u, [1.0, 2.0, 0.3], atol=1e-8)


def test_filter_falls_back_to_stop_when_solver_hits_cap(monkeypatch):
    import atlas.safety.cbf as C
    monkeypatch.setattr(C, "hildreth", lambda u_ref, A, b: (np.asarray(u_ref) * 10, False))
    obs = [Sphere(np.zeros(3), 0.1), Sphere(np.array([0.0, 0.5, 0.0]), 0.1)]
    p = np.array([-0.2, 0.0, 0.0])
    res = C.cbf_filter(p, np.array([0.05, 0.0, 0.0]), obs)
    assert res.feasible and np.allclose(res.u, 0)
    for o in obs:
        a, b = constraint(p, o, 0.0, 0.5)
        assert a @ res.u >= b


def test_shield_box_holds_under_large_reference():
    sh = Shield(margin=0.02)
    obs = [Sphere(np.array([0.0, 0.0, 0.0]), 0.1)]
    out, res = sh(np.array([5.0, -5.0, 5.0, 0, 0, 0, 1.0]), np.array([-0.3, 0.0, 0.0]), obs)
    assert np.all(np.abs(res.u) <= OSC_POS_SCALE + 1e-9) and res.feasible
