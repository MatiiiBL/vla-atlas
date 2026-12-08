"""Tests of scripts/failure_modes.py on synthetic trajectories (no recorded episode is read)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import failure_modes as F  # noqa: E402

B = F.DEFAULT_BODIES
IX = {n: i for i, n in enumerate(B)}
HOME = np.array([0.0, 0.0, 1.20])
OBJ = {"akita_black_bowl_1_main": (0.00, 0.00, 0.90), "akita_black_bowl_2_main": (0.25, 0.00, 0.90),
       "glazed_rim_porcelain_ramekin_1_main": (-0.25, 0.00, 0.90), "cookies_1_main": (0.00, 0.30, 0.90),
       "plate_1_main": (0.00, -0.25, 0.90)}


def trajectory(eef, width, lifts=None, T=280):
    """eef(t) -> xyz, width(t) -> metres, lifts: {object: (t0, metres)} raises the object (and keeps it up)."""
    p = np.zeros((T + 1, len(B), 7), np.float32)
    p[:, :, 3] = 1.0  # identity quaternions
    for o, xyz in OBJ.items():
        p[:, IX[o], :3] = xyz
    for t in range(T + 1):
        e = np.asarray(eef(t), float)
        w = width(t)
        p[t, IX[F.EEF], :3] = e
        p[t, IX[F.TIP1], :3] = e + [0, w / 2, 0]
        p[t, IX[F.TIP2], :3] = e - [0, w / 2, 0]
    for o, (t0, dz) in (lifts or {}).items():
        p[t0:, IX[o], 2] += dz
    return p


def reach_then(target, t_arrive=60):
    """Move linearly from HOME to 3 cm above `target` (xyz) by t_arrive, then stay there."""
    goal = np.array(target) + [0.0, 0.0, 0.03]
    return lambda t: HOME + (goal - HOME) * min(t, t_arrive) / t_arrive


def close_at(t_close):
    return lambda t: 0.097 if t < t_close else 0.02


def wander(t):  # keeps moving: a 10 cm circle at height, never near an object
    return HOME + [0.10 * np.cos(t / 10), 0.10 * np.sin(t / 10) + 0.5, 0.0]


def cls(p, success=False):
    return F.classify(p, B, success)["category"]


def test_success_is_success_whatever_happened():
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.1)})
    assert cls(p, success=True) == "success"


def test_lift_no_place():
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.08)})
    assert cls(p) == "lift_no_place"


def test_lift_no_place_beats_wrong_object():
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70),
                   lifts={F.TARGET: (80, 0.08), "akita_black_bowl_2_main": (90, 0.05)})
    assert cls(p) == "lift_no_place"


def test_wrong_object_lifted():
    p = trajectory(reach_then(OBJ["akita_black_bowl_2_main"]), close_at(70),
                   lifts={"akita_black_bowl_2_main": (80, 0.05)})
    assert cls(p) == "wrong_object"


def test_wrong_object_first_grasp_at_distractor_without_lift():
    p = trajectory(reach_then(OBJ["glazed_rim_porcelain_ramekin_1_main"]), close_at(70))
    r = F.classify(p, B, False)
    assert r["category"] == "wrong_object" and r["first_close_near"] == "glazed_rim_porcelain_ramekin_1_main"


def test_grasp_miss_near_target():
    off = np.array(OBJ[F.TARGET]) + [0.07, 0.0, 0.0]  # closes 7 cm from the bowl's origin, nothing lifted
    p = trajectory(reach_then(off), close_at(70))
    assert cls(p) == "grasp_miss"


def test_grasp_miss_requires_reach():
    near_miss = np.array(OBJ[F.TARGET]) + [0.0, 0.12, 0.0]  # 12 cm: a near miss is still a grasp miss
    assert cls(trajectory(reach_then(near_miss), close_at(70))) == "grasp_miss"
    far = np.array(OBJ[F.TARGET]) + [0.15, 0.15, 0.0]  # 21 cm from the target, >= 18 cm from every other object
    p = trajectory(reach_then(far), close_at(70))
    assert F.classify(p, B, False)["first_close_near"] is None
    assert cls(p) == "freeze"  # it then sits still for the rest of the episode


def test_lift_threshold():
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, F.LIFT_M * 0.9)})
    assert cls(p) == "grasp_miss"  # a 1.8 cm nudge is not a lift
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, F.LIFT_M * 1.1)})
    assert cls(p) == "lift_no_place"


def test_a_tipped_bowl_is_not_a_lift():
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.05)})
    p[80 + F.LIFT_STEPS - 1:, IX[F.TARGET], 2] -= 0.05  # up for LIFT_STEPS - 1 steps, then back down
    r = F.classify(p, B, False)
    assert r["lift"][F.TARGET] >= F.LIFT_M and not r["lifted"][F.TARGET] and r["category"] == "grasp_miss"
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.05)})
    p[80 + F.LIFT_STEPS:, IX[F.TARGET], 2] -= 0.05  # up for exactly LIFT_STEPS steps
    assert cls(p) == "lift_no_place"


def test_lift_outcome_and_phase():
    held = F.classify(trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.08)}), B, False)
    assert held["lift_outcome"] == "held" and held["phase"] == "lift_no_place"
    p = trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.08)})
    p[200:, IX[F.TARGET], :3] = np.array(OBJ["plate_1_main"]) + [0.05, 0.0, 0.0]  # set down 5 cm off-centre
    assert F.classify(p, B, False)["lift_outcome"] == "on_plate"
    p[200:, IX[F.TARGET], :3] = np.array(OBJ["plate_1_main"]) + [0.30, 0.0, 0.0]
    assert F.classify(p, B, False)["lift_outcome"] == "elsewhere"
    miss = F.classify(trajectory(reach_then(np.array(OBJ[F.TARGET]) + [0.07, 0, 0]), close_at(70)), B, False)
    assert miss["phase"] == "no_lift" and miss["lift_outcome"] is None


def test_freeze_and_drift():
    still = trajectory(lambda t: HOME + [0, 0.5, 0], lambda t: 0.097)
    assert cls(still) == "freeze"
    moving = trajectory(wander, lambda t: 0.097 if (t // 40) % 2 == 0 else 0.02)  # closes in empty space
    r = F.classify(moving, B, False)
    assert r["category"] == "drift" and not r["stalled"] and r["close_events"] >= 3


def test_grasp_miss_beats_freeze_and_stalled_is_reported():
    off = np.array(OBJ[F.TARGET]) + [0.07, 0.0, 0.0]
    r = F.classify(trajectory(reach_then(off), close_at(70)), B, False)
    assert r["category"] == "grasp_miss" and r["stalled"]


def test_deterministic_and_shape_checked():
    p = trajectory(wander, lambda t: 0.097)
    assert F.classify(p, B, False) == F.classify(p.copy(), B, False)
    with pytest.raises(ValueError):
        F.classify(p[:, :-1], B, False)


# --- the category family -------------------------------------------------------------------------------------
def ep(level, init, seed, success, eid):
    return {"episode_id": eid, "factor": "camera", "level": float(level), "init_state": init, "seed": seed,
            "success": bool(success), "n_steps": 280}


def write_run(root, name, rule, inits=range(12), seeds=(0, 1)):
    """rule(level, init, seed) -> category; writes episodes.jsonl, run.json and poses.npy per episode."""
    d = root / name
    eps = []
    make = {
        "success": lambda: trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.1)}),
        "lift_no_place": lambda: trajectory(reach_then(OBJ[F.TARGET]), close_at(70), lifts={F.TARGET: (80, 0.08)}),
        "wrong_object": lambda: trajectory(reach_then(OBJ["akita_black_bowl_2_main"]), close_at(70)),
        "grasp_miss": lambda: trajectory(reach_then(np.array(OBJ[F.TARGET]) + [0.07, 0, 0]), close_at(70)),
        "freeze": lambda: trajectory(lambda t: HOME + [0, 0.5, 0], lambda t: 0.097),
        "drift": lambda: trajectory(wander, lambda t: 0.097),
    }
    for s in seeds:
        for i in inits:
            for lv in (0.0, 20.0, 30.0):
                c = rule(lv, i, s)
                eid = f"camera-{lv:g}_init{i:02d}_s{s}"
                (d / "episodes" / eid).mkdir(parents=True)
                np.save(d / "episodes" / eid / "poses.npy", make[c]())
                eps.append(ep(lv, i, s, c == "success", eid))
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    (d / "run.json").write_text("{}")
    return d


def test_family_finds_the_category_that_carries_the_extra_drop(tmp_path):
    # reference: fails at +20/+30 by drifting on even layouts; quantised: the same, plus grasp misses under the
    # shift on every layout
    # (10 layouts carry the grasp misses, so the smallest sign-flip p is 2/2^10, below .05/5)
    ref = write_run(tmp_path, "ref", lambda lv, i, s: "drift" if lv > 0 and i % 2 == 0 else "success",
                    inits=range(20))
    q = write_run(tmp_path, "q", lambda lv, i, s: ("drift" if i % 2 == 0 else "grasp_miss") if lv > 0 else "success",
                  inits=range(20))
    cats = {"ref": F.load_categories([ref], "ref"), "q": F.load_categories([q], "q")}
    out = F.category_family(cats, [("H", "ref", "q", "camera", [20.0, 30.0])])
    t = out["tests"]
    assert len(out["holm_over"]) == 5
    assert t["H:grasp_miss"]["delta"] == pytest.approx(0.5) and t["H:grasp_miss"]["decision"].startswith("more")
    assert t["H:drift"]["delta"] == pytest.approx(0.0) and t["H:drift"]["decision"] == "not significant"
    # the category interactions add up to minus the success interaction
    import analyze_quant as Q
    succ = Q.interaction({k: c == "success" for k, c in cats["ref"].items()},
                         {k: c == "success" for k, c in cats["q"].items()}, "camera", [20.0, 30.0])
    assert sum(t[f"H:{c}"]["delta"] for c in F.CATEGORIES) == pytest.approx(-succ["delta"])


def test_main_end_to_end(tmp_path):
    write_run(tmp_path, "ref", lambda lv, i, s: "freeze" if lv == 30.0 and i < 3 else "success", inits=range(6))
    write_run(tmp_path, "q", lambda lv, i, s: "wrong_object" if lv > 0 and i < 4 else "success", inits=range(6))
    out = tmp_path / "o.json"
    F.main(["--arm", "ref=ref,ref-later", "--arm", "q=q", "--test", "H=ref:q:camera:20,30", "--runs-dir",
            str(tmp_path), "--allow-missing", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["missing_runs"] == {"ref": ["ref-later"]}
    assert res["tests"]["H:wrong_object"]["delta"] > 0 and res["tests"]["H:freeze"]["delta"] < 0
