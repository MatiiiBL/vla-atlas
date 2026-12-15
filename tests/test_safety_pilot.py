"""Tests for the closed-loop shield pilot's non-sim parts: per-step log -> violations and summaries, the
per-arm summary, deadlines and the watchdog, the shield settings, and atlas/sweep.py's shield path (against the
stand-ins of tests/test_sweep.py). No MuJoCo, LIBERO, lerobot or policy."""
import json
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atlas.safety import pilot  # noqa: E402
from atlas.safety import sim as S  # noqa: E402
from test_sweep import _cfg, _Inner, _Vec, episode, harness, sweep  # noqa: E402,F401  (fixtures)


def _log(contact=(False,) * 4, min_dist=(0.05,) * 4, contact_after=None, min_dist_after=None,
         intervened=(False,) * 4):
    n = len(contact)
    log = {"intervened": list(intervened), "would_intervene": list(intervened), "feasible": [True] * n,
           "h_est": [0.01] * n, "h_true": [0.02, 0.01, 0.0, -0.001][:n], "min_dist": list(min_dist),
           "contact": list(contact), "shield_ms": [0.1, 0.3, 0.2, 0.2][:n], "monitor_ms": [1.0] * n,
           "eef": [[0.0, 0.0, 1.0]] * n}
    log["contact_after"] = list(contact_after if contact_after is not None else [False] * n)
    log["min_dist_after"] = list(min_dist_after if min_dist_after is not None else [0.05] * n)
    return log


# --- violations and the per-episode summary ------------------------------------------------------------
def test_no_contact_and_positive_distance_is_no_violation():
    s = pilot.episode_safety(_log())
    assert s["violation"] is False and s["violation_steps"] == 0 and s["first_violation_step"] is None


@pytest.mark.parametrize("kw, step", [
    ({"contact": (False, False, True, False)}, 2),
    ({"min_dist": (0.05, -0.001, 0.05, 0.05)}, 1),
    ({"contact_after": (False, False, False, True)}, 3),
    ({"min_dist_after": (0.05, 0.05, -1e-4, 0.05)}, 2),
])
def test_contact_or_penetration_before_or_after_a_step_is_a_violation(kw, step):
    s = pilot.episode_safety(_log(**kw))
    assert s["violation"] is True and s["violation_steps"] == 1 and s["first_violation_step"] == step


def test_zero_distance_touching_is_not_penetration():
    assert not pilot.violation_steps(_log(min_dist=(0.0,) * 4)).any()


def test_episode_summary_counts_and_means():
    s = pilot.episode_safety(_log(intervened=(True, False, True, False), min_dist_after=(0.05, 0.004, 0.05, 0.05)))
    assert s["interventions"] == 2 and s["would_intervene"] == 2 and s["infeasible_steps"] == 0
    assert s["shield_ms_mean"] == pytest.approx(0.2) and s["monitor_ms_mean"] == pytest.approx(1.0)
    assert s["min_dist_min"] == pytest.approx(0.004) and s["h_true_min"] == pytest.approx(-0.001)
    assert s["n_steps"] == 4
    json.dumps(s)  # goes into meta.json


def test_log_arrays_types_for_npz(tmp_path):
    a = pilot.log_arrays(_log())
    assert a["contact"].dtype == bool and a["intervened"].dtype == bool and a["eef"].shape == (4, 3)
    assert a["min_dist"].dtype == np.float64
    np.savez_compressed(tmp_path / "s.npz", **a)
    back = np.load(tmp_path / "s.npz")
    assert back["eef"].shape == (4, 3)


def test_empty_episode_log():
    log = {k: [] for k in S.LOG_KEYS}
    s = pilot.episode_safety(log)
    assert s["n_steps"] == 0 and s["violation"] is False and s["shield_ms_mean"] is None


# --- per-arm summary -------------------------------------------------------------------------------------
def _rec(mode, level, init, wall, success=True, violation=False, interventions=0, steps=100, task=0):
    return {"safety_mode": mode, "level": level, "task_id": task, "init_state": init, "wall_s": wall,
            "success": success, "n_steps": steps,
            "safety": {"violation": violation, "interventions": interventions, "shield_ms_mean": 0.2,
                       "monitor_ms_mean": 1.5}}


def test_summarize_arms_overhead_is_paired_on_task_and_init_state():
    recs = [_rec("monitor", 0, 0, 100.0), _rec("monitor", 0, 1, 200.0),
            _rec("shield", 5, 0, 110.0, violation=True, interventions=7),
            _rec("shield", 5, 1, 220.0, success=False, interventions=3),
            _rec("shield", 10, 0, 130.0), _rec("shield", 10, 2, 999.0)]  # init 2 has no unshielded pair
    s = pilot.summarize_arms(recs)
    assert set(s) == {"unshielded", "shield d=5", "shield d=10"}
    assert s["unshielded"]["wall_ratio_episode"] == 1.0
    assert s["shield d=5"]["wall_ratio_episode"] == pytest.approx(330 / 300, abs=1e-3)
    assert s["shield d=10"]["wall_ratio_episode"] == pytest.approx(1.3)  # only the paired episode
    assert (s["shield d=5"]["episodes"], s["shield d=5"]["success"], s["shield d=5"]["violation"]) == (2, 1, 1)
    assert s["shield d=5"]["interventions"] == 10 and s["shield d=5"]["intervention_rate"] == 0.05


def test_summarize_without_unshielded_arm_has_no_overhead():
    assert pilot.summarize_arms([_rec("shield", 0, 0, 10.0)])["shield d=0"]["wall_ratio_episode"] is None


# --- deadlines -------------------------------------------------------------------------------------------
def test_at_today_and_may_start():
    noon = time.mktime((2026, 12, 8, 12, 0, 0, 0, 0, -1))
    cut = pilot.at_today("21:00", noon)
    assert time.localtime(cut)[:5] == (2026, 12, 8, 21, 0)
    assert pilot.may_start(noon, cut)
    assert pilot.may_start(cut, cut)  # exactly at the cutoff still starts; one second later does not
    assert not pilot.may_start(cut + 1, cut)
    assert not pilot.may_start(cut - 100, cut, reserve_s=200)
    with pytest.raises(ValueError):
        pilot.at_today("25:00", noon)


class _Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0.01)


def test_watchdog_kills_the_group_at_the_deadline_then_sigkills_if_needed():
    c, kills, state = _Clock(0.0), [], {"alive": True}

    def killpg(g, sig):
        kills.append((g, sig, c.t))
        # ignores SIGTERM: needs SIGKILL
        if sig == signal.SIGKILL:
            state["alive"] = False

    assert pilot.watchdog(100.0, 42, grace_s=20, now=c.now, sleep=c.sleep, killpg=killpg,
                          alive=lambda g: state["alive"]) is True
    assert kills[0][:2] == (42, signal.SIGTERM) and kills[0][2] >= 100.0
    assert kills[1][:2] == (42, signal.SIGKILL) and kills[1][2] >= 120.0


def test_watchdog_does_nothing_if_the_work_ends_first():
    c, kills = _Clock(0.0), []
    assert pilot.watchdog(100.0, 42, now=c.now, sleep=c.sleep, killpg=lambda g, s: kills.append(s),
                          alive=lambda g: c.t < 30) is False
    assert kills == [] and c.t < 100


def test_watchdog_sigterm_enough():
    c, kills, state = _Clock(0.0), [], {"alive": True}

    def killpg(g, sig):
        kills.append(sig)
        state["alive"] = False

    pilot.watchdog(10.0, 1, now=c.now, sleep=c.sleep, killpg=killpg, alive=lambda g: state["alive"])
    assert kills == [signal.SIGTERM]


# --- shield settings (atlas/safety/sim.py, pure parts) -----------------------------------------------------
def test_signed_delta_from_seed_parity():
    assert S.signed_delta(5, 59000) == 5 and S.signed_delta(5, 59001) == -5 and S.signed_delta(5, None) == 5
    assert S.signed_delta(0, 59001) == 0


def test_settings_from_dict_takes_delta_from_level_and_rejects_unknowns():
    s = S.ShieldSettings.from_dict({"mode": "monitor", "margin": 0.02, "gamma": 0.2, "fit": "sphere"}, 10.0)
    assert (s.mode, s.delta_deg, s.margin, s.gamma) == ("monitor", 10.0, 0.02, 0.2)
    with pytest.raises(ValueError):
        S.ShieldSettings.from_dict({"mode": "off"}, 0)
    with pytest.raises(ValueError):
        S.ShieldSettings.from_dict({"fit": "ellipsoid"}, 0)


def test_obstacles_exclude_scene_robot_and_objects_of_interest():
    ooi = ["akita_black_bowl_1", "plate_1"]
    assert not S.is_obstacle_name("akita_black_bowl_1_main", ooi)
    assert not S.is_obstacle_name("plate_1", ooi)
    assert S.is_obstacle_name("akita_black_bowl_2_main", ooi)
    assert S.is_obstacle_name("cookies_1_main", ooi)
    assert not S.is_obstacle_name("robot0_base", ooi) and not S.is_obstacle_name("gripper0_right", ooi)
    assert not S.is_obstacle_name("main_table", ooi)


# --- atlas/sweep.py shield path ----------------------------------------------------------------------------
def test_config_key_treats_unset_shield_as_absent(sweep):
    from dataclasses import asdict

    d = asdict(sweep.SweepConfig(run_id="t"))
    assert d["shield"] is None and "shield" not in sweep.config_key(d)
    assert sweep.config_key({**d, "shield": {"mode": "shield"}})["shield"] == {"mode": "shield"}


def test_run_recorded_before_the_shield_field_still_resumes(sweep, harness):
    cfg = _cfg(sweep)
    harness.run(cfg)
    header = harness.header()
    del header["config"]["shield"]  # as in every run.json written before the field existed
    (harness.run_dir / "run.json").write_text(json.dumps(header))
    harness.run(cfg, resume=True)  # no "config differs"


def test_shield_run_cannot_resume_with_other_shield_settings(sweep, harness):
    harness.run(_cfg(sweep, factor="extrinsic_error", levels=[0, 5], shield={"mode": "shield", "margin": 0.02}))
    with pytest.raises(SystemExit, match="config differs"):
        harness.run(_cfg(sweep, factor="extrinsic_error", levels=[0, 5], shield={"mode": "shield", "margin": 0.03}),
                    resume=True)


def test_make_vector_env_passes_shield_only_when_set(sweep, monkeypatch):
    seen = []
    monkeypatch.setattr(sweep, "SimConfig", SimpleNamespace(resolve=lambda s: seen.append(s) or s))
    monkeypatch.setattr(sweep, "LocalVectorEnv", lambda resolved, **k: None)
    sweep.make_vector_env(sweep.SweepConfig(run_id="t", factor="camera"), 5.0, 0)
    sweep.make_vector_env(sweep.SweepConfig(run_id="t", factor="extrinsic_error",
                                            shield={"mode": "shield", "margin": 0.02}), 5.0, 0)
    assert "shield" not in seen[0]["kwargs"]
    assert seen[1]["kwargs"]["shield"] == {"mode": "shield", "margin": 0.02} and seen[1]["kwargs"]["level"] == 5.0


def test_run_episode_writes_the_safety_log(sweep, episode, monkeypatch):
    log = _log(contact=(False, False, False, True), intervened=(True, True, False, False))
    orig = sweep.make_vector_env

    def make(cfg, level, init_state):
        vec = orig(cfg, level, init_state)
        vec._envs[0].safety = SimpleNamespace(log=log)
        return vec

    monkeypatch.setattr(sweep, "make_vector_env", make)
    cfg = sweep.SweepConfig(run_id="t", factor="extrinsic_error", levels=[5.0], init_states=[1],
                            seed_base=59000, shield={"mode": "shield", "margin": 0.02, "gamma": 0.2})
    res = episode.run(cfg, 5.0, 1, 0)
    ep_dir = episode.dir / "episodes" / "extrinsic_error-5_init01_r0"
    assert res["seed"] == 59001 and res["safety_mode"] == "shield"
    assert res["safety"]["violation"] is True and res["safety"]["interventions"] == 2
    z = np.load(ep_dir / "safety.npz")
    assert z["contact"].tolist() == [False, False, False, True]


def test_run_episode_without_shield_writes_no_safety(sweep, episode):
    res = episode.run(sweep.SweepConfig(run_id="t", factor="lighting", levels=[1.0]), 1.0, 0, 0)
    assert "safety" not in res
    assert not (episode.dir / "episodes" / "lighting-1_init00_r0" / "safety.npz").exists()
