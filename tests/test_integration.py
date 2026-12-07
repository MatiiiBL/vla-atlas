"""Tests for the lerobot integration (atlas/integration.py), without building a LIBERO scene.

lerobot's LiberoEnv creates its simulator lazily, so SceneLiberoEnv is constructed for real here (from a stand-in
task suite) and its reset runs lerobot's own reset against a stand-in simulator. Needs lerobot, libero and the
LIBERO assets (scripts/fetch.py); skipped otherwise.
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("libero")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

try:
    from atlas import integration as I  # noqa: E402
except FileNotFoundError as e:  # LIBERO assets not fetched
    pytest.skip(str(e), allow_module_level=True)
from lerobot.sim.integrations.libero import LiberoEnv  # noqa: E402

from atlas import factors  # noqa: E402

STOCK = "pick up the black bowl between the plate and the ramekin and place it on the plate"
GREEN = STOCK.replace("black bowl", "green bowl")


class Suite:
    """What LiberoEnv reads from a LIBERO benchmark suite when it is built."""

    def get_task(self, i):
        return SimpleNamespace(name=f"task{i}", language=STOCK, problem_folder="libero_spatial", bddl_file="t.bddl")


class Sim:
    """What LiberoEnv.reset and SceneLiberoEnv touch on LIBERO's OffScreenRenderEnv; logs every call."""

    def __init__(self):
        self.log = []
        self.robots = []
        self.model = object()
        self.sim = SimpleNamespace(model=SimpleNamespace(_model=self.model))
        self.env = SimpleNamespace(_get_observations=self._render)  # the robosuite env the factors act on

    def _render(self, force_update=False):
        self.log.append(("render", force_update))
        return {"frame": "with factor"}

    def seed(self, seed):
        self.log.append(("seed", seed))

    def reset(self):
        self.log.append(("reset",))
        return {"frame": "reset"}

    def set_init_state(self, state):
        self.log.append(("init_state", int(state[0])))
        return {"frame": "init state"}

    def step(self, action):
        return {"frame": "settled"}, 0.0, False, {}


def make(**kw) -> I.SceneLiberoEnv:
    return I.SceneLiberoEnv(task_suite=Suite(), task_id=0, task_suite_name="libero_spatial", init_states=False, **kw)


@pytest.fixture
def ready(monkeypatch):
    """make(...) with a stand-in simulator attached, 50 stored initial states, and factors.apply logged."""
    def build(**kw):
        env = make(**kw)
        env._env = sim = Sim()
        env.init_states, env._init_states = True, np.arange(50).reshape(50, 1)  # state i is [i]
        env._format_raw_obs = dict
        monkeypatch.setattr(factors, "apply", lambda target, f, lv: sim.log.append(("apply", target, f, lv))
                            or {"factor": f, "level": lv})
        return env, sim
    return build


def test_register_lets_lerobot_load_this_module_by_name(monkeypatch):
    monkeypatch.setitem(sys.modules, f"lerobot.sim.integrations.{I.NAME}", None)
    I.register()
    assert importlib.import_module(f"lerobot.sim.integrations.{I.NAME}") is I


@pytest.mark.parametrize("factor, level, instruction, given", [
    (None, None, None, STOCK),
    ("colour", 2.0, None, STOCK),     # colour arm: the instruction still says "black bowl"
    ("colour", 12.0, None, GREEN),    # wording arm
    ("camera", 20.0, None, STOCK),
    ("colour", 12.0, "stack the bowls", "stack the bowls"),  # an explicit instruction wins
])
def test_instruction_given_to_the_policy(factor, level, instruction, given):
    env = make(factor=factor, level=level, instruction=instruction)
    assert env.task_description == given
    assert env.stock_instruction == STOCK
    assert env._env is None  # nothing built yet


def test_reset_applies_the_factor_after_the_initial_state_and_returns_the_rerendered_frame(ready):
    env, sim = ready(factor="colour", level=12.0, episode_index=3)
    obs, info = env.reset(seed=7)
    assert obs == {"frame": "with factor"}  # not lerobot's frame, rendered before the factor
    assert info == {"is_success": False}
    assert env.factor_info == {"factor": "colour", "level": 12.0}
    names = [e[0] for e in sim.log]
    assert names.index("init_state") < names.index("apply") < names.index("render")
    assert ("init_state", 3) in sim.log and ("render", True) in sim.log
    assert sim.log[names.index("apply")][1] is sim.env  # the robosuite env, whose sim.model factors edit
    assert env.atlas_init_state_id() == 3


@pytest.mark.parametrize("factor, level", [(None, None), ("lighting", None)])
def test_reset_without_a_factor_level_returns_lerobots_observation(ready, factor, level):
    env, sim = ready(factor=factor, level=level)
    obs, _ = env.reset(seed=0)
    assert obs == {"frame": "settled"}
    assert not any(e[0] in ("apply", "render") for e in sim.log)
    assert env.factor_info == {}


def test_every_reset_reapplies_the_factor_and_reports_the_initial_state_it_used(ready):
    # A hard reset rebuilds the model, so the factor is applied again each time.
    env, sim = ready(factor="lighting", level=0.35, episode_index=1, n_envs=2)
    used = []
    for seed in (0, 1):
        env.reset(seed=seed)
        used.append(env.atlas_init_state_id())
    assert used == [1, 3]
    assert [e[1] for e in sim.log if e[0] == "init_state"] == [1, 3]
    assert sum(e[0] == "apply" for e in sim.log) == 2


@pytest.mark.xfail(strict=True, reason="BUG: atlas_init_state_id() does not wrap; LiberoEnv used init_state_id % "
                   "len(_init_states), so a first_init_state past the stored states is recorded as a new layout")
def test_the_initial_state_recorded_is_the_one_used_when_the_id_wraps(ready):
    env, sim = ready(factor="lighting", level=1.0, episode_index=53)  # 50 stored states, as in LIBERO-Spatial
    env.reset(seed=0)
    assert [e[1] for e in sim.log if e[0] == "init_state"] == [3]
    assert env.atlas_init_state_id() == 3


@pytest.mark.parametrize("factor, level, stock", [("lighting", 0.15, True), ("background", 1.0, False)])
def test_stock_scene_is_exported_once_before_the_factor_changes_it(ready, monkeypatch, tmp_path, factor, level, stock):
    pytest.importorskip("mujoco")
    env, sim = ready(factor=factor, level=level)
    monkeypatch.setattr("atlas.export_scene.export_scene",
                        lambda model, out, stock: sim.log.append(("export", model, out, stock)))
    env.export_stock_scene_to = tmp_path
    env.reset(seed=0)
    env.reset(seed=1)
    exports = [e for e in sim.log if e[0] == "export"]
    # The room is part of the built model, so a background export is not the stock scene.
    assert exports == [("export", sim.model, tmp_path, stock)]
    names = [e[0] for e in sim.log]
    assert names.index("export") < names.index("apply")
    assert env.export_stock_scene_to is None


@pytest.mark.parametrize("factor, level, room", [
    ("background", 1.0, factors.ROOMS[1.0]),
    ("background", 0.0, None),
    ("lighting", 1.0, None),
    (None, None, None),
])
def test_the_room_is_installed_once_when_the_simulator_is_first_built(monkeypatch, factor, level, room):
    import atlas.room

    installs = []
    monkeypatch.setattr(atlas.room, "install_room", lambda env, name: installs.append((env, name)))
    monkeypatch.setattr(LiberoEnv, "_ensure_env", lambda self: setattr(self, "_env", self._env or Sim()))
    env = make(factor=factor, level=level)
    env._ensure_env()
    env._ensure_env()  # already built: nothing more
    assert installs == ([(env._env.env, room)] if room else [])


def test_snapshot_copies_every_body_pose():
    env = make()
    d = SimpleNamespace(xpos=np.random.default_rng(0).normal(size=(5, 3)), xquat=np.tile([1.0, 0, 0, 0], (5, 1)))
    env._env = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(_data=d), model=SimpleNamespace(_model="m")))
    snap = env.atlas_snapshot()
    assert snap["xpos"].dtype == snap["xquat"].dtype == np.float32
    np.testing.assert_allclose(snap["xpos"], d.xpos, rtol=1e-6)
    d.xpos[:] = 0  # the simulator steps on; a recorded pose must not move with it
    assert np.abs(snap["xpos"]).sum() > 0
    assert env.atlas_model() == "m"


def test_env_fns_builds_one_env_per_initial_state_with_the_factor(monkeypatch):
    suites = []
    monkeypatch.setattr(I._libero, "_get_suite", lambda name: suites.append(name) or Suite())
    gym_kwargs = {"task_ids": [0, 1], "obs_type": "pixels_agent_pos", "observation_height": 64,
                  "observation_width": 64}
    fns = I.env_fns("libero_spatial", n_envs=2, gym_kwargs=gym_kwargs, init_states=False, episode_length=280,
                    first_init_state=5, factor="colour", level=12.0)
    assert suites == ["libero_spatial"]
    assert list(fns) == ["libero_spatial"] and list(fns["libero_spatial"]) == [0]
    envs = [f() for f in fns["libero_spatial"][0]]
    assert [e.episode_index for e in envs] == [5, 6]
    assert [e.init_state_id for e in envs] == [5, 6]
    for e in envs:
        assert isinstance(e, I.SceneLiberoEnv) and e._env is None
        assert (e.factor, e.level, e.task_description) == ("colour", 12.0, GREEN)
        assert e._reset_stride == 2 and e._max_episode_steps == 280
        assert e.observation_height == 64 and e.obs_type == "pixels_agent_pos"
        assert e.camera_name == ["agentview_image", "robot0_eye_in_hand_image"]
    assert gym_kwargs["task_ids"] == [0, 1]  # the caller's dict is not modified
