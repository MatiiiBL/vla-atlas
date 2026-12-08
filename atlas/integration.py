"""A lerobot sim integration: stock LIBERO plus one scene factor.

lerobot's `LocalVectorEnv` loads `lerobot.sim.integrations.<type>`; `register()`
puts this module there as `atlas_libero`, so lerobot's own `rollout()` (the loop
`lerobot-eval` uses) runs our scenes without a fork of that loop. The env is
lerobot's `LiberoEnv` with three additions:

- after each reset it applies the scene factor and re-renders the observation,
  so the policy's first frame already shows the modified scene;
- it can override the instruction the policy is given;
- `atlas_snapshot()` returns every body's world pose, for the 3D replay;
- with `shield` set (factor SHIELD_FACTOR, level = extrinsic error in degrees), it filters each
  action with the CBF shield (or only monitors it) and logs per-step safety data (atlas/safety/sim.py);
- with `obstacle` set ("inpath"), every scene gets one added fixed obstacle in the transport path
  (atlas/safety/obstacle.py), placed after the initial state is loaded; None (default) = stock scene.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np

import atlas.paths as P

P.point_libero_at_assets()

from lerobot.sim.integrations import libero as _libero  # noqa: E402
from lerobot.sim.integrations.libero import LiberoEnv  # noqa: E402

from atlas import factors  # noqa: E402

NAME = "atlas_libero"
canonical_observation = _libero.canonical_observation
conventions = _libero.conventions


def register() -> None:
    sys.modules[f"lerobot.sim.integrations.{NAME}"] = sys.modules[__name__]


SHIELD_FACTOR = "extrinsic_error"  # a shield run's factor: level = the shield's extrinsic error (degrees)


class SceneLiberoEnv(LiberoEnv):
    def __init__(self, *args, factor: str | None = None, level: float | None = None,
                 instruction: str | None = None, shield: dict | None = None, obstacle: str | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if obstacle is not None:
            from atlas.safety import obstacle as _ob

            if obstacle not in _ob.KINDS:
                raise ValueError(f"obstacle must be one of {_ob.KINDS} or None, not {obstacle!r}")
        self.obstacle = obstacle
        self.obstacle_info: dict[str, Any] | None = None
        if (shield is not None) != (factor == SHIELD_FACTOR):
            raise ValueError(f"a shield setting goes with factor {SHIELD_FACTOR!r} and only with it")
        self.shield = shield
        self.safety = None  # atlas.safety.sim.SafetyRecorder of the current episode
        self._last_seed = None
        self._last_eef = None
        self.factor = factor
        self.level = level
        self.stock_instruction = self.task_description
        if instruction is None:
            instruction = factors.instruction(factor, level, self.task_description)
        self.task_description = instruction
        self.factor_info: dict[str, Any] = {}
        # Set to a directory to export the scene (atlas/export_scene.py) at the next reset, from the
        # stock model, before the factor changes it: the viewer applies each episode's level itself.
        self.export_stock_scene_to = None

    def _ensure_env(self) -> None:
        fresh = self._env is None
        super()._ensure_env()
        if fresh and self.factor == "background" and factors.ROOMS.get(self.level):
            # Model-level factor: every later (hard) reset builds the scene inside the room.
            from atlas import room

            room.install_room(self._env.env, factors.ROOMS[self.level])
        if fresh and self.obstacle is not None:
            from atlas.safety import obstacle as _ob

            _ob.install(self._env.env)  # every later (hard) reset builds the model with the obstacle body

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            self._last_seed = int(seed)
        obs, info = super().reset(seed=seed, **kwargs)
        if self.export_stock_scene_to is not None:
            from atlas.export_scene import export_scene

            # "stock" = before any post-reset factor; a background room is part of the built model.
            export_scene(self.atlas_model(), self.export_stock_scene_to, stock=self.factor != "background")
            self.export_stock_scene_to = None
        if self.obstacle is not None:
            from atlas.safety import obstacle as _ob

            of_interest = list(getattr(self._env.env, "obj_of_interest", []) or [])
            self.obstacle_info = _ob.place_obstacle(self._env.env, of_interest, self.obstacle)
            raw = self._env.env._get_observations(force_update=True)  # the policy's first frame shows it
            obs = self._format_raw_obs(raw)
        if self.shield is not None:
            from atlas.safety import sim as S

            settings = S.ShieldSettings.from_dict(self.shield, self.level)
            self.safety = S.SafetyRecorder(settings, self._last_seed, self._env.env,
                                           list(getattr(self._env.env, "obj_of_interest", []) or []))
            self.factor_info = self.safety.info
            if self.obstacle_info is not None:
                self.factor_info = {**self.factor_info, "obstacle": self.obstacle_info}
            self._last_eef = np.asarray(obs["robot_state"]["eef"]["pos"], float)
        elif self.factor is not None and self.level is not None:
            self.factor_info = factors.apply(self._env.env, self.factor, self.level)
            if self.obstacle_info is not None:
                self.factor_info = {**self.factor_info, "obstacle": self.obstacle_info}
            # The observation above was rendered with the stock scene: render it again.
            raw = self._env.env._get_observations(force_update=True)
            obs = self._format_raw_obs(raw)
        return obs, info

    def step(self, action):
        if self.safety is None:
            return super().step(action)
        action = self.safety.step(np.asarray(action), self._last_eef)
        out = super().step(action)
        self.safety.post_step()
        self._last_eef = np.asarray(out[0]["robot_state"]["eef"]["pos"], float)
        return out

    # --- recording -----------------------------------------------------------------
    def atlas_snapshot(self) -> dict[str, np.ndarray]:
        sim = self._env.sim
        d = getattr(sim.data, "_data", sim.data)
        return {"xpos": np.array(d.xpos, dtype=np.float32), "xquat": np.array(d.xquat, dtype=np.float32)}

    def atlas_model(self):
        m = self._env.sim.model
        return getattr(m, "_model", m)

    def atlas_init_state_id(self) -> int:
        # LiberoEnv advances init_state_id after using it.
        used = self.init_state_id - self._reset_stride
        return int(used % len(self._init_states)) if self._init_states is not None else int(used)


def env_fns(
    task: str,
    n_envs: int,
    gym_kwargs: Mapping[str, Any] | None = None,
    camera_name: str | Sequence[str] = "agentview_image,robot0_eye_in_hand_image",
    init_states: bool = True,
    control_mode: str = "relative",
    episode_length: int | None = None,
    camera_name_mapping: dict[str, str] | None = None,
    is_libero_plus: bool = False,
    task_id: int = 0,
    first_init_state: int = 0,
    factor: str | None = None,
    level: float | None = None,
    instruction: str | None = None,
    shield: dict | None = None,
    obstacle: str | None = None,
) -> dict[str, dict[int, list[Callable[[], Any]]]]:
    """Like lerobot's `libero.env_fns`, for one task, with a scene factor and a first initial state."""
    suite = _libero._get_suite(task)
    camera_names = _libero.parse_camera_names(camera_name)
    gym_kwargs = dict(gym_kwargs or {})
    gym_kwargs.pop("task_ids", None)

    def make(episode_index: int) -> SceneLiberoEnv:
        return SceneLiberoEnv(
            task_suite=suite,
            task_id=task_id,
            task_suite_name=task,
            camera_name=camera_names,
            init_states=init_states,
            episode_length=episode_length,
            episode_index=first_init_state + episode_index,
            n_envs=n_envs,
            control_mode=control_mode,
            camera_name_mapping=camera_name_mapping,
            is_libero_plus=is_libero_plus,
            factor=factor,
            level=level,
            instruction=instruction,
            shield=shield,
            obstacle=obstacle,
            **gym_kwargs,
        )

    return {task: {task_id: [partial(make, i) for i in range(n_envs)]}}
