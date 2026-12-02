"""Scene factors: one knob each, applied on top of a stock LIBERO task.

A factor has a stock level (the unmodified task) and other levels. A sweep
varies exactly one factor and keeps everything else at its stock value, and it
runs the same initial states and the same seeds at every level (a paired
design), so a difference between levels comes from the factor alone, up to the
nondeterminism measured in PLAN.md.

Only `lighting` exists so far. It is purely visual: it changes what the cameras
see and nothing in the physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Factor:
    name: str
    description: str
    levels: tuple[float, ...]
    stock: float
    unit: str = ""
    level_labels: dict[float, str] = field(default_factory=dict)

    def label(self, level: float) -> str:
        return self.level_labels.get(level, f"{level:g}{self.unit}")


LIGHTING = Factor(
    name="lighting",
    description=(
        "Every light in the scene (LIBERO's two point lights and MuJoCo's headlight), "
        "diffuse, ambient and specular, multiplied by one scale. 1.0 is the stock scene."
    ),
    levels=(0.15, 0.35, 0.6, 1.0, 1.6),
    stock=1.0,
    unit="x",
)

FACTORS = {f.name: f for f in (LIGHTING,)}


def _model(robosuite_env: Any):
    """The raw mujoco.MjModel under robosuite's wrapper."""
    m = robosuite_env.sim.model
    return getattr(m, "_model", m)


def apply_lighting(robosuite_env: Any, scale: float) -> dict[str, Any]:
    """Scale every light. Call after each (hard) reset: LIBERO rebuilds the model then."""
    m = _model(robosuite_env)
    before = {
        "light_diffuse": m.light_diffuse.copy(),
        "headlight_diffuse": np.array(m.vis.headlight.diffuse),
    }
    m.light_diffuse[:] = m.light_diffuse * scale
    m.light_ambient[:] = m.light_ambient * scale
    m.light_specular[:] = m.light_specular * scale
    m.vis.headlight.diffuse[:] = np.array(m.vis.headlight.diffuse) * scale
    m.vis.headlight.ambient[:] = np.array(m.vis.headlight.ambient) * scale
    m.vis.headlight.specular[:] = np.array(m.vis.headlight.specular) * scale
    return {
        "lights": int(m.nlight),
        "light_diffuse_stock": before["light_diffuse"].round(4).tolist(),
        "headlight_diffuse_stock": before["headlight_diffuse"].round(4).tolist(),
    }


def apply(robosuite_env: Any, factor: str, level: float) -> dict[str, Any]:
    if factor == "lighting":
        return apply_lighting(robosuite_env, level)
    raise KeyError(f"unknown factor {factor!r}; known: {sorted(FACTORS)}")
