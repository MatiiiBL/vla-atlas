"""Scene factors: one knob each, applied on top of a stock LIBERO task.

A factor has a stock level (the unmodified task) and other levels. A sweep
varies exactly one factor and keeps everything else at its stock value, and it
runs the same initial states and the same seeds at every level (a paired
design), so a difference between levels comes from the factor alone, up to the
nondeterminism measured in PLAN.md.

`lighting` is purely visual: it changes what the cameras see and nothing in the
physics. `background` swaps LIBERO's floor and walls for a scanned room
(atlas/room.py); it changes the scene's static geometry, and it is applied when
the model is built rather than after reset (see atlas/integration.py).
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
    axis_label: str = ""  # what the levels mean, for chart axes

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
    axis_label="lighting: scale on every light",
)

BACKGROUND = Factor(
    name="background",
    description=(
        "What surrounds the table: LIBERO's own floor and walls (stock), or a phone-scanned room around the "
        "same table, robot, objects, lights and cameras (the scan is visual only; collision comes from its "
        "height map)."
    ),
    levels=(0.0, 1.0),
    stock=0.0,
    level_labels={0.0: "stock", 1.0: "scanned room"},
    axis_label="background",
)
# Which room each non-stock background level uses (~/vla-atlas-data/rooms/<name>/, placement in its room.json).
ROOMS = {1.0: "living_room_1scanaday"}

# Levels above WORDED are the wording arm: the same colour (level - WORDED), and the instruction names it
# ("pick up the red bowl ..." instead of "the black bowl"), so colour and wording can be told apart.
WORDED = 10.0

# Object colour: the target bowl's material loses its texture and takes one flat colour. Physics untouched.
# Level 0 is the stock bowl (textured; it renders dark metallic grey).
COLOURS = {
    1.0: ("red", (0.75, 0.08, 0.06)),
    2.0: ("green", (0.10, 0.55, 0.12)),
    3.0: ("blue", (0.08, 0.20, 0.75)),
    4.0: ("yellow", (0.85, 0.65, 0.05)),
}
COLOUR = Factor(
    name="colour",
    description=(
        "The colour of the target bowl only (the 'black bowl' the instruction names). Its texture is removed and "
        "its material set to one flat colour; the other black bowl, the instruction and the physics are stock. "
        "So at levels 1-4 the instruction's 'black bowl' no longer describes the target. Levels 11-14 ('..., said') "
        "use the same colours and change the instruction's 'black bowl' to the new colour's name."
    ),
    levels=(0.0, 1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0),
    stock=0.0,
    level_labels={0.0: "black"} | {k: v[0] for k, v in COLOURS.items()}
    | {k + WORDED: f"{v[0]}, said" for k, v in COLOURS.items()},
    axis_label="colour of the target bowl",
)
# The LIBERO object whose material is recoloured: the target of LIBERO-Spatial task 0 (its BDDL goal).
COLOUR_TARGET = "akita_black_bowl_1"

FACTORS = {f.name: f for f in (LIGHTING, BACKGROUND, COLOUR)}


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


def instruction(factor: str | None, level: float | None, stock: str) -> str:
    """The instruction an episode is given: stock, except in the colour factor's wording arm."""
    if factor != "colour" or level is None or level < WORDED:
        return stock
    if stock.count("black bowl") != 1:
        raise ValueError(f"cannot name the colour in {stock!r}: expected 'black bowl' exactly once")
    return stock.replace("black bowl", f"{COLOURS[level - WORDED][0]} bowl")


def apply_colour(robosuite_env: Any, level: float, target: str = COLOUR_TARGET) -> dict[str, Any]:
    """Give the target object's materials one flat colour. Call after each (hard) reset."""
    import mujoco

    if level >= WORDED:  # the wording arm: same colour; the instruction is changed in atlas/integration.py
        level -= WORDED
    m = _model(robosuite_env)
    mats = sorted({int(m.geom_matid[g]) for g in range(m.ngeom) if m.geom_matid[g] >= 0 and
                   (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "").startswith(target + "_")})
    if not mats:
        raise RuntimeError(f"no material found on {target!r}")
    info: dict[str, Any] = {"target": target, "materials": mats,
                            "mat_rgba_stock": [m.mat_rgba[i].round(4).tolist() for i in mats]}
    if level in COLOURS:
        name, rgb = COLOURS[level]
        for i in mats:
            m.mat_texid[i] = -1  # drop the texture, or the colour is multiplied by a near-black image
            m.mat_rgba[i, :3] = rgb
        info |= {"colour": name, "rgb": list(rgb)}
    elif level != COLOUR.stock:
        raise KeyError(f"unknown colour level {level}; known: {sorted(COLOURS)}")
    return info


def apply(robosuite_env: Any, factor: str, level: float) -> dict[str, Any]:
    if factor == "lighting":
        return apply_lighting(robosuite_env, level)
    if factor == "colour":
        return apply_colour(robosuite_env, level)
    if factor == "background":  # built into the model at load time (atlas.room.install_room)
        name = ROOMS.get(level)
        info = {"room": name, "bodies": int(_model(robosuite_env).nbody)}
        if name:
            import json

            from atlas.room import ROOMS_DIR

            room = json.loads((ROOMS_DIR / name / "room.json").read_text())
            info |= {"placement": room["placement"], "source": room["source"].get("url")}
        return info
    raise KeyError(f"unknown factor {factor!r}; known: {sorted(FACTORS)}")
