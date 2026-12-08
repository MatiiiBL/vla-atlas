"""Wrap a LIBERO action with the CBF filter.

LIBERO's action is 7-D: [dx, dy, dz, dax, day, daz, gripper], each in [-1, 1], driven by robosuite's
OSC_POSE controller with control_delta=True. robosuite 1.4 controllers/config/osc_pose.json (checked in the
installed package): input_max 1, input_min -1, output_max [0.05]*3 + [0.5]*3, output_min the negative, so
the position part is scaled linearly to a set-point offset of up to 0.05 m per axis from the current
end-effector position, held for one policy step (control_freq 20 Hz -> 50 ms). Only the position part is
filtered; rotation and gripper pass through.

Caveat: OSC is an impedance controller, not a perfect integrator. The real displacement per step is a lagged,
usually smaller fraction of the commanded offset, so the single-integrator guarantee of cbf.py holds for the
commanded set-point, not exactly for the measured position. A closed-loop run has to measure that gap.

The filtered offset is also kept inside the controller's box (|u_i| <= 0.05 m), as extra constraints, so the
controller's own clipping cannot undo the filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.safety.cbf import FilterResult, Sphere, cbf_filter

OSC_POS_SCALE = 0.05  # metres per unit of normalized action (robosuite osc_pose.json output_max[:3])


def box_rows(limit: float = OSC_POS_SCALE) -> tuple[np.ndarray, np.ndarray]:
    I = np.eye(3)
    return np.vstack([I, -I]), -limit * np.ones(6)  # u_i >= -limit and -u_i >= -limit


@dataclass
class Shield:
    margin: float = 0.0  # metres; the calibrated margin goes here
    gamma: float = 0.5
    scale: float = OSC_POS_SCALE

    def __call__(self, action: np.ndarray, eef_pos: np.ndarray,
                 obstacles: list[Sphere]) -> tuple[np.ndarray, FilterResult]:
        action = np.asarray(action, float)
        u_ref = np.clip(action[:3], -1, 1) * self.scale
        res = cbf_filter(eef_pos, u_ref, obstacles, self.margin, self.gamma, extra=box_rows(self.scale))
        out = action.copy()
        out[:3] = np.clip(res.u / self.scale, -1, 1)  # clip only removes round-off; the box is a constraint
        return out, res
