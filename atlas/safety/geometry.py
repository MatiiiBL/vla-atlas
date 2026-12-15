"""Camera geometry for the shield: back-projection, obstacle fits and miscalibrated extrinsics.

Conventions (MuJoCo / OpenGL, the same ones atlas.factors.apply_camera uses):
- A camera pose is (pos, R): pos is the optical centre in world coordinates; R is the 3x3 rotation whose
  columns are the camera's x, y, z axes in world coordinates (MuJoCo's data.cam_xmat reshaped to 3x3).
- The camera looks along its -z axis; +x is image right, +y is image up.
- Images are indexed (v, u): row v counts DOWN from the top, column u counts right. MuJoCo's raw render is
  bottom-up; flip it with [::-1] first (robosuite's get_camera_segmentation already does).
- Depth is the distance along the optical axis (positive), in metres; convert MuJoCo's normalized depth
  buffer with robosuite.utils.camera_utils.get_real_depth_map.
- Intrinsics: square pixels, f = 0.5 * height / tan(fovy / 2), principal point at the image centre
  (as robosuite.utils.camera_utils.get_camera_intrinsic_matrix).

robosuite's get_camera_extrinsic_matrix instead returns R @ diag(1, -1, -1) (an OpenCV-style frame looking
along +z). Do not mix the two: everything here takes MuJoCo's own cam_xmat.
"""
from __future__ import annotations

import numpy as np


def focal_from_fovy(fovy_deg: float, height: int) -> float:
    return 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)


def backproject(depth: np.ndarray, mask: np.ndarray | None, f: float, pos: np.ndarray,
                R: np.ndarray) -> np.ndarray:
    """World points (N, 3) of the pixels in `mask` (all finite-depth pixels if None)."""
    h, w = depth.shape
    v, u = np.nonzero(np.isfinite(depth) if mask is None else (mask & np.isfinite(depth)))
    d = depth[v, u]
    cx, cy = w / 2, h / 2
    # pixel centres at (u + 0.5, v + 0.5); camera frame: x right, y up, looking along -z
    pc = np.stack([(u + 0.5 - cx) * d / f, -(v + 0.5 - cy) * d / f, -d], axis=1)
    # numpy 2.2 matmul on Accelerate raises spurious divide/overflow flags for N >= ~1000 finite points (pilot
    # 2026-12-08); silence them and check the result instead.
    with np.errstate(all="ignore"):
        out = pc @ np.asarray(R).T + np.asarray(pos)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite back-projected points")
    return out


def project(points: np.ndarray, f: float, h: int, w: int, pos: np.ndarray, R: np.ndarray):
    """Inverse of backproject: world points -> (u, v, depth), u and v continuous pixel coordinates."""
    pc = (np.asarray(points) - pos) @ np.asarray(R)
    d = -pc[:, 2]
    return pc[:, 0] * f / d + w / 2 - 0.5, -pc[:, 1] * f / d + h / 2 - 0.5, d


def fit_sphere_lsq(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least-squares sphere through surface points: exact for points on a sphere, even a partial cap."""
    p = np.asarray(points, float)
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(max(sol[3] + c @ c, 0.0)))


def bounding_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Centroid and the largest distance to it: encloses every observed point (not the unseen back side)."""
    p = np.asarray(points, float)
    c = p.mean(0)
    return c, float(np.linalg.norm(p - c, axis=1).max())


def bounding_ellipsoid(points: np.ndarray, pad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(centre, A) with every point x satisfying (x - c)^T A (x - c) <= 1: PCA axes scaled to enclose them.

    `pad` (metres) is added to each semi-axis. Degenerate directions get a semi-axis of at least 1 mm.
    """
    p = np.asarray(points, float)
    c = p.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((p - c).T))
    q = (p - c) @ evecs
    semi = np.maximum(np.abs(q).max(0) * np.sqrt(3), 1e-3)  # box-enclosing ellipsoid: semi-axes sqrt(3) * half-extent
    semi = semi + pad
    return c, evecs @ np.diag(1 / semi ** 2) @ evecs.T


def extruded_box_sphere(points: np.ndarray, table_z: float, cam_pos: np.ndarray,
                        thickness: float | None = None) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Visible-surface bias correction (perception only, no object sizes): the axis-aligned box of the
    back-projected points, extended down to the table plane (support assumption) and away from the camera in
    the horizontal plane by `thickness` (default: the larger visible horizontal extent, i.e. assume the unseen
    depth is at most the seen width). Returns (centre, radius, lo, hi): the box's bounding sphere and corners.
    """
    p = np.asarray(points, float)
    lo, hi = p.min(0), p.max(0)
    lo[2] = min(lo[2], table_z)
    if thickness is None:
        thickness = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    away = p.mean(0)[:2] - np.asarray(cam_pos, float)[:2]
    n = np.linalg.norm(away)
    if n > 0:
        away = away / n * thickness
        for i in range(2):
            if away[i] > 0:
                hi[i] += away[i]
            else:
                lo[i] += away[i]
    c = (lo + hi) / 2
    return c, float(np.linalg.norm(hi - lo) / 2), lo, hi


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def perturb_extrinsics(pos: np.ndarray, R: np.ndarray, yaw_deg: float = 0.0,
                       translation: np.ndarray | None = None, pivot: np.ndarray | None = None):
    """A miscalibrated belief about the camera pose: a rotation by `yaw_deg` about the world vertical, then a
    translation (metres, world frame).

    The vertical is the axis atlas.factors.apply_camera orbits about. With pivot=None the camera turns in place
    (a pointing error: far points move most); with pivot = the look-at point on the table it orbits like
    apply_camera (points near the pivot hardly move).
    """
    Rz = rot_z(yaw_deg)
    pos = np.asarray(pos, float)
    centre = pos if pivot is None else np.asarray(pivot, float)
    new_pos = centre + Rz @ (pos - centre)
    if translation is not None:
        new_pos = new_pos + np.asarray(translation, float)
    return new_pos, Rz @ np.asarray(R, float)


def look_at(pos: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera rotation (columns x, y, z) looking from pos at target (-z towards the target)."""
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)
