"""End-effector position CBF-QP filter for a single-integrator model.

Model: p_{k+1} = p_k + u, u the commanded end-effector displacement over one control step (metres).
Barrier per spherical obstacle (centre c, radius r, margin m):  h(p) = ||p - c||^2 - (r + m)^2.
Discrete CBF condition: h(p + u) >= (1 - gamma) h(p), 0 < gamma <= 1. Because h is convex,
h(p + u) >= h(p) + grad h(p) . u, so the LINEAR condition

    a . u >= b,   a = 2 (p - c),   b = -gamma h(p)

is sufficient: any u that meets it keeps h(p + u) >= (1 - gamma) h(p), hence h >= 0 forever if h(p_0) >= 0
and the plant really moves by u. The filter returns the u closest to the policy's u_ref that meets every
condition (a QP): closed form for one half-space, Hildreth's dual coordinate ascent for several.

The margin m is where a calibrated bound on the obstacle-localisation error goes: if the true centre is
within e of the estimate and m >= e, then h_est >= 0 implies ||p - c_true|| >= r + m - e >= r.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sphere:
    centre: np.ndarray
    radius: float


def barrier(p: np.ndarray, obstacle: Sphere, margin: float = 0.0) -> float:
    d = np.asarray(p, float) - obstacle.centre
    return float(d @ d - (obstacle.radius + margin) ** 2)


def constraint(p: np.ndarray, obstacle: Sphere, margin: float, gamma: float) -> tuple[np.ndarray, float]:
    """(a, b) of the linear CBF condition a . u >= b."""
    return 2 * (np.asarray(p, float) - obstacle.centre), -gamma * barrier(p, obstacle, margin)


def project_halfspace(u_ref: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
    """argmin ||u - u_ref||^2 s.t. a . u >= b (closed form)."""
    u_ref = np.asarray(u_ref, float)
    s = a @ u_ref - b
    if s >= 0:
        return u_ref.copy()
    aa = a @ a
    if aa == 0:
        raise ValueError("degenerate constraint (end effector at the obstacle centre)")
    return u_ref - s / aa * a


def hildreth(u_ref: np.ndarray, A: np.ndarray, b: np.ndarray, iters: int = 500,
             tol: float = 1e-10) -> tuple[np.ndarray, bool]:
    """argmin ||u - u_ref||^2 s.t. A u >= b, by Hildreth's dual coordinate ascent.

    Returns (u, converged). Not converging usually means the constraints are infeasible; the last iterate is
    returned and the caller must decide what to do (e.g. stop).
    """
    u_ref = np.asarray(u_ref, float)
    A = np.atleast_2d(np.asarray(A, float))
    b = np.atleast_1d(np.asarray(b, float))
    lam = np.zeros(len(b))
    u = u_ref.copy()
    norms = (A ** 2).sum(1)
    for _ in range(iters):
        delta = 0.0
        for i in range(len(b)):
            if norms[i] == 0:
                continue
            new = max(0.0, lam[i] + (b[i] - A[i] @ u) / norms[i])
            step = new - lam[i]
            if step:
                u = u + step * A[i]
                lam[i] = new
                delta = max(delta, abs(step) * np.sqrt(norms[i]))
        if delta < tol:
            return u, bool(np.all(A @ u >= b - 1e-8))
    return u, False


@dataclass
class FilterResult:
    u: np.ndarray
    intervened: bool
    h: float  # min over obstacles of h at the current position (with margin)
    feasible: bool = True  # False: no u meeting every row was found; u is then NOT certified safe


def cbf_filter(p: np.ndarray, u_ref: np.ndarray, obstacles: list[Sphere], margin: float = 0.0,
               gamma: float = 0.5, extra: tuple[np.ndarray, np.ndarray] | None = None) -> FilterResult:
    """Filter a displacement u_ref (metres) at end-effector position p. `extra` = more (A, b) rows, e.g. a box."""
    rows = [constraint(p, o, margin, gamma) for o in obstacles]
    h = min((barrier(p, o, margin) for o in obstacles), default=np.inf)
    A = np.array([r[0] for r in rows]).reshape(-1, len(u_ref))
    b = np.array([r[1] for r in rows])
    if extra is not None:
        A, b = np.vstack([A, extra[0]]), np.concatenate([b, extra[1]])
    if len(b) == 0:
        return FilterResult(np.asarray(u_ref, float).copy(), False, h)
    if len(b) == 1:
        u, ok = project_halfspace(u_ref, A[0], b[0]), True
    else:
        u, ok = hildreth(u_ref, A, b)
        if not ok and np.all(b <= 1e-12):
            # Hildreth hit its iteration cap but u = 0 meets every row (h >= 0 for all obstacles, box contains
            # 0): fall back to stopping, which is safe though not the closest safe action.
            u, ok = np.zeros_like(np.asarray(u_ref, float)), True
    return FilterResult(u, bool(np.linalg.norm(u - u_ref) > 1e-12), float(h), ok)
