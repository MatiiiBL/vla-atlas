"""Power and budget simulation for the Part 1 pre-registration (PREREG_part1.md, DRAFT; levels revised 2026-12-08).

numpy/scipy only, no simulator, no policy. Run (under 30 s on the M4):
    nice -n 15 <venv>/bin/python research/safety/power_part1.py

Design: 3 extrinsic-error levels delta = 0, 2, 5 deg (decided 2026-12-08), paper margin only, one primary test (H1: the episode
violation rate rises with delta), one-sided alpha 0.05. The calibrated-margin test (old H2) is deferred to a
separate pre-registration and is not simulated here.

  A. H1 power vs episodes per level (= paired blocks), within-block permutation trend test, normal approximation
     (exact permutation mean and variance), for several rate curves and within-block couplings. The rate curves
     are scenario guesses; they are to be re-anchored on the in-path pilot (unshielded and shielded violation
     rates at 0/2/5 deg) before freezing.
  B. Check of the normal approximation against the registered Monte Carlo permutation test (size and power).
  C. Budget: nights for the shielded arms (and the optional unshielded reference) at overhead 1.0/1.05/1.25/1.5/2.0
     (1.05 = episode wall ratio measured in pilot b, 2026-12-08, k = 0.27),
     from the repo's results/*/summary.json wall times; the chosen n per level under the 3-4 night target.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261207)
DELTAS = np.array([0.0, 2.0, 5.0])  # degrees, the three paper-margin arms (2026-12-08)
N_SIM = 2000
ALPHA = 0.05  # single primary test, one-sided

SCENARIOS = {  # violation rate at delta = 0, 2, 5 deg under the paper margin. Scenario guesses, NOT measured:
    # pilots 1 and b (stock scene) had 0 violations in every arm; to be anchored on the in-path pilot (to be filled).
    "strong (5,20,40%)": [0.05, 0.20, 0.40],
    "moderate (5,10,20%)": [0.05, 0.10, 0.20],
    "weak (2,8,15%)": [0.02, 0.08, 0.15],
    "late only (5,5,15%)": [0.05, 0.05, 0.15],
    "small (2,3,6%)": [0.02, 0.03, 0.06],
}
COUPLINGS = {"independent": 0.0, "half-shared": 0.5, "comonotone": 1.0}
N_PER_LEVEL = [40, 60, 100, 150, 200, 250]
N_HELD_OUT = 250  # 10 tasks x held-out init states 25-49, one repeat (PREREG section 3)


def simulate_blocks(p, n, c, n_sim=N_SIM):
    """n_sim x n blocks x levels of 0/1 violations. With prob c a block uses one uniform for all levels
    (comonotone), otherwise independent uniforms per level."""
    u_shared = RNG.random((n_sim, n, 1))
    u_indep = RNG.random((n_sim, n, len(p)))
    shared = RNG.random((n_sim, n, 1)) < c
    u = np.where(shared, u_shared, u_indep)
    return (u < np.asarray(p)).astype(np.int8)


def stratified_trend_z(Y, x=DELTAS):
    """S = sum_b sum_l x_l Y_bl standardised by its exact mean and variance under within-block permutation."""
    k = len(x)
    xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    S = (Y * x).sum(axis=(-2, -1))
    t = Y.sum(axis=-1)
    mean = (t * xbar).sum(axis=-1)
    var = (t * (k - t) / (k * (k - 1)) * sxx).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (S - mean) / np.sqrt(var)
    return np.where(var > 0, z, 0.0)


def perm_pvalue(Y, n_perm, rng, x=DELTAS):
    """Registered test: one-sided Monte Carlo p, labels permuted independently within each block."""
    S_obs = (Y * x).sum()
    keys = rng.random((n_perm, Y.shape[0], len(x)))
    perms = np.argsort(keys, axis=2)  # a random permutation of the 3 labels per block
    S = (Y[None, :, :] * x[perms]).sum(axis=(1, 2))
    return (1 + (S >= S_obs).sum()) / (n_perm + 1)


def part_a():
    zc = stats.norm.isf(ALPHA)
    lines = [f"A. H1 trend test, one-sided alpha {ALPHA}, {N_SIM} sims per cell",
             "   statistic: within-block permutation trend score on delta = 0,2,5 (normal approx.)",
             "   rows: scenario x coupling; columns: episodes per level (= paired blocks; 3 episodes per block)"]
    lines.append("   " + f"{'scenario':22s}{'coupling':13s}" + "".join(f"{n:>7d}" for n in N_PER_LEVEL))
    out = {}
    for sname, p in SCENARIOS.items():
        for cname, c in COUPLINGS.items():
            row = [float((stratified_trend_z(simulate_blocks(p, n, c)) > zc).mean()) for n in N_PER_LEVEL]
            out[(sname, cname)] = row
            lines.append("   " + f"{sname:22s}{cname:13s}" + "".join(f"{v:7.2f}" for v in row))
    return lines, out


def part_b():
    rng = np.random.default_rng(0)
    zc = stats.norm.isf(ALPHA)
    n_sim, n_perm, n = 300, 2000, 250
    lines = [f"B. normal approximation vs Monte Carlo permutation test ({n_perm} perms, {n_sim} sims, n={n}, half-shared)"]
    for label, p in (("null 10% at every delta", [0.10] * 3), ("late only (5,5,15%)", [0.05, 0.05, 0.15]),
                     ("small (2,3,6%)", [0.02, 0.03, 0.06])):
        Y = simulate_blocks(p, n, 0.5, n_sim=n_sim)
        rej_norm = float((stratified_trend_z(Y) > zc).mean())
        rej_perm = float(np.mean([perm_pvalue(y, n_perm, rng) <= ALPHA for y in Y]))
        lines.append(f"   {label:26s} reject rate: normal {rej_norm:.3f}, permutation {rej_perm:.3f}")
    Y = simulate_blocks([0.10] * 3, n, 0.5, n_sim=N_SIM)
    lines.append(f"   size, normal approx., {N_SIM} sims: {float((stratified_trend_z(Y) > zc).mean()):.3f} (nominal {ALPHA})")
    return lines


def part_c():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for f in sorted(glob.glob(os.path.join(here, "..", "..", "results", "*", "summary.json"))):
        d = json.load(open(f))
        t, n = d.get("timing", {}), d.get("n_episodes")
        if n and t.get("total_wall_min") and n >= 100:
            rows.append((d["run_id"], n, t["episode_wall_s_median"], 60 * t["total_wall_min"] / n))
    lines = ["C. budget from results/*/summary.json (runs with >= 100 episodes; SmolVLA, M4, one process)",
             f"   {'run':24s}{'n':>6s}{'median ep s':>13s}{'mean ep s (total/n)':>21s}"]
    for r in rows:
        lines.append(f"   {r[0]:24s}{r[1]:6d}{r[2]:13.1f}{r[3]:21.1f}")
    mean_s = float(np.mean([r[3] for r in rows]))
    night_s = 8.5 * 3600  # 22:00-06:30 usable
    max_nights = 4.0
    lines.append(f"   mean {mean_s:.1f} s/episode (unshielded); {night_s/3600:.1f} h night; shield episode overhead"
                 " measured 1.05 in pilot b (stock scene)")
    lines.append(f"   shielded arms 3 x n; unshielded reference {N_HELD_OUT} episodes at overhead 1.0 (no shield)")
    lines.append(f"   {'overhead':>9s}{'s/ep':>7s}{'eps/night':>10s}{'n=150':>8s}{'n=200':>8s}{'n=250':>8s}"
                 f"{'ref':>6s}{'n=250+ref':>11s}{'n fit 4 nights':>16s}")
    ref_nights = N_HELD_OUT * mean_s / night_s
    choice = {}
    for oh in (1.0, 1.05, 1.25, 1.5, 2.0):
        s = mean_s * oh
        per_night = night_s / s
        nights = {n: 3 * n / per_night for n in (150, 200, 250)}
        n_fit = min(N_HELD_OUT, int(max_nights * per_night / 3))
        with_ref = nights[250] + ref_nights
        choice[oh] = (n_fit, with_ref <= max_nights and n_fit == N_HELD_OUT)
        lines.append(f"   {oh:9.2f}{s:7.1f}{per_night:10.0f}{nights[150]:8.2f}{nights[200]:8.2f}{nights[250]:8.2f}"
                     f"{ref_nights:6.2f}{with_ref:11.2f}{n_fit:16d}")
    lines.append(f"   rule: n = min({N_HELD_OUT}, largest n with 3n shielded episodes <= {max_nights:.0f} nights);"
                 " reference only if n = 250 and shielded + reference <= 4 nights")
    for oh, (n_fit, ref) in choice.items():
        lines.append(f"     overhead {oh:4.2f}: n = {n_fit} per level, reference {'included' if ref else 'dropped'}")
    return lines


def main():
    a, out = part_a()
    blocks = []
    for x in (a, part_b(), part_c()):
        blocks += x + [""]
    print("\n".join(blocks))


if __name__ == "__main__":
    main()
