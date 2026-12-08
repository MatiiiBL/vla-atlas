"""Power and budget simulation for the Part 1 pre-registration (PREREG_part1.md, DRAFT).

numpy/scipy only, no simulator, no policy. Run (under 30 s on the M4):
    nice -n 15 <venv>/bin/python research/safety/power_part1.py

Three questions:
  A. H1 trend test (violation rate rises with extrinsic error delta under the paper margin):
     power vs episodes per arm, for several rate curves and within-block couplings.
  B. H2 one-sided exact binomial test (held-out violation rate < alpha = 0.10 under the calibrated margin):
     held-out episodes needed for a true rate of 0.03-0.05, single level and intersection-union over levels.
  C. Split-conformal calibration-set size: distribution of the realised miscoverage of the
     ceil((n+1)(1-alpha))-th order statistic (Beta law, exchangeable continuous scores).
  D. Budget: episodes -> nights from the repo's results/*/summary.json wall times.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261207)
DELTAS = np.array([0.0, 2.0, 5.0, 10.0])  # degrees, the four arms
N_SIM = 2000
ALPHA_FAMILY = 0.05
ALPHA_H1 = ALPHA_FAMILY / 2  # Holm, worst case: H1 tested at 0.025 (one-sided)

SCENARIOS = {  # violation rate at delta = 0, 2, 5, 10 deg under the paper margin
    "strong (5,10,20,40%)": [0.05, 0.10, 0.20, 0.40],
    "moderate (5,7,10,20%)": [0.05, 0.07, 0.10, 0.20],
    "weak (2,4,8,15%)": [0.02, 0.04, 0.08, 0.15],
    "late only (5,5,5,15%)": [0.05, 0.05, 0.05, 0.15],
}
COUPLINGS = {"independent": 0.0, "half-shared": 0.5, "comonotone": 1.0}
N_PER_ARM = [20, 40, 60, 100, 150, 200]


def simulate_blocks(p, n, c):
    """n blocks x 4 levels of 0/1 violations. With prob c a block uses one uniform for all levels
    (comonotone: a block violating at delta also violates at every larger delta if p rises),
    otherwise independent uniforms per level."""
    u_shared = RNG.random((N_SIM, n, 1))
    u_indep = RNG.random((N_SIM, n, len(p)))
    shared = RNG.random((N_SIM, n, 1)) < c
    u = np.where(shared, u_shared, u_indep)
    return (u < np.asarray(p)).astype(np.int8)


def stratified_trend_z(Y, x=DELTAS):
    """Score statistic S = sum_b sum_l x_l Y_bl with its exact mean and variance under within-block
    permutation of the level labels (Mantel extension / block-randomisation trend test)."""
    k = len(x)
    xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    S = (Y * x).sum(axis=(1, 2))
    t = Y.sum(axis=2)  # violations per block
    mean = (t * xbar).sum(axis=1)
    var = (t * (k - t) / (k * (k - 1)) * sxx).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (S - mean) / np.sqrt(var)
    return np.where(var > 0, z, 0.0)


def part_a():
    zc = stats.norm.isf(ALPHA_H1)
    lines = [f"A. H1 trend test, one-sided alpha {ALPHA_H1} (Holm worst case), {N_SIM} sims per cell",
             "   statistic: within-block permutation trend score on delta = 0,2,5,10 (normal approx.)",
             "   rows: scenario x coupling; columns: episodes per arm (= blocks, 4 arms each)"]
    hdr = "   " + f"{'scenario':24s}{'coupling':13s}" + "".join(f"{n:>7d}" for n in N_PER_ARM)
    lines.append(hdr)
    out = {}
    for sname, p in SCENARIOS.items():
        for cname, c in COUPLINGS.items():
            row = []
            for n in N_PER_ARM:
                Y = simulate_blocks(p, n, c)
                row.append(float((stratified_trend_z(Y) > zc).mean()))
            out[f"{sname}|{cname}"] = row
            lines.append("   " + f"{sname:24s}{cname:13s}" + "".join(f"{v:7.2f}" for v in row))
    # size check under the null (all 10%)
    Y = simulate_blocks([0.1] * 4, 60, 0.5)
    size = float((stratified_trend_z(Y) > zc).mean())
    lines.append(f"   size check, null 10% at every delta, n=60, half-shared: {size:.3f} (nominal {ALPHA_H1})")
    return lines, out


def binom_crit(n, alpha0=0.10, level=0.025):
    """Largest k with P(Bin(n, alpha0) <= k) <= level; -1 if none. Reject H0: p >= alpha0 if X <= k."""
    k = int(stats.binom.ppf(level, n, alpha0))
    while k >= 0 and stats.binom.cdf(k, n, alpha0) > level:
        k -= 1
    return k


def part_b():
    ns = [30, 50, 75, 100, 150, 200, 250, 300, 400]
    trues = [0.0, 0.01, 0.03, 0.05, 0.07]
    lines = ["B. H2 exact one-sided binomial, H0: p >= 0.10, at level 0.025 (Holm worst case)",
             "   power for one delta level = P(X <= k_crit | true p); k_crit shown"]
    lines.append("   " + f"{'n':>5s}{'k_crit':>8s}" + "".join(f"{'p='+str(t):>9s}" for t in trues))
    out = {}
    for n in ns:
        k = binom_crit(n)
        pw = [float(stats.binom.cdf(k, n, t)) if k >= 0 else 0.0 for t in trues]
        out[n] = {"k_crit": k, "power": pw}
        lines.append("   " + f"{n:5d}{k:8d}" + "".join(f"{v:9.3f}" for v in pw))
    lines.append("   intersection-union over the 4 delta levels (all must pass; no multiplicity cost),")
    lines.append("   independent levels: power = single^4")
    for t in (0.03, 0.05):
        for target in (0.8, 0.9):
            n1 = next((n for n in range(10, 2001) if binom_crit(n) >= 0
                       and stats.binom.cdf(binom_crit(n), n, t) >= target), None)
            n4 = next((n for n in range(10, 2001) if binom_crit(n) >= 0
                       and stats.binom.cdf(binom_crit(n), n, t) ** 4 >= target), None)
            lines.append(f"   true p={t}: n for {target:.0%} power, one level {n1}; all 4 levels (IUT) {n4} per level")
    return lines, out


def part_c():
    alpha = 0.10
    lines = ["C. split conformal, alpha 0.10: realised miscoverage of m_alpha (the ceil((n+1)(1-alpha))-th",
             "   smallest of n calibration scores) is Beta(n+1-k, k) distributed, k = ceil((n+1)(1-alpha))",
             f"   {'n':>5s}{'k':>6s}{'E[miss]':>9s}{'P(miss>0.10)':>14s}{'P(miss>0.15)':>14s}{'95th pct miss':>15s}"]
    out = {}
    for n in [9, 19, 29, 49, 99, 199, 499]:
        k = math.ceil((n + 1) * (1 - alpha))
        if k > n:
            lines.append(f"   {n:5d}  k={k} > n: m_alpha is infinite")
            continue
        miss = stats.beta(n + 1 - k, k)
        row = [miss.mean(), miss.sf(0.10), miss.sf(0.15), miss.ppf(0.95)]
        out[n] = row
        lines.append(f"   {n:5d}{k:6d}{row[0]:9.3f}{row[1]:14.3f}{row[2]:14.3f}{row[3]:15.3f}")
    lines.append("   n < 9 gives no finite margin at alpha 0.10 ((n+1)*0.9 > n).")
    return lines, out


def part_d(n_held_out, n_cal):
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for f in sorted(glob.glob(os.path.join(here, "..", "..", "results", "*", "summary.json"))):
        d = json.load(open(f))
        t, n = d.get("timing", {}), d.get("n_episodes")
        if n and t.get("total_wall_min") and n >= 100:
            rows.append((d["run_id"], n, t["episode_wall_s_median"], 60 * t["total_wall_min"] / n))
    lines = ["D. budget from results/*/summary.json (runs with >= 100 episodes; SmolVLA, M4, one process)",
             f"   {'run':24s}{'n':>6s}{'median ep s':>13s}{'mean ep s (total/n)':>21s}"]
    for r in rows:
        lines.append(f"   {r[0]:24s}{r[1]:6d}{r[2]:13.1f}{r[3]:21.1f}")
    mean_s = float(np.mean([r[3] for r in rows]))
    overhead = 1.25  # assumed: depth+seg render and shield per step; to be measured by the smoke run
    night_s = 8.5 * 3600  # 22:00-06:30 usable
    per_night = int(night_s / (mean_s * overhead))
    lines.append(f"   mean {mean_s:.1f} s/episode; x{overhead} assumed shield/render overhead;"
                 f" {night_s/3600:.1f} h night -> {per_night} episodes/night")
    plan = {"H1 arms (4 deltas x paper margin)": 4 * 100,
            "H2 arms (4 deltas x calibrated margin, held-out)": 4 * n_held_out,
            "calibration (localisation only, no rollout needed if static obstacles)": 0}
    tot = sum(plan.values())
    for k, v in plan.items():
        lines.append(f"   {k}: {v} episodes")
    lines.append(f"   total {tot} episodes -> {tot/per_night:.1f} nights;"
                 f" calibration scores: {n_cal} scenes (task x init state) x deltas, reset+render only (seconds each)")
    return lines


def main():
    blocks = []
    a, _ = part_a()
    b, bout = part_b()
    c, _ = part_c()
    n_held = next(n for n in sorted(bout) if bout[n]["power"][3] >= 0.8)  # true 0.05, single level
    d = part_d(n_held_out=n_held, n_cal=250)  # 10 tasks x 25 calibration init states (PREREG section 3)
    for x in (a, b, c, d):
        blocks += x + [""]
    print("\n".join(blocks))


if __name__ == "__main__":
    main()
