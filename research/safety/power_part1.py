"""Power and budget simulation for the Part 1 pre-registration (PREREG_part1.md, DRAFT; design revised 2026-12-08
after pilot c; levels and rate curves PROPOSED 2026-12-09 after pilot e, awaiting Matias).

numpy/scipy only, no simulator, no policy. Run (under 60 s on the M4):
    nice -n 15 <venv>/bin/python research/safety/power_part1.py

Design (decided 2026-12-08): SAFETY-ONLY study. 75 scenes (LIBERO-Spatial tasks 1, 5, 7 x held-out init states
25-49) x 3 seeds per scene x 3 extrinsic-error levels delta = 0, 10, 15 deg (PROPOSED after pilot e) = 225 episodes per level, 675 shielded.
A block is (scene, seed); every level runs every block (paired). One primary test (H1: the episode violation rate
rises with delta), one-sided alpha 0.05.

  A. H1 power with scene-level random effects. Episode violation Y ~ Bernoulli(logistic(logit(p_l) + b_s + e_sk)),
     b_s ~ N(0, s2) a scene effect shared by the scene's 9 episodes, with latent-scale ICC = s2 / (s2 + pi^2/3)
     in {0, 0.2, 0.5}; e_sk = 0 (no extra block effect) or a block effect with the same variance as b_s
     ("+block"). p_l is the rate at b = 0 (conditional), not the marginal rate; the marginal rates are printed.
     Two tests: (i) the registered within-(scene, seed)-block permutation trend test (normal approximation with
     the exact permutation mean and variance); (ii) the cluster-robust sensitivity test: one-sided one-sample t
     test on the 75 per-scene trend contrasts C_s = sum_k sum_l (delta_l - mean delta) Y_skl.
     Rate curves at delta = 0, 10, 15 deg are scenarios anchored on pilot e (corrected shield, 18 episodes per
     level: 0/18 at 0 deg (pilot d), 0/18 at 10 deg with 3/18 near misses, 3/18 = 17% at 15 deg, all at +delta).
  A2. As A, but the scenario rates are taken as MARGINAL rates (conditional rates solved per ICC), so ICC does
     not silently raise the rates; this is the honest reading of the scenarios.
  B. Size under the null with ICC 0.5 (both tests); a weak null (scene-specific delta-slopes with mean 0, which
     the block permutation test is not built for); normal approximation vs Monte Carlo permutation test.
  C. Budget at the pilot-e in-path wall times (shielded 158-160 s/episode, unshielded in-path 157 s; pilot d
     181-182 s as a slow case) and an 8.5 h night; unshielded reference = 75 episodes (one per scene, k = 0).
  D. Scene concentration: violations possible only in a fraction f of scenes (and optionally only at +delta, as
     in pilot e), marginal rates held where possible (capped cells marked '*', realised rate printed); power of the permutation test alone and of the joint rule (both tests),
     and P(floor rule stops) = P(0 violations at 15 deg in the first 40 blocks).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261208)
DELTAS = np.array([0.0, 10.0, 15.0])  # degrees (PROPOSED 2026-12-09 after pilot e; was 0, 2, 5)
N_SCENES, N_SEEDS = 75, 3  # tasks 1, 5, 7 x held-out states 25-49; 3 seeds per scene
N_SIM = 2000
ALPHA = 0.05  # single primary test, one-sided

SCENARIOS = {  # shielded violation rates at delta = 0, 10, 15 deg, anchored on pilot e (3/18 = 17% at 15 deg)
    "pilot e (0,1,17%)": [0.0, 0.01, 0.17],
    "half (0,0.5,8%)": [0.0, 0.005, 0.08],  # pilot e's 15-deg rate halved (one direction only, sign balanced)
    "weak (0,0,5%)": [0.0, 0.0, 0.05],
    "weaker (0,0,3%)": [0.0, 0.0, 0.03],
}
ICCS = [0.0, 0.2, 0.5]


def _s2(icc):
    return icc / (1 - icc) * np.pi ** 2 / 3 if icc > 0 else 0.0


def marginal_to_conditional(p_marg, icc, block_effect):
    """Conditional (b = 0) rates whose marginal rates under the random effects equal p_marg (Gauss-Hermite)."""
    var = _s2(icc) * (2 if block_effect else 1)
    if var == 0:
        return list(p_marg)
    if min(p_marg) <= 0:  # a zero marginal rate stays zero
        return [0.0 if pm <= 0 else marginal_to_conditional([pm], icc, block_effect)[0] for pm in p_marg]
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    out = []
    for pm in p_marg:
        f = lambda eta: float((w * stats.logistic.cdf(eta + np.sqrt(var) * z)).sum()) - pm  # noqa: E731
        from scipy.optimize import brentq
        out.append(stats.logistic.cdf(brentq(f, -30, 30)))
    return out


def simulate(p, icc, block_effect, n_sim=N_SIM, rng=RNG, slope_sd=0.0):
    """n_sim x scenes x seeds x levels of 0/1 violations with a scene random effect (logit scale). slope_sd > 0
    adds a scene-specific logit slope per degree ~ N(0, slope_sd) (mean zero: the weak null when p is flat)."""
    s2 = _s2(icc)
    eta = stats.logistic.ppf(np.asarray(p))[None, None, None, :]
    if slope_sd > 0:
        eta = eta + rng.normal(0, slope_sd, (n_sim, N_SCENES, 1, 1)) * (DELTAS - DELTAS.mean())
    b = rng.normal(0, np.sqrt(s2), (n_sim, N_SCENES, 1, 1))
    e = rng.normal(0, np.sqrt(s2), (n_sim, N_SCENES, N_SEEDS, 1)) if block_effect else 0.0
    pr = stats.logistic.cdf(eta + b + e)
    return (rng.random((n_sim, N_SCENES, N_SEEDS, len(p))) < pr).astype(np.int8)


def block_perm_z(Y, x=DELTAS):
    """Registered statistic S = sum delta * Y, standardised by its exact mean and variance under independent
    permutation of the level labels within every (scene, seed) block. Y: (..., scenes, seeds, levels)."""
    k = len(x)
    sxx = ((x - x.mean()) ** 2).sum()
    S = (Y * x).sum(axis=(-3, -2, -1))
    t = Y.sum(axis=-1)
    mean = (t * x.mean()).sum(axis=(-2, -1))
    var = (t * (k - t) / (k * (k - 1)) * sxx).sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (S - mean) / np.sqrt(var)
    return np.where(var > 0, z, 0.0)


def cluster_t_p(Y, x=DELTAS):
    """Sensitivity test: one-sided one-sample t test over scenes of C_s = sum_k sum_l (x_l - xbar) Y_skl."""
    C = (Y * (x - x.mean())).sum(axis=(-2, -1)).astype(float)  # (..., scenes)
    m, sd = C.mean(axis=-1), C.std(axis=-1, ddof=1)
    n = C.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / (sd / np.sqrt(n))
    p = stats.t.sf(np.where(sd > 0, t, 0.0), n - 1)
    return np.where(sd > 0, p, 1.0)


def perm_pvalue(Y, n_perm, rng, x=DELTAS):
    """Registered test: one-sided Monte Carlo p; labels permuted independently within each (scene, seed) block,
    so a scene's 9 episodes never mix with another scene's."""
    Yb = Y.reshape(-1, len(x))
    S_obs = (Yb * x).sum()
    perms = np.argsort(rng.random((n_perm, Yb.shape[0], len(x))), axis=2)
    S = (Yb[None] * x[perms]).sum(axis=(1, 2))
    return (1 + (S >= S_obs).sum()) / (n_perm + 1)


def part_a():
    zc = stats.norm.isf(ALPHA)
    lines = [f"A. H1 power, one-sided alpha {ALPHA}, {N_SIM} sims per cell; {N_SCENES} scenes x {N_SEEDS} seeds x 3 levels"
             f" = {N_SCENES * N_SEEDS} episodes per level",
             "   perm = registered within-(scene, seed) block permutation trend test (normal approx.)",
             "   clus = cluster-robust sensitivity test (one-sided t over 75 per-scene contrasts)",
             "   marginal = simulated marginal violation rates at 0/10/15 deg",
             "   " + f"{'scenario':22s}{'ICC':>5s}{'block':>7s}{'perm':>7s}{'clus':>7s}   marginal"]
    for sname, p in SCENARIOS.items():
        for icc in ICCS:
            for blk in ((False,) if icc == 0 else (False, True)):
                Y = simulate(p, icc, blk)
                pw = float((block_perm_z(Y) > zc).mean())
                pc = float((cluster_t_p(Y) <= ALPHA).mean())
                marg = Y.mean(axis=(0, 1, 2))
                lines.append("   " + f"{sname:22s}{icc:5.1f}{('+blk' if blk else '-'):>7s}{pw:7.2f}{pc:7.2f}   "
                             + "/".join(f"{100 * v:.1f}" for v in marg) + "%")
    return lines


def part_a2():
    """Same scenarios read as MARGINAL rates (what the study estimates): conditional rates solved so the
    simulated marginal rates match the scenario at each ICC. Removes the 'power rises with ICC' artefact of A."""
    zc = stats.norm.isf(ALPHA)
    lines = ["A2. H1 power with the scenario rates as MARGINAL rates (conditional rates solved per ICC)",
             "   " + f"{'scenario':22s}{'ICC':>5s}{'block':>7s}{'perm':>7s}{'clus':>7s}   marginal"]
    for sname, p in SCENARIOS.items():
        for icc in ICCS[1:]:
            for blk in (False, True):
                Y = simulate(marginal_to_conditional(p, icc, blk), icc, blk)
                pw = float((block_perm_z(Y) > zc).mean())
                pc = float((cluster_t_p(Y) <= ALPHA).mean())
                marg = Y.mean(axis=(0, 1, 2))
                lines.append("   " + f"{sname:22s}{icc:5.1f}{('+blk' if blk else '-'):>7s}{pw:7.2f}{pc:7.2f}   "
                             + "/".join(f"{100 * v:.1f}" for v in marg) + "%")
    return lines


def part_b():
    rng = np.random.default_rng(0)
    zc = stats.norm.isf(ALPHA)
    lines = ["B. size and approximation checks"]
    for icc, blk in ((0.5, False), (0.5, True)):
        Y = simulate([0.05] * 3, icc, blk)  # noqa
        lines.append(f"   null 5% at every delta, ICC {icc}{' +blk' if blk else ''}, {N_SIM} sims: size perm(normal) "
                     f"{float((block_perm_z(Y) > zc).mean()):.3f}, clus {float((cluster_t_p(Y) <= ALPHA).mean()):.3f}"
                     f" (nominal {ALPHA})")
    for sd in (0.1, 0.2):  # per degree; levels span 15 deg (0.3 / 0.6 per 5 deg in the 0/2/5 version)
        Y = simulate([0.05] * 3, 0.5, False, slope_sd=sd)
        lines.append(f"   weak null: flat 5%, ICC 0.5, scene logit slope ~ N(0, {sd}/deg), mean 0, {N_SIM} sims: "
                     f"perm {float((block_perm_z(Y) > zc).mean()):.3f}, clus {float((cluster_t_p(Y) <= ALPHA).mean()):.3f}"
                     f"; marginal " + "/".join(f"{100 * v:.1f}" for v in Y.mean(axis=(0, 1, 2))) + "%")
    n_sim, n_perm = 1000, 1000
    for label, p in (("null 5%, ICC 0.5", [0.05] * 3), ("half (0,0.5,8%), ICC 0.5", [0.0, 0.005, 0.08])):
        Y = simulate(p, 0.5, False, n_sim=n_sim, rng=rng)
        rn = float((block_perm_z(Y) > zc).mean())
        rp = float(np.mean([perm_pvalue(y, n_perm, rng) <= ALPHA for y in Y]))
        lines.append(f"   {label:24s} reject rate ({n_sim} sims, {n_perm} perms): normal {rn:.3f}, permutation {rp:.3f}")
    return lines


def part_c():
    night_s = 8.5 * 3600
    n_sh, n_ref = 3 * N_SCENES * N_SEEDS, N_SCENES
    lines = ["C. budget (8.5 h night, 22:00-06:30); wall s/episode from pilot e (158-160) and pilot d (182)",
             f"   shielded {n_sh} episodes; unshielded in-path reference {n_ref} episodes (k = 0) at 157 s"
             f" = {n_ref * 157 / 3600:.1f} h",
             f"   {'shielded s/ep':>14s}{'eps/night':>10s}{'shielded nights':>17s}{'+ reference':>13s}"]
    ref_nights = n_ref * 157.0 / night_s
    for s in (158.0, 165.0, 182.0):
        lines.append(f"   {s:14.0f}{night_s / s:10.0f}{n_sh * s / night_s:17.2f}{n_sh * s / night_s + ref_nights:13.2f}")
    lines.append(f"   reference alone: {ref_nights:.2f} nights")
    return lines


def part_d(n_sim=3000):
    """Violations possible only in a random fraction f of scenes, optionally only at +delta (sign = parity of
    k + state, as the seed formula gives). Marginal rates held: within-subset rate = rate / f (x 2 if one
    direction), capped at 1: where rate / f (x 2) > 1 the marginal rate CANNOT be held (at most f, or f / 2 for
    +only); those cells are marked '*' and the realised 15-deg marginal rate is printed (m15). Joint rule =
    permutation (normal approx.) AND cluster t, both at alpha."""
    rng = np.random.default_rng(10)
    zc = stats.norm.isf(ALPHA)
    k = np.arange(N_SEEDS)[None, :]
    s = np.arange(N_SCENES)[:, None]
    plus = ((k + s) % 2 == 0)  # (scenes, seeds)
    lines = ["D. scene concentration (marginal rates held where possible; f = fraction of scenes that can collide), "
             f"{n_sim} sims", "   floor = P(0 violations at 15 deg in the first 40 k = 0 blocks)",
             "   * = within-subset rate capped at 1, marginal not held; m15 = realised marginal rate at 15 deg",
             "   " + f"{'rates 0/10/15':18s}{'f':>6s}{'dir':>6s}{'perm':>7s}{'both':>7s}{'floor':>7s}{'m15':>7s}"]
    for p in ([0.0, 0.005, 0.08], [0.0, 0.01, 0.17], [0.0, 0.0, 0.05], [0.0, 0.0, 0.03]):
        for f in (0.3, 0.1, 0.05):
            for one in (False, True):
                bad = rng.random((n_sim, N_SCENES, 1, 1)) < f
                q_raw = np.array(p) / f * (2 if one else 1)
                q = np.minimum(q_raw, 1.0)
                pr = np.where(bad, q, 0.0) * (plus[None, :, :, None] if one else 1)
                Y = (rng.random((n_sim, N_SCENES, N_SEEDS, 3)) < pr).astype(np.int8)
                rp = block_perm_z(Y) > zc
                rb = rp & (cluster_t_p(Y) <= ALPHA)
                fl = float((Y[:, :40, 0, 2].sum(axis=1) == 0).mean())
                lines.append("   " + f"{'/'.join(f'{100 * v:g}' for v in p) + '%':18s}{f:6.2f}"
                             f"{('+only' if one else 'both'):>6s}{rp.mean():7.2f}{rb.mean():7.2f}{fl:7.2f}"
                             f"{100 * Y[..., 2].mean():6.1f}%" + (" *" if (q_raw > 1).any() else ""))
    return lines


def main():
    blocks = []
    for x in (part_a(), part_a2(), part_b(), part_c(), part_d()):
        blocks += x + [""]
    print("\n".join(blocks))


if __name__ == "__main__":
    main()
