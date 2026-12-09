# REVIEW NOTE 2026-12-09: scratch check. Uses equally spaced level scores {0, 1, 2}, not the registered delta
# {0, 10, 15}, and caps rate/f at 1 (marginal not held in some cells). Superseded by power_part1.py part D.
# Power of H1 under pilot-e-like rates: 75 scenes x 3 seeds x 3 levels, within-(scene,seed) permutation of
# level labels (exact: 6 orderings per block -> use normal approx of the stratified statistic) and the cluster t.
import numpy as np
from scipy import stats
rng = np.random.default_rng(9)
def sim(rates, sd_scene, one_sided_dir, nsim=2000, S=75, K=3, lev=np.array([0, 1, 2])):
    pP = pT = 0
    for _ in range(nsim):
        u = rng.normal(0, sd_scene, S)                       # scene log-odds effect (affects all levels)
        sign = np.array([[1 if (k + s) % 2 == 0 else -1 for k in range(K)] for s in range(S)])  # error direction
        Y = np.zeros((S, K, 3))
        for j, r in enumerate(rates):
            if r == 0: continue
            eff = r * (2 if one_sided_dir else 1)             # same marginal rate, concentrated in one direction
            lo = np.log(eff / (1 - eff)) + u[:, None]
            p = 1 / (1 + np.exp(-lo))
            if one_sided_dir: p = np.where(sign > 0, p, 0.0)
            Y[:, :, j] = rng.random((S, K)) < p
        # permutation null moments within each block: statistic T = sum lev . Y
        T = (Y * lev).sum()
        m = Y.sum(2); mu = m * lev.mean()
        # var of sum lev_pi . y under random permutation of 3 labels: (n/(n-1)) * var_lev * sum (y - ybar)^2 ... exact for n=3
        vy = ((Y - Y.mean(2, keepdims=True)) ** 2).sum(2); var = vy * lev.var() * 3 / 2
        z = (T - mu.sum()) / np.sqrt(max(var.sum(), 1e-12))
        p_perm = 1 - stats.norm.cdf(z)
        c = (Y * (lev - lev.mean())).sum(2).mean(1)        # per-scene trend contrast
        p_t = 1 - stats.t.cdf(c.mean() / (c.std(ddof=1) / np.sqrt(S) + 1e-12), S - 1) if c.std() > 0 else 1.0
        pP += p_perm <= 0.05; pT += (p_perm <= 0.05) and (p_t <= 0.05)
    return pP / nsim, pT / nsim
for name, rates in [("0/10/15 pilot", (0.0, 0.01, 0.167)), ("0/10/15 weaker", (0.0, 0.0, 0.08)),
                    ("0/10/15 weak", (0.0, 0.0, 0.05)), ("0/5/15", (0.0, 0.0, 0.167))]:
    for sd in (0.0, 1.0, 2.0):
        for one in (False, True):
            a, b = sim(rates, sd, one)
            print(f"{name:16s} sceneSD {sd} onesided {one!s:5s}  perm {a:.3f}  perm&clusterT {b:.3f}")
