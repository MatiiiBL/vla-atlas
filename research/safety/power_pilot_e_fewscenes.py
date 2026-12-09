# REVIEW NOTE 2026-12-09: scratch check. Uses equally spaced level scores {0, 1, 2}, not the registered delta
# {0, 10, 15}, and caps rate/f at 1 (marginal not held in some cells). Superseded by power_part1.py part D.
# Violations only possible in a fraction f of scenes (and optionally one error direction); 75 scenes x 3 seeds.
import numpy as np
from scipy import stats
rng = np.random.default_rng(10)
lev = np.array([0., 1., 2.])
def one(rates, f, onedir, S=75, K=3):
    bad = rng.random(S) < f
    sign = np.array([[1 if (k + s) % 2 == 0 else -1 for k in range(K)] for s in range(S)])
    Y = np.zeros((S, K, 3))
    for j, r in enumerate(rates):
        p = min(r / f * (2 if onedir else 1), 1.0)
        pr = np.where(bad[:, None], p, 0.0) * (np.where(sign > 0, 1, 0) if onedir else 1)
        Y[:, :, j] = rng.random((S, K)) < pr
    T = (Y * lev).sum(); mu = (Y.sum(2) * lev.mean()).sum()
    var = (((Y - Y.mean(2, keepdims=True)) ** 2).sum(2) * lev.var() * 1.5).sum()
    pp = 1 - stats.norm.cdf((T - mu) / np.sqrt(var)) if var > 0 else 1.0
    c = (Y * (lev - 1)).sum(2).mean(1)
    pt = 1 - stats.t.cdf(c.mean() / (c.std(ddof=1) / np.sqrt(S)), S - 1) if c.std() > 0 else 1.0
    return pp <= 0.05, (pp <= 0.05) and (pt <= 0.05)
for rates in [(0, 0.01, 0.167), (0, 0, 0.08), (0, 0, 0.05), (0, 0, 0.03)]:
    for f in (0.3, 0.1, 0.05):
        for od in (False, True):
            r = np.array([one(rates, f, od) for _ in range(3000)])
            print(f"rates {rates} f {f} onedir {od!s:5s} perm {r[:,0].mean():.3f} both {r[:,1].mean():.3f}")
