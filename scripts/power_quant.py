"""Power of the pre-registered quantisation x shift test (paper/quantization-robustness/PREREG.md), simulated from
the fp32 episodes already recorded. Runs no policy; reads ~/vla-atlas-data/runs/*/episodes.jsonl.

  python scripts/power_quant.py [--sims 2000] [--out paper/quantization-robustness/power.json]

Generative model (fixed before any quantised episode exists):
- Layout propensities. For every LIBERO layout 0-19 and level (stock, camera +20, +30, lighting 0.15, 1.6), the
  fp32 successes over the distinct (layout, seed) cells recorded so far (camera1-5x20x2, camera2-7x20x2-fresh,
  lighting3-3x20x3, lighting2-5x4x8; a cell recorded by two runs counts once: they are identical) give a
  Beta posterior under a Beta prior fitted to all 20 layouts at that level (maximum marginal likelihood).
  A simulated layout is one of the 20 drawn with replacement, with its propensities drawn from those posteriors.
- Seed coupling. Episodes of one (layout, seed) block share a uniform with probability c each (so two episodes
  share it with probability c^2) and otherwise draw their own; success = uniform < propensity. c is the value
  (grid 0, 0.05, .., 1) whose simulated excess agreement (two levels on the same seed vs on different seeds of
  the same layout) matches camera1's and camera2's (stock, +20, +30); rows with c = 0.5 show the sensitivity to
  it. The quantised episode of a cell reuses the fp32 episode's uniform with extra probability cq (cq = 0:
  quantisation decorrelates a rollout as much as a change of level does; cq near 1: it barely changes it).
- Quantisation effect. logit p_q = logit p_f + gamma (all levels) + delta (shift levels only). delta is the
  interaction on the logit scale; every row also reports the implied interaction in success-rate points.
The test is the primary statistic of scripts/analyze_quant.py; the sign-flip p uses 2,000 random sign vectors per
simulated experiment (checked against 100,000 on a subset).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import analyze_quant as Q  # noqa: E402

RUNS = ["camera1-5x20x2", "camera2-7x20x2-fresh", "lighting3-3x20x3", "lighting2-5x4x8"]
LEVELS = {"stock": "stock", "cam+20": ("camera", 20.0), "cam+30": ("camera", 30.0),
          "light0.15": ("lighting", 0.15), "light1.6": ("lighting", 1.6)}
CONTRASTS = {"camera +20/+30": ["cam+20", "cam+30"], "camera +30": ["cam+30"],
             "lighting 0.15/1.6": ["light0.15", "light1.6"]}


def load(runs_dir: Path) -> dict:
    eps = []
    for r in RUNS:
        eps += Q.read_episodes(runs_dir / r)
    cs = Q.cells(eps, "fp32 history")
    return {k: bool(e["success"]) for k, e in cs.items()}, cs


def fit_beta(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    def nll(x):
        a, b = np.exp(x)
        return -np.sum(betaln(k + a, n - k + b) - betaln(a, b))
    r = minimize(nll, np.log([1.0, 1.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return tuple(np.exp(r.x))


def posteriors(cs: dict) -> dict:
    out = {}
    for name, key in LEVELS.items():
        k, n = np.zeros(20), np.zeros(20)
        for (lv, i, s), y in cs.items():
            if lv == key and i < 20:
                k[i] += y
                n[i] += 1
        a, b = fit_beta(k, n)
        out[name] = {"a": a + k, "b": b + n - k, "k": k, "n": n, "prior": (a, b)}
    return out


def excess_agreement(y: dict) -> tuple[float, int]:
    """y: {(level name, layout, seed): success}. Mean over layouts and pairs of levels of
    P(agree | same seed) - P(agree | different seeds of the same layout)."""
    by = defaultdict(dict)
    for (nm, i, s), v in y.items():
        by[i].setdefault(s, {})[nm] = v
    vals = []
    for i, seeds in by.items():
        ss = sorted(seeds)
        names = sorted({nm for s in ss for nm in seeds[s]})
        for x in range(len(names)):
            for z in range(x + 1, len(names)):
                a, b = names[x], names[z]
                same = [seeds[s][a] == seeds[s][b] for s in ss if a in seeds[s] and b in seeds[s]]
                diff = [seeds[s][a] == seeds[t][b] for s in ss for t in ss
                        if s != t and a in seeds[s] and b in seeds[t]]
                if same and diff:
                    vals.append(np.mean(same) - np.mean(diff))
    return float(np.mean(vals)), len(vals)


def fit_coupling(cs: dict, post: dict, rng, reps: int = 400) -> dict:
    """c such that the model reproduces the observed excess agreement of two levels on the same seed over two
    seeds of the same layout, in the camera runs (camera1, camera2: 20 layouts x 2 seeds x stock, +20, +30)."""
    names = ["stock", "cam+20", "cam+30"]
    obs_vals = []
    for run, base in (("camera1", (1000, 2000)), ("camera2", (10000, 11000))):
        y = {}
        for (lv, i, s), v in cs.items():
            for nm in names:
                if lv == LEVELS[nm] and i < 20 and s - i in base:
                    y[(nm, i, s)] = v
        obs_vals.append(excess_agreement(y)[0])
    obs = float(np.mean(obs_vals))
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    sim = []
    for c in grid:
        vals = []
        for _ in range(reps):
            pf = {nm: rng.beta(post[nm]["a"], post[nm]["b"]) for nm in names}
            y = {}
            for s in (0, 1):
                ub = rng.random(20)
                for nm in names:
                    u = np.where(rng.random(20) < c, ub, rng.random(20))
                    for i in range(20):
                        y[(nm, i, s)] = bool(u[i] < pf[nm][i])
            vals.append(excess_agreement(y)[0])
        sim.append(float(np.mean(vals)))
    best = int(np.argmin(np.abs(np.array(sim) - obs)))
    return {"observed_excess_agreement": obs, "by_run": obs_vals, "grid_c": grid.tolist(), "simulated": sim,
            "c": float(grid[best])}


def timing(runs_dir: Path) -> dict:
    """Seconds per successful and per failed episode on the two nights with the machine to themselves
    (camera1-5x20x2, lighting3-3x20x3; camera2 shared its first hours with a training run)."""
    succ, fail = [], []
    for r in ("camera1-5x20x2", "lighting3-3x20x3"):
        for e in Q.read_episodes(runs_dir / r):
            (succ if e["success"] else fail).append(e["wall_s"])
    return {"success_s": float(np.mean(succ)), "failure_s": float(np.mean(fail)), "n": len(succ) + len(fail)}


def simulate(post, contrast, n_layouts, blocks, delta, gamma, c, cq, sims, rng, exact_check=0, flips=2000):
    """Returns power at alpha .05 and .025 (normal approx), mean implied interaction, mean SE, and optionally the
    agreement of the approximate p with the exact sign-flip p."""
    names = ["stock", *contrast]
    k = len(contrast)
    rej05 = rej025 = 0
    implied, ses, checks = [], [], []
    for sim in range(sims):
        src = rng.integers(0, 20, size=n_layouts)
        pf = {nm: rng.beta(post[nm]["a"][src], post[nm]["b"][src]) for nm in names}
        pq = {nm: expit(logit(np.clip(pf[nm], 1e-6, 1 - 1e-6)) + gamma + (delta if nm != "stock" else 0.0))
              for nm in names}
        implied.append(float(np.mean(np.mean([pq[nm] - pf[nm] for nm in contrast], 0) - (pq["stock"] - pf["stock"]))))
        T = np.zeros(n_layouts, np.int64)
        for _ in range(blocks):
            ub = rng.random(n_layouts)
            yf, yq = {}, {}
            for nm in names:
                uf = np.where(rng.random(n_layouts) < c, ub, rng.random(n_layouts))
                own = np.where(rng.random(n_layouts) < c, ub, rng.random(n_layouts))
                uq = np.where(rng.random(n_layouts) < cq, uf, own)
                yf[nm] = (uf < pf[nm]).astype(np.int64)
                yq[nm] = (uq < pq[nm]).astype(np.int64)
            d = sum(yq[nm] - yf[nm] for nm in contrast) - k * (yq["stock"] - yf["stock"])
            T += d
        s2 = float(np.sum(T.astype(float) ** 2))
        signs = rng.choice(np.array([-1, 1], np.int64), size=(flips, n_layouts))
        p = (1 + int((np.abs(signs @ T) >= abs(int(T.sum()))).sum())) / (1 + flips)
        rej05 += p < 0.05
        rej025 += p < 0.025
        ses.append(math.sqrt(s2) / (k * n_layouts * blocks))
        if sim < exact_check:
            pe, _ = Q.signflip_p(T, rng, mc=100000)
            checks.append((p, pe))
    out = {"power_05": rej05 / sims, "power_025": rej025 / sims, "implied_delta_pts": 100 * float(np.mean(implied)),
           "se_pts": 100 * float(np.mean(ses))}
    if checks:
        ap = np.array(checks)
        out["mc2000_vs_mc100000"] = {"n": len(checks),
                                     "reject05_agree": float(np.mean((ap[:, 0] < .05) == (ap[:, 1] < .05))),
                                     "max_abs_diff_p": float(np.max(np.abs(ap[:, 0] - ap[:, 1])))}
    return out


# The nights of PREREG.md section 9: (run label, arms, layouts, levels per block). Model loads ~60 s per run.
NIGHTS = {
    "1, Tue Dec 8": [("reuse check", 1, 3, ["stock", "cam+30"]), ("A x int8, int4", 2, 20, ["stock", "cam+20", "cam+30"]),
                     ("B1, B2 x 3 arms", 6, 10, ["stock", "cam+20", "cam+30"])],
    "2, Thu Dec 10": [("C1-C3 x 3 arms", 9, 10, ["stock", "cam+20", "cam+30"])],
    "3, Fri Dec 11": [("C4 x 3 arms", 3, 10, ["stock", "cam+20", "cam+30"]),
                      ("A x render-int8, render-int4", 2, 20, ["stock", "cam+20", "cam+30"]),
                      ("lighting B1 x 3 arms", 3, 10, ["light0.15", "light1.6"])],
    "4, Sat Dec 12": [("lighting B2 x 3 arms", 3, 10, ["light0.15", "light1.6"]),
                      ("lighting A x 3 arms", 3, 20, ["light0.15", "light1.6"])],
}
LOAD_S = 60.0


def budget(post, tm) -> dict:
    """Episodes and hours per night at the fp32 time per episode (success_s at the level's fp32 rate, failure_s
    otherwise), and at 1.15x for quantised arms that fail more often or run slower."""
    rate = {nm: float(post[nm]["k"].sum() / post[nm]["n"].sum()) for nm in post}
    sec = {nm: rate[nm] * tm["success_s"] + (1 - rate[nm]) * tm["failure_s"] for nm in rate}
    out = {"seconds_per_episode": sec, "nights": {}}
    for night, runs in NIGHTS.items():
        eps = sum(n * L * len(lv) for _, n, L, lv in runs)
        s = sum(n * L * sum(sec[x] for x in lv) for _, n, L, lv in runs)
        loads = (sum(n for _, n, _, _ in runs)) * LOAD_S
        out["nights"][night] = {"episodes": eps, "hours": (s + loads) / 3600, "hours_1.15x": (1.15 * s + loads) / 3600}
    return out


DESIGNS = [  # name, layouts, blocks per layout, contrast; cost below counts episodes per arm
    ("min: 40 layouts x 1 block", 40, 1),
    ("20 layouts x 2 blocks", 20, 2),
    ("full: 40 layouts x 2 blocks", 40, 2),
    ("40 layouts x 3 blocks", 40, 3),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", type=Path, default=REPO / "paper" / "quantization-robustness" / "power.json")
    ap.add_argument("--budget-only", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    _, cs_full = load(a.runs_dir)
    cs = {k: bool(e["success"]) for k, e in cs_full.items()}
    post = posteriors(cs)
    coup = fit_coupling(cs, post, rng)
    tm = timing(a.runs_dir)
    c = coup["c"]
    summary = {
        "fp32_history": {nm: {"successes": int(post[nm]["k"].sum()), "cells": int(post[nm]["n"].sum()),
                              "rate": float(post[nm]["k"].sum() / post[nm]["n"].sum()),
                              "beta_prior": [round(x, 3) for x in post[nm]["prior"]]} for nm in post},
        "coupling": coup, "timing": tm, "budget": budget(post, tm), "sims": a.sims, "seed": a.seed, "rows": []}
    print(json.dumps({k: summary[k] for k in ("fp32_history", "coupling", "timing", "budget")}, indent=1))
    if a.budget_only:
        return
    grid_delta = [0.0, -0.5, -1.0, -1.5, -2.0]
    for cname, contrast in CONTRASTS.items():
        for dname, L, m in DESIGNS:
            if cname != "camera +20/+30" and dname.startswith("40 layouts x 3"):
                continue
            for cq, gamma, cc in ((0.0, 0.0, c), (0.5, 0.0, c), (0.9, 0.0, c), (0.5, -0.5, c), (0.0, 0.0, 0.5)):
                if cc != c and cname != "camera +20/+30":
                    continue
                for delta in grid_delta:
                    chk = 300 if (delta in (0.0, -1.0) and cq == 0.5 and gamma == 0.0 and cc == c
                                  and cname == "camera +20/+30" and L == 40 and m == 1) else 0
                    r = simulate(post, contrast, L, m, delta, gamma, cc, cq, a.sims, rng, exact_check=chk)
                    row = {"contrast": cname, "design": dname, "layouts": L, "blocks_per_layout": m,
                           "c": cc, "cq": cq, "gamma": gamma, "delta_logit": delta} | r
                    summary["rows"].append(row)
                    print(f"{cname:18s} {dname:28s} c={cc:.2f} cq={cq:.1f} g={gamma:+.1f} d={delta:+.1f}: "
                          f"implied {r['implied_delta_pts']:+5.1f} pts, SE {r['se_pts']:4.1f}, "
                          f"power .05 {r['power_05']:.2f} .025 {r['power_025']:.2f}"
                          + (f"  check {r['mc2000_vs_mc100000']}" if "mc2000_vs_mc100000" in r else ""), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
