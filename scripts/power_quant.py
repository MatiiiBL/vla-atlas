"""Power of the pre-registered quantisation x shift test (paper/quantization-robustness/PREREG.md), simulated from
the fp32 episodes already recorded. Runs no policy; reads ~/vla-atlas-data/runs/*/episodes.jsonl.

  python scripts/power_quant.py [--sims 2000] [--out paper/quantization-robustness/power.json]

Generative model (fixed before any quantised episode exists):
- Layout propensities. For every LIBERO layout 0-19 and level (stock, camera +20, +30, lighting 0.15, 1.6), the
  fp32 successes over the distinct (layout, seed) cells recorded so far (camera1-5x20x2, camera2-7x20x2-fresh,
  lighting3-3x20x3, lighting2-5x4x8; a cell recorded by two runs counts once: they are identical) give a
  Beta posterior under a Beta prior fitted to all 20 layouts at that level (maximum marginal likelihood).
  A simulated layout is one of the 20 drawn with replacement, with its propensities drawn from those posteriors.
- Chance shared within an arm. Each level of a (layout, seed) block shares the arm's block uniform with
  probability c and otherwise draws its own; success = uniform < propensity. c is the value (grid 0, 0.05, .., 1)
  whose simulated within-layout, between-seed variance of g = sum over shifted levels - k x stock matches the
  recorded fp32 blocks (camera1 + camera2 for the camera contrast, lighting3 for lighting); no model is needed
  for the observed value.
- Chance shared between arms. The quantised arm's block uniform is the reference's with probability rho and its
  own otherwise; at the same level a quantised episode copies its reference twin's uniform with probability cq.
  rho = cq = 0 (no shared chance) is the planning row; more sharing raises power.
- Quantisation effect. logit p_q = logit p_f + gamma (all levels) + delta (shift levels only). delta is the
  interaction on the logit scale; every row also reports the implied interaction in success-rate points.
The test is the primary statistic of scripts/analyze_quant.py (exact sign-flip p by convolution); a rejection
counts as power only when the estimate is negative.
The budget fills scripts/qr_chain.sh's queue (its dry run, without the runs it marks "only if flagged") into the
night windows, from the measured time per success and per failure.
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
CONTRASTS = {"camera +20/+30": ["cam+20", "cam+30"], "lighting 0.15/1.6": ["light0.15", "light1.6"]}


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


def contrast_var_within(y: dict, contrast: list[str]) -> float:
    """y: {(level name, layout, seed): success}. Mean over layouts of the within-layout (between-seed) variance
    of g = sum over the shift levels of success - k x stock success (ddof 1). Model-free."""
    by = defaultdict(dict)
    for (nm, i, s), v in y.items():
        by[(i, s)][nm] = int(v)
    g = defaultdict(list)
    for (i, s), lv in by.items():
        if all(nm in lv for nm in ["stock", *contrast]):
            g[i].append(sum(lv[nm] for nm in contrast) - len(contrast) * lv["stock"])
    return float(np.mean([np.var(v, ddof=1) for v in g.values() if len(v) > 1]))


def history_blocks(cs: dict, runs: tuple) -> dict:
    """{(level name, layout, seed): success} for the named seed bases (layout + base) on layouts 0-19."""
    y = {}
    for (lv, i, s), v in cs.items():
        for nm, key in LEVELS.items():
            if lv == key and i < 20 and s - i in runs:
                y[(nm, i, s)] = v
    return y


def fit_coupling(cs: dict, post: dict, contrast: list[str], runs: tuple, rng, reps: int = 300) -> dict:
    """c (grid 0..1 by 0.05) whose simulated within-layout variance of g matches the recorded fp32 blocks:
    camera1 + camera2 (4 seeds per layout) for the camera contrast, lighting3 (3 seeds) for lighting."""
    names = ["stock", *contrast]
    y = history_blocks(cs, runs)
    seeds = sorted({s - i for (_, i, s) in y})
    obs = contrast_var_within(y, contrast)
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    sim = []
    for c in grid:
        vals = []
        for _ in range(reps):
            pf = {nm: rng.beta(post[nm]["a"], post[nm]["b"]) for nm in names}
            g = np.zeros((20, len(seeds)))
            for j in range(len(seeds)):
                ub = rng.random(20)
                for nm in names:
                    u = np.where(rng.random(20) < c, ub, rng.random(20))
                    g[:, j] += (u < pf[nm]) * (1 if nm != "stock" else -len(contrast))
            vals.append(float(np.mean(np.var(g, axis=1, ddof=1))))
        sim.append(float(np.mean(vals)))
    best = int(np.argmin(np.abs(np.array(sim) - obs)))
    return {"observed_var_within": obs, "seed_bases": seeds, "grid_c": grid.tolist(), "simulated": sim,
            "c": float(grid[best]), "excess_agreement": excess_agreement({k: v for k, v in y.items() if k[0] in names})[0]}


def timing(runs_dir: Path) -> dict:
    """Seconds per successful and per failed episode on the two nights with the machine to themselves
    (camera1-5x20x2, lighting3-3x20x3; camera2 shared its first hours with a training run)."""
    succ, fail = [], []
    for r in ("camera1-5x20x2", "lighting3-3x20x3"):
        for e in Q.read_episodes(runs_dir / r):
            (succ if e["success"] else fail).append(e["wall_s"])
    return {"success_s": float(np.mean(succ)), "failure_s": float(np.mean(fail)), "n": len(succ) + len(fail)}


def simulate(post, contrast, n_layouts, blocks, delta, gamma, c, rho, cq, sims, rng):
    """Power of the primary statistic. Within an arm, the levels of a block share the arm's block uniform with
    probability c each. The quantised arm's block uniform is the reference's with probability rho (a shared seed
    effect) and its own otherwise; at the same level the quantised episode copies its reference twin's uniform with
    probability cq. A rejection counts only with the hypothesised sign (delta_hat < 0), as the decision rule does."""
    names = ["stock", *contrast]
    k = len(contrast)
    rej05 = rej025 = two_sided05 = 0
    implied, ses = [], []
    for _ in range(sims):
        src = rng.integers(0, 20, size=n_layouts)
        pf = {nm: rng.beta(post[nm]["a"][src], post[nm]["b"][src]) for nm in names}
        pq = {nm: expit(logit(np.clip(pf[nm], 1e-6, 1 - 1e-6)) + gamma + (delta if nm != "stock" else 0.0))
              for nm in names}
        implied.append(float(np.mean(np.mean([pq[nm] - pf[nm] for nm in contrast], 0) - (pq["stock"] - pf["stock"]))))
        T = np.zeros(n_layouts, np.int64)
        for _ in range(blocks):
            ubf = rng.random(n_layouts)
            ubq = np.where(rng.random(n_layouts) < rho, ubf, rng.random(n_layouts))
            d = np.zeros(n_layouts, np.int64)
            for nm in names:
                uf = np.where(rng.random(n_layouts) < c, ubf, rng.random(n_layouts))
                own = np.where(rng.random(n_layouts) < c, ubq, rng.random(n_layouts))
                uq = np.where(rng.random(n_layouts) < cq, uf, own)
                w = 1 if nm != "stock" else -k
                d += w * ((uq < pq[nm]).astype(np.int64) - (uf < pf[nm]).astype(np.int64))
            T += d
        p, _ = Q.signflip_p(T)
        neg = T.sum() < 0
        rej05 += (p < 0.05) and neg
        rej025 += (p < 0.025) and neg
        two_sided05 += p < 0.05
        ses.append(math.sqrt(float(np.sum(T.astype(float) ** 2))) / (k * n_layouts * blocks))
    return {"power_05": rej05 / sims, "power_025": rej025 / sims, "two_sided_rejection_05": two_sided05 / sims,
            "implied_delta_pts": 100 * float(np.mean(implied)), "se_pts": 100 * float(np.mean(ses))}


# The night budget: scripts/qr_chain.sh's queue (read from its dry run, so the two cannot drift), filled into the
# available windows in order. Measured: ~15 s per run to load the policy and post-process; quantising is assumed to
# add 30 s per quantised run (unmeasured). A window is 22:00:15 to 07:26 (the last episode start before a 07:30
# stop with run_sweep's 240 s reserve): 9.43 h. Slowdown multiplies quantised episodes only.
NIGHTS = ["Tue Dec 8", "Thu Dec 10", "Fri Dec 11", "Sat Dec 12", "Sun Dec 13", "Mon Dec 14", "Tue Dec 15",
          "Wed Dec 16"]
WINDOW_H = 9.43
LEVEL_NAME = {("camera", "0"): "stock", ("camera", "20"): "cam+20", ("camera", "30"): "cam+30",
              ("lighting", "0.15"): "light0.15", ("lighting", "1.6"): "light1.6"}


def chain_queue() -> list[dict]:
    import os
    import subprocess

    import tempfile

    with tempfile.TemporaryDirectory() as empty:  # the full queue: no skip file, no flags
        out = subprocess.run(["bash", str(REPO / "scripts" / "qr_chain.sh"), "2026-12-08 22:00", "2026-12-09 07:30"],
                             capture_output=True, text=True, env=os.environ | {"QR_DRY": "1", "VLA_ATLAS_DATA": empty},
                             check=True).stdout
    queue = []
    for line in out.splitlines():
        if not line.startswith("qr-") or line.endswith("(only if flagged)"):
            continue
        head, layouts = line.split(" episodes  layouts ")
        f = head.split()
        run, factor, quant = f[0], f[1], f[-2]
        levels = f[2:f.index("seeds")]
        inits = layouts.split(" policy ")[0].split()
        queue.append({"run": run, "factor": factor, "levels": levels, "layouts": len(inits), "quant": quant})
    return queue


STAGES = {  # stage -> the last run of it in the queue
    "camera 40 x 1 (A + B)": "qr-camB4-w8a8", "checks": "qr-repro-camA-w4g32a8",
    "camera 40 x 2 (+ C)": "qr-camC4-w8a8", "camera 40 x 3 (+ D)": "qr-camD4-w8a8",
    "lighting": "qr-lightA-w4g32a8", "planned queue (+ descriptive)": "qr-camA-fp32lin",
    "extension: camera 40 x 4 (+ E)": "qr-camE4-w8a8"}


def budget(post, tm, slowdowns=(1.0, 1.15, 1.5)) -> dict:
    """Fill the queue into the windows in order. A run cut by a stop resumes the next night; each night pays the
    run's load overhead again."""
    rate = {nm: float(post[nm]["k"].sum() / post[nm]["n"].sum()) for nm in post}
    sec = {nm: rate[nm] * tm["success_s"] + (1 - rate[nm]) * tm["failure_s"] for nm in rate}
    queue = chain_queue()
    assert all(any(q["run"] == r for q in queue) for r in STAGES.values()), "STAGES names a run not in the queue"
    out = {"seconds_per_episode": sec, "window_h": WINDOW_H, "runs": len(queue),
           "episodes": sum(len(q["levels"]) * q["layouts"] for q in queue), "fills": {}}
    for slow in slowdowns:
        night, used, finish = 0, 0.0, {}
        for q in queue:
            k = slow if q["quant"] != "fp32" else 1.0
            over = 15 + (30 if q["quant"] != "fp32" else 0)
            used += over
            for nm in [LEVEL_NAME[(q["factor"], lv)] for lv in q["levels"]] * q["layouts"]:
                t = k * sec[nm]
                if used + t > WINDOW_H * 3600:
                    night, used = night + 1, float(over)
                used += t
            finish[q["run"]] = night
        hours = sum(15 + (30 if q["quant"] != "fp32" else 0) + q["layouts"] * sum(
            (slow if q["quant"] != "fp32" else 1.0) * sec[LEVEL_NAME[(q["factor"], lv)]] for lv in q["levels"])
            for q in queue) / 3600
        out["fills"][f"{slow:g}x"] = {
            "hours_total": hours,
            "stage_complete_after_night": {st: finish[r] + 1 for st, r in STAGES.items()},
            "stage_complete_on": {st: NIGHTS[finish[r]] if finish[r] < len(NIGHTS) else "later"
                                  for st, r in STAGES.items()}}
    return out


DESIGNS = {  # contrast -> [(name, layouts, blocks per layout)]
    "camera +20/+30": [("minimal: 40 layouts x 1 block", 40, 1), ("full: 40 layouts x 2 blocks", 40, 2),
                       ("40 x 3", 40, 3), ("40 x 4", 40, 4)],
    "lighting 0.15/1.6": [("design: 40 layouts x 1 block", 40, 1), ("40 x 2", 40, 2)],
}
SCENARIOS = [  # (rho, cq, gamma): rho = 0, cq = 0 is the planning row
    (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.0, -0.5)]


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
    coup = {"camera +20/+30": fit_coupling(cs, post, ["cam+20", "cam+30"], (1000, 2000, 10000, 11000), rng),
            "lighting 0.15/1.6": fit_coupling(cs, post, ["light0.15", "light1.6"], (1000, 2000, 3000), rng)}
    tm = timing(a.runs_dir)
    summary = {
        "fp32_history": {nm: {"successes": int(post[nm]["k"].sum()), "cells": int(post[nm]["n"].sum()),
                              "rate": float(post[nm]["k"].sum() / post[nm]["n"].sum()),
                              "beta_prior": [round(x, 3) for x in post[nm]["prior"]]} for nm in post},
        "coupling": coup, "timing": tm, "budget": budget(post, tm), "sims": a.sims, "seed": a.seed, "rows": []}
    print(json.dumps({k: summary[k] for k in ("fp32_history", "coupling", "timing")}, indent=1))
    if a.budget_only:
        print(json.dumps(summary["budget"], indent=1))
        return
    for cname, contrast in CONTRASTS.items():
        if cname not in DESIGNS:
            continue
        c = coup[cname]["c"]
        for dname, L, m in DESIGNS[cname]:
            for rho, cq, gamma in SCENARIOS:
                if cname != "camera +20/+30" and (rho, cq, gamma) not in ((0.0, 0.0, 0.0), (0.0, 0.0, -0.5)):
                    continue
                for delta in [0.0, -0.5, -1.0, -1.5, -2.0]:
                    r = simulate(post, contrast, L, m, delta, gamma, c, rho, cq, a.sims, rng)
                    row = {"contrast": cname, "design": dname, "layouts": L, "blocks_per_layout": m, "c": c,
                           "rho": rho, "cq": cq, "gamma": gamma, "delta_logit": delta} | r
                    summary["rows"].append(row)
                    print(f"{cname:18s} {dname:30s} c={c:.2f} rho={rho:.1f} cq={cq:.1f} g={gamma:+.1f} d={delta:+.1f}: "
                          f"implied {r['implied_delta_pts']:+5.1f} pts, SE {r['se_pts']:4.1f}, power (delta<0) "
                          f".05 {r['power_05']:.2f} .025 {r['power_025']:.2f}, two-sided .05 {r['two_sided_rejection_05']:.3f}",
                          flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
