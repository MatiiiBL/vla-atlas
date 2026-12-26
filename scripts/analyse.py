"""Paired analysis of a sweep: per-level rates, every level against stock, and (colour) said vs unsaid.

  python scripts/analyse.py RUN_ID [RUN_ID ...] [--results-dir results]

Reads results/RUN_ID/episodes.jsonl, writes results/RUN_ID/analysis.json and prints Markdown tables.

Every level runs the same (initial state, seed) pairs, so two levels are compared pair by pair:
- exact McNemar test: of the pairs where the outcomes differ, how many went each way
  (two-sided binomial test, p = 0.5), Holm-adjusted across the comparisons in one table;
- the difference in success rate with a 95% interval from a cluster bootstrap over initial states
  (seeds of one initial state are not independent: some starts almost always fail or succeed);
- the primary p: a sign-flip permutation test over initial states (each state's summed difference keeps
  or flips its sign; exact for up to 20 states), Holm-adjusted. It respects that clustering, which the
  McNemar test (pairs as independent) does not; the pooled colour comparisons reuse each stock pair once
  per colour, so only the permutation p is meaningful for them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from atlas.factors import FACTORS, WORDED, COLOURS

REPO = Path(__file__).resolve().parents[1]
Z = 1.959963984540054
BOOT = 10000
DRAWS = 200000  # random sign vectors, above 20 initial states


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def sign_flip_p(t: np.ndarray, rng) -> float:
    """Two-sided sign-flip p of integer per-state totals t: P(|sum of +-t_i| >= |sum of t_i|). Exact over all 2^n sign
    vectors up to 20 states; above that from random ones, where the observed vector counts as one of them, so p is
    never 0 (Phipson & Smyth 2010)."""
    n, obs = len(t), abs(int(t.sum()))
    if n <= 20:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        return float(np.mean(np.abs(signs @ t) >= obs))
    signs = rng.choice([-1, 1], size=(DRAWS, n))
    return float((np.sum(np.abs(signs @ t) >= obs) + 1) / (DRAWS + 1))


def compare(a: dict, b: dict, rng) -> dict:
    """a, b: {(init_state, repeat): success}. Effect = rate(b) - rate(a), over the pairs both have."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"pairs": 0}
    x = np.array([a[k] for k in keys], bool)
    y = np.array([b[k] for k in keys], bool)
    lost, gained = int((x & ~y).sum()), int((~x & y).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
    inits = sorted({k[0] for k in keys})
    by_init = {i: np.array([k[0] == i for k in keys]) for i in inits}
    diffs = (y.astype(float) - x.astype(float))
    sums = np.array([diffs[by_init[i]].sum() for i in inits])
    counts = np.array([by_init[i].sum() for i in inits])
    p_perm = sign_flip_p(sums.astype(np.int64), rng)
    draws = rng.integers(0, len(inits), size=(BOOT, len(inits)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return {"pairs": len(keys), "rate_a": float(x.mean()), "rate_b": float(y.mean()),
            "diff": float(diffs.mean()), "diff_ci95_cluster_bootstrap": np.percentile(boot, [2.5, 97.5]).tolist(),
            "lost": lost, "gained": gained, "p_mcnemar_exact": float(p), "p_perm_states": p_perm}


def trend(by: dict, levels: list, rng, scores=None, note="score = level rank") -> dict:
    """Ordered factors: does success fall (or rise) with a score of the level (default: its rank)? Each initial
    state gets T_i = sum over its seeds and levels of (centred score x success). With no trend, reversing the
    ordering is as likely as not, which flips T_i's sign, so p comes from sign-flips over initial states (exact up
    to 20), the same clustering-aware test as the pairwise comparisons. Scores are integers; they are centred
    exactly by working in units of 1/len(levels)."""
    keys = sorted(set.intersection(*(set(by[lv]) for lv in levels)))
    s = np.array(scores if scores is not None else range(len(levels)), np.int64)
    c = len(levels) * s - s.sum()  # n x (centred score), an integer
    inits = sorted({k[0] for k in keys})
    t2 = np.array([sum(int(c[j]) * by[lv][k] for k in keys if k[0] == i for j, lv in enumerate(levels)) for i in inits],
                  np.int64)
    p = sign_flip_p(t2, rng)
    return {"levels": [float(lv) for lv in levels], "scores": s.tolist(), "initial_states": len(inits),
            "blocks": len(keys), "statistic": float(t2.sum()) / len(levels),
            "states_falling": int((t2 < 0).sum()), "states_rising": int((t2 > 0).sum()), "p_perm_states": p,
            "note": note}


def analyse(run_id: str, results: Path) -> dict:
    rng = np.random.default_rng(0)
    eps = [json.loads(l) for l in (results / run_id / "episodes.jsonl").read_text().splitlines() if l.strip()]
    factor = FACTORS[eps[0]["factor"]]
    out: dict = {"run_id": run_id, "factor": factor.name, "episodes": len(eps)}
    by = {}
    for e in eps:
        by.setdefault(e["level"], {})[(e["init_state"], e["seed"])] = bool(e["success"])
    levels = sorted(by)
    if factor.stock not in by:
        raise SystemExit(f"{run_id} has no episodes at the stock level ({factor.label(factor.stock)}), which every "
                         "comparison here is against; scripts/summarize.py gives its rates")
    out["levels"] = [{"level": lv, "label": factor.label(lv), "n": len(by[lv]), "successes": sum(by[lv].values()),
                      "rate": sum(by[lv].values()) / len(by[lv]), "ci95": wilson(sum(by[lv].values()), len(by[lv]))}
                     for lv in levels]
    # how much of the variance is the start: per initial state success rate at stock
    st = by[factor.stock]
    inits = sorted({k[0] for k in st})
    out["stock_rate_by_init"] = {i: float(np.mean([v for k, v in st.items() if k[0] == i])) for i in inits}
    tables = {"vs_stock": [(factor.stock, lv) for lv in levels if lv != factor.stock]}
    if factor.name in ("lighting", "camera") and len(levels) > 2:
        if factor.stock not in (levels[0], levels[-1]) and min(levels) >= 0:  # else vs_stock already has this pair
            tables["lowest_vs_highest"] = [(levels[0], levels[-1])]
        if factor.name == "camera" and min(levels) < 0:
            # Confirmation run (both directions), analysis fixed before it ran (PLAN.md): the primary test is the
            # trend of success over |angle|, both directions together; each direction's own trend is secondary.
            mags = sorted({abs(lv) for lv in levels})
            out["trend"] = trend(by, levels, rng, [mags.index(abs(lv)) for lv in levels],
                                 "primary, fixed in advance: score = rank of |angle|, both directions")
            out["trend_by_direction"] = {
                name: trend(by, lvs, rng, note=f"secondary: {name} only, score = rank")
                for name, lvs in (("positive", [lv for lv in levels if lv >= 0]),
                                  ("negative", sorted([lv for lv in levels if lv <= 0], key=abs)))}
            dirs = list(out["trend_by_direction"].values())  # Holm within this table, as pre-registered
            for t, p in zip(dirs, holm([t["p_perm_states"] for t in dirs])):
                t["p_holm"] = p
            tables["mirror"] = [(-lv, lv) for lv in levels if lv > 0 and -lv in by]
        else:
            out["trend"] = trend(by, levels, rng, note="score = level rank; this test was added after the camera "
                                 "run's results were seen")
    if factor.name == "colour":
        tables["said_vs_unsaid"] = [(c, c + WORDED) for c in sorted(COLOURS) if c in by and c + WORDED in by]
    for name, pairs in tables.items():
        rows = [{"a": factor.label(a), "b": factor.label(b)} | compare(by[a], by[b], rng) for a, b in pairs]
        for r, p in zip(rows, holm([r["p_perm_states"] for r in rows])):
            r["p_holm"] = p
        out[name] = rows
    if factor.name == "colour":
        def pool(lvs):  # every colour's pairs, keyed by colour too
            return {(i, (r, lv % WORDED)): v for lv in lvs for (i, r), v in by[lv].items()}
        unsaid = [c for c in sorted(COLOURS) if c in by]
        said = [c + WORDED for c in unsaid if c + WORDED in by]
        stock4 = {(i, (r, c)): by[factor.stock][(i, r)] for c in unsaid for (i, r) in by[factor.stock]}
        out["pooled"] = {
            "stock_vs_unsaid": compare(stock4, pool(unsaid), rng),
            "stock_vs_said": compare(stock4, pool(said), rng),
            "unsaid_vs_said": compare(pool(unsaid), pool(said), rng),
        }
    (results / run_id / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def pct(x):
    return f"{100 * x:.0f}%"


def show(out: dict) -> None:
    print(f"\n## {out['run_id']} ({out['episodes']} episodes)\n")
    print("| level | succeeded | rate | 95% Wilson |\n| --- | --: | --: | --: |")
    for L in out["levels"]:
        print(f"| {L['label']} | {L['successes']}/{L['n']} | {pct(L['rate'])} | {pct(L['ci95'][0])}–{pct(L['ci95'][1])} |")
    for name in ("vs_stock", "lowest_vs_highest", "said_vs_unsaid", "mirror"):
        if name not in out:
            continue
        print(f"\n{name}:\n\n| comparison | pairs | difference (95% cluster CI) | lost / gained | McNemar p | state-permutation p | Holm p |"
              "\n| --- | --: | --: | --: | --: | --: | --: |")
        for r in out[name]:
            lo, hi = r["diff_ci95_cluster_bootstrap"]
            print(f"| {r['a']} → {r['b']} | {r['pairs']} | {100 * r['diff']:+.0f} pts ({100 * lo:+.0f} to {100 * hi:+.0f}) "
                  f"| {r['lost']} / {r['gained']} | {r['p_mcnemar_exact']:.3g} | {r['p_perm_states']:.3g} | {r['p_holm']:.3g} |")
    for k, r in out.get("pooled", {}).items():
        if not r["pairs"]:
            continue
        lo, hi = r["diff_ci95_cluster_bootstrap"]
        print(f"pooled {k}: {pct(r['rate_a'])} → {pct(r['rate_b'])}, {100 * r['diff']:+.1f} pts ({100 * lo:+.1f} to {100 * hi:+.1f}), "
              f"lost {r['lost']} gained {r['gained']}, state-permutation p {r['p_perm_states']:.3g}")
    if "trend" in out:
        tr = out["trend"]
        print(f"trend over levels ({tr['initial_states']} initial states: {tr['states_falling']} falling, "
              f"{tr['states_rising']} rising): state-permutation p {tr['p_perm_states']:.3g}")
        for k, tr in out.get("trend_by_direction", {}).items():
            print(f"  {k}: {tr['states_falling']} falling, {tr['states_rising']} rising, p {tr['p_perm_states']:.3g}")
    print("stock rate by initial state:", {k: round(v, 2) for k, v in out["stock_rate_by_init"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    a = ap.parse_args()
    for rid in a.run_ids:
        show(analyse(rid, a.results_dir))
