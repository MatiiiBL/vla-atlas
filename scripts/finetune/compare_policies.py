"""Stock vs fine-tuned SmolVLA on the camera sweep: the analysis fixed in PLAN.md before the evaluation ran.

  python scripts/finetune/compare_policies.py [--arms render [image ...]] [--runs-dir DIR] [--out DIR]

Reads the eval runs written by scripts/finetune/overnight.sh (STAGE=eval): camft-<arm>-a and camft-<arm>-b
(layouts 20-29 and 30-39) under ~/vla-atlas-data/runs, with arm "stock" the unmodified checkpoint. Every arm
runs the same (initial state, seed, angle) cells, so arms are compared cell by cell, clustered by initial
state, with the tests in scripts/analyse.py (sign-flip permutation over initial states, cluster bootstrap
intervals, Holm within a table). Writes OUT/comparison.json and OUT/episodes-<arm>.jsonl, prints Markdown.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import atlas.paths as P  # noqa: E402
from analyse import compare, holm, sign_flip_p, trend, wilson  # noqa: E402

ROTATED = (-30.0, -20.0, -10.0, 10.0, 20.0, 30.0)


def load_arm(runs: Path, arm: str) -> list[dict]:
    eps = []
    for half in ("a", "b"):
        f = runs / f"camft-{arm}-{half}" / "episodes.jsonl"
        if f.exists():
            eps += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return eps


def cells(eps: list[dict]) -> dict[float, dict]:
    """level -> {(init_state, seed): success}"""
    by: dict[float, dict] = {}
    for e in eps:
        by.setdefault(float(e["level"]), {})[(e["init_state"], e["seed"])] = bool(e["success"])
    return by


def pooled(by: dict, levels) -> dict:
    """{(init_state, (seed, level)): success} over the given levels: one cell per angle, clustered by state."""
    return {(i, (s, lv)): v for lv in levels if lv in by for (i, s), v in by[lv].items()}


def slope_difference(a: dict, b: dict, levels: list[float], rng) -> dict:
    """Does the fall of success with |angle| differ between arms? Per initial state, T_i = sum over seeds and
    levels of (centred |angle| rank) x (success_b - success_a); sign-flip permutation over states (two-sided).
    Positive: b falls less steeply than a (b is flatter, or rises)."""
    mags = sorted({abs(lv) for lv in levels})
    s = np.array([mags.index(abs(lv)) for lv in levels], np.int64)
    c = len(levels) * s - s.sum()
    keys = sorted(set.intersection(*(set(a[lv]) & set(b[lv]) for lv in levels)))
    inits = sorted({k[0] for k in keys})
    t = np.array([sum(int(c[j]) * (int(b[lv][k]) - int(a[lv][k])) for k in keys if k[0] == i
                      for j, lv in enumerate(levels)) for i in inits], np.int64)
    p = sign_flip_p(t, rng)
    return {"initial_states": len(inits), "statistic": float(t.sum()) / len(levels),
            "states_b_steeper": int((t < 0).sum()), "states_b_flatter": int((t > 0).sum()), "p_perm_states": p,
            "note": "positive statistic: success_b - success_a grows with |angle| (b more robust)"}


def table(rows: list[dict]) -> list[dict]:
    for r, p in zip(rows, holm([r.get("p_perm_states", 1.0) for r in rows])):
        r["p_holm"] = p
    return rows


def analyse(runs: Path, arms: list[str]) -> dict:
    if "stock" in arms:
        raise SystemExit('"stock" is the unmodified checkpoint here, so it cannot also name a fine-tuned arm: give the '
                         "stock-view control its own name (its training folder and its camft-<arm>-a/-b runs)")
    rng = np.random.default_rng(0)
    data = {arm: load_arm(runs, arm) for arm in ["stock", *arms]}
    by = {arm: cells(eps) for arm, eps in data.items()}
    out: dict = {"runs_dir": str(runs), "arms": {}}
    for arm, b in by.items():
        out["arms"][arm] = {
            "episodes": len(data[arm]),
            "levels": [{"level": lv, "n": len(b[lv]), "successes": sum(b[lv].values()),
                        "rate": sum(b[lv].values()) / len(b[lv]), "ci95": wilson(sum(b[lv].values()), len(b[lv]))}
                       for lv in sorted(b)],
        }
    st = by["stock"]
    levels = sorted(st)
    for arm in arms:
        ft = by[arm]
        res: dict = {}
        # Primary (PLAN.md): pooled over the six rotated angles, fine-tuned vs stock, two-sided, alpha 0.05.
        res["primary_rotated_pooled"] = compare(pooled(st, ROTATED), pooled(ft, ROTATED), rng)
        # Secondary, Holm within the table: every angle, fine-tuned vs stock.
        res["by_angle"] = table([{"level": lv} | compare(st[lv], ft[lv], rng) for lv in levels if lv in ft])
        # Secondary: does the fine-tuned policy still fall with |angle| (the camera2 trend test), and is its
        # fall flatter than the stock checkpoint's?
        both = [lv for lv in levels if lv in ft]
        if not both:  # this arm (or the stock checkpoint) has no episodes yet
            res["verdict_primary"] = "not evaluated"
            out[arm] = res
            continue
        mags = sorted({abs(lv) for lv in both})
        res["trend_finetuned"] = trend(ft, both, rng, [mags.index(abs(lv)) for lv in both],
                                       "score = rank of |angle|, both directions")
        res["trend_stock"] = trend(st, both, rng, [mags.index(abs(lv)) for lv in both],
                                   "score = rank of |angle|, both directions")
        table([res["trend_finetuned"], res["trend_stock"]])  # Holm across the two policies (PLAN.md)
        res["slope_difference"] = slope_difference(st, ft, both, rng)
        p = res["primary_rotated_pooled"]
        res["verdict_primary"] = (
            "not evaluated" if not p.get("pairs") else
            "fine-tuned better at rotated views (p < 0.05)" if p["p_perm_states"] < 0.05 and p["diff"] > 0 else
            "fine-tuned worse at rotated views (p < 0.05)" if p["p_perm_states"] < 0.05 else
            "no significant difference at rotated views")
        z = res["by_angle"][[r["level"] for r in res["by_angle"]].index(0.0)] if 0.0 in ft else None
        if z and z.get("pairs"):
            res["stock_view_cost"] = {"diff": z["diff"], "ci95": z["diff_ci95_cluster_bootstrap"],
                                      "no_cost_claim": bool(z["diff_ci95_cluster_bootstrap"][0] > -0.15),
                                      "rule": "claim 'no cost at 0 degrees' only if the CI's lower end is above -15 pts"}
        out[arm] = res
    # Secondary, when the other arms ran: augmentation vs its controls, pooled rotated angles, Holm across them.
    if "render" in arms:
        rows = [{"a": other, "b": "render"} | compare(pooled(by[other], ROTATED), pooled(by["render"], ROTATED), rng)
                for other in arms if other != "render"]
        if rows:
            out["render_vs_other_arms"] = table(rows)
    return out


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def show(out: dict) -> None:
    arms = list(out["arms"])
    lv_all = sorted({L["level"] for a in arms for L in out["arms"][a]["levels"]})
    print("| angle | " + " | ".join(arms) + " |\n| --: |" + " --: |" * len(arms))
    for lv in lv_all:
        row = []
        for a in arms:
            L = next((x for x in out["arms"][a]["levels"] if x["level"] == lv), None)
            row.append(f"{L['successes']}/{L['n']} {pct(L['rate'])} ({pct(L['ci95'][0])}–{pct(L['ci95'][1])})"
                       if L else "–")
        print(f"| {lv:+g}° | " + " | ".join(row) + " |")
    for a in arms[1:]:
        r = out[a]
        p = r["primary_rotated_pooled"]
        if not p.get("pairs"):
            print(f"\n{a}: no paired cells yet")
            continue
        lo, hi = p["diff_ci95_cluster_bootstrap"]
        print(f"\n**{a} vs stock, rotated views pooled (primary):** {pct(p['rate_a'])} → {pct(p['rate_b'])}, "
              f"{100 * p['diff']:+.0f} pts ({100 * lo:+.0f} to {100 * hi:+.0f}), {p['pairs']} cells, "
              f"state-permutation p {p['p_perm_states']:.3g}: {r['verdict_primary']}")
        print("\n| angle | pairs | difference (95% cluster CI) | lost / gained | permutation p | Holm p |"
              "\n| --: | --: | --: | --: | --: | --: |")
        for x in r["by_angle"]:
            if x.get("pairs"):
                lo, hi = x["diff_ci95_cluster_bootstrap"]
                print(f"| {x['level']:+g}° | {x['pairs']} | {100 * x['diff']:+.0f} ({100 * lo:+.0f} to {100 * hi:+.0f}) "
                      f"| {x['lost']} / {x['gained']} | {x['p_perm_states']:.3g} | {x['p_holm']:.3g} |")
        for k in ("trend_stock", "trend_finetuned"):
            t = r[k]
            print(f"{k}: {t['states_falling']} states falling, {t['states_rising']} rising, "
                  f"p {t['p_perm_states']:.3g}, Holm {t['p_holm']:.3g}")
        sd = r["slope_difference"]
        print(f"slope difference: {sd['states_b_flatter']} states flatter, {sd['states_b_steeper']} steeper, "
              f"p {sd['p_perm_states']:.3g}")
        if "stock_view_cost" in r:
            c = r["stock_view_cost"]
            print(f"0°: {100 * c['diff']:+.0f} pts ({100 * c['ci95'][0]:+.0f} to {100 * c['ci95'][1]:+.0f}); "
                  f"no-cost claim allowed: {c['no_cost_claim']}")
    for x in out.get("render_vs_other_arms", []):
        if not x.get("pairs"):
            continue
        print(f"render vs {x['a']} (rotated, pooled): {100 * x['diff']:+.0f} pts, p {x['p_perm_states']:.3g}, "
              f"Holm {x['p_holm']:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["render"])
    ap.add_argument("--runs-dir", type=Path, default=P.DATA / "runs")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "finetune")
    a = ap.parse_args()
    out = analyse(a.runs_dir, a.arms)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm in ["stock", *a.arms]:
        eps = load_arm(a.runs_dir, arm)
        if eps:
            (a.out / f"episodes-{arm}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    show(out)
