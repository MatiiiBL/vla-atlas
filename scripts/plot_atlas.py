"""Plot a sweep's success rate per level, with 95% Wilson intervals and the counts.

  python scripts/plot_atlas.py RUN_ID [--results-dir results]   # reads <results-dir>/RUN_ID/summary.json

Writes results/RUN_ID/rate.png and rate-dark.png (for the README's <picture>).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from summarize import checkpoint_name, per_level  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4",
              "axis": "#b5b5b5", "series": "#257de0"},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2c2c2c",
             "axis": "#555555", "series": "#338ced"},
}


def plot(summary: dict, theme: str, path: Path) -> None:
    t = THEMES[theme]
    levels = summary["levels"]
    xs = range(len(levels))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for v in (0.25, 0.5, 0.75, 1.0):
        ax.axhline(v, color=t["grid"], lw=0.8, zorder=0)
    ax.axhline(0, color=t["axis"], lw=0.8, zorder=0)
    for x, lv in zip(xs, levels):
        lo, hi = lv["ci95"]
        ax.plot([x, x], [lo, hi], color=t["series"], lw=2, solid_capstyle="round", zorder=2)
        ax.plot([x - 0.08, x + 0.08], [lo, lo], color=t["series"], lw=2, zorder=2)
        ax.plot([x - 0.08, x + 0.08], [hi, hi], color=t["series"], lw=2, zorder=2)
        if not lv["n"]:  # a run stopped before this level: there is no rate to draw
            ax.annotate("no episodes", (x, 0.5), xytext=(6, -3), textcoords="offset points", color=t["muted"], fontsize=8.5)
            continue
        ax.scatter([x], [lv["rate"]], s=60, color=t["series"], edgecolors=t["surface"], linewidths=2, zorder=3)
        ax.annotate(f"{lv['successes']}/{lv['n']}", (x, lv["rate"]), xytext=(9, -3), textcoords="offset points",
                    color=t["text"], fontsize=8.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([lv["label"].replace(", ", ",\n") + ("\n(stock)" if lv["stock"] else "") for lv in levels],
                       color=t["muted"], fontsize=8.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], color=t["muted"], fontsize=8.5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(-0.5, len(levels) - 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel(summary.get("axis_label", summary["factor"]), color=t["muted"], fontsize=8.5)
    cfg = summary["config"]
    per = per_level([lv["n"] for lv in levels])
    if cfg.get("repeats", 1) > 1 and all(lv["n"] == len(cfg["init_states"]) * cfg["repeats"] for lv in levels):
        per += f" ({len(cfg['init_states'])} initial states x {cfg['repeats']} seeds)"
    ckpt = checkpoint_name(cfg)
    policy = "SmolVLA-LIBERO" if ckpt == "smolvla_libero" else f"SmolVLA ({ckpt})"
    ax.set_title(f"{policy} success rate by {summary['factor']}\n{per}, 95% Wilson intervals",
                 color=t["text"], fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    a = ap.parse_args()
    out = a.results_dir / a.run_id
    summary = json.loads((out / "summary.json").read_text())
    plot(summary, "light", out / "rate.png")
    plot(summary, "dark", out / "rate-dark.png")
    print("wrote", out / "rate.png", out / "rate-dark.png")


if __name__ == "__main__":
    main()
