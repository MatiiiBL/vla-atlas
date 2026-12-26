"""Plot every (initial state, level) cell of a sweep: its success count over its seeds and 95% interval.

  python scripts/plot_cells.py RUN_ID [--results-dir results]   # reads <results-dir>/RUN_ID/summary.json

Writes cells.png and cells-dark.png next to it. Colour is the cell's success rate on one sequential
blue ramp (light = low on the light theme, dark = low on the dark theme); the text gives the count and
the interval, so nothing is read from colour alone.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from summarize import per_level  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # steps 100..700
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "ramp": BLUE},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "ramp": BLUE[::-1]},
}


def luminance(rgb) -> float:
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def plot(summary: dict, theme: str, path: Path) -> None:
    t = THEMES[theme]
    cmap = LinearSegmentedColormap.from_list("rate", t["ramp"])
    levels = summary["levels"]
    inits = sorted({c["init_state"] for c in summary["cells"]})
    cells = {(c["init_state"], c["level"]): c for c in summary["cells"]}
    fig, ax = plt.subplots(figsize=(6.4, 1.1 + 0.62 * len(inits)), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    gap = 0.03  # surface gap between cells
    for r, init in enumerate(inits):
        for col, lv in enumerate(levels):
            c = cells.get((init, lv["level"]))
            if not c or not c["n"]:
                continue
            fill = cmap(c["rate"])
            ax.add_patch(Rectangle((col + gap, r + gap), 1 - 2 * gap, 1 - 2 * gap, color=fill, lw=0))
            ink = "#191919" if luminance(to_rgb(fill)) > 0.28 else "#ffffff"
            lo, hi = c["ci95"]
            ax.text(col + 0.5, r + 0.42, f"{c['successes']}/{c['n']}", ha="center", va="center", color=ink,
                    fontsize=9, fontweight="bold")
            ax.text(col + 0.5, r + 0.74, f"{lo * 100:.0f}–{hi * 100:.0f}%", ha="center", va="center", color=ink,
                    fontsize=6.5)
    ax.set_xlim(0, len(levels))
    ax.set_ylim(len(inits), 0)
    ax.set_xticks(np.arange(len(levels)) + 0.5)
    ax.set_xticklabels([lv["label"] + (" (stock)" if lv["stock"] else "") for lv in levels], color=t["muted"],
                       fontsize=8)
    ax.set_yticks(np.arange(len(inits)) + 0.5)
    ax.set_yticklabels([f"initial state {i}" for i in inits], color=t["muted"], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(summary.get("axis_label", summary["factor"]), color=t["muted"], fontsize=8)
    counts = [c["n"] for c in summary["cells"]]
    ax.set_title(f"Successes per cell ({per_level(counts, 'seed' if set(counts) == {1} else 'seeds')} each) and 95% Wilson interval", color=t["text"], fontsize=9,
                 loc="left")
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
    plot(summary, "light", out / "cells.png")
    plot(summary, "dark", out / "cells-dark.png")
    print("wrote", out / "cells.png", out / "cells-dark.png")


if __name__ == "__main__":
    main()
