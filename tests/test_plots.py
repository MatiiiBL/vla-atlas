"""scripts/plot_atlas.py and plot_cells.py: what the figures say, on synthetic summaries. Needs matplotlib.

  PYTHONPATH=.:scripts python -m pytest tests/test_plots.py -q
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib.pyplot as plt  # noqa: E402

import plot_atlas  # noqa: E402
import plot_cells  # noqa: E402


def summary(ns, policy="/data/models/smolvla_libero"):
    """One initial state, 2 seeds planned; ns: episodes recorded per level (a run cut short has fewer)."""
    levels = [{"level": float(i), "label": f"{i}°", "stock": i == 0, "n": n, "successes": n, "rate": 1.0 if n else None,
               "ci95": [0.3, 1.0] if n else [0.0, 1.0]} for i, n in enumerate(ns)]
    return {"levels": levels, "factor": "camera", "axis_label": "camera",
            "cells": [{"init_state": 0, **{k: lv[k] for k in ("level", "n", "successes", "rate", "ci95")}} for lv in levels],
            "config": {"init_states": [0], "repeats": 2, "policy_path": policy, "levels": [lv["level"] for lv in levels]}}


@pytest.fixture
def drawn(monkeypatch, tmp_path):
    """Draw, keep the axes open, and return its title, text labels and dots."""
    monkeypatch.setattr(plt, "close", lambda fig: None)

    def draw(module, s):
        module.plot(s, "light", tmp_path / "a.png")
        assert (tmp_path / "a.png").stat().st_size > 0
        ax = plt.gcf().axes[0]
        dots = [tuple(xy) for c in ax.collections for xy in c.get_offsets().tolist()]
        return ax.get_title(loc="left"), [t.get_text() for t in ax.texts], dots
    yield draw
    monkeypatch.undo()
    plt.close("all")


def test_rate_plot_of_a_complete_run(drawn):
    title, texts, dots = drawn(plot_atlas, summary([2, 2]))
    assert title == ("SmolVLA-LIBERO success rate by camera\n2 episodes per level (1 initial states x 2 seeds), "
                     "95% Wilson intervals")
    assert texts == ["2/2", "2/2"] and dots == [(0.0, 1.0), (1.0, 1.0)]


def test_rate_plot_of_a_run_cut_short(drawn):
    """A level with no episodes has no rate: no dot, and no crash. The title gives the counts there are."""
    title, texts, dots = drawn(plot_atlas, summary([2, 1, 0]))
    assert dots == [(0.0, 1.0), (1.0, 1.0)] and texts == ["2/2", "1/1", "no episodes"]
    assert "0–2 episodes per level" in title and "seeds" not in title


def test_rate_plot_names_a_fine_tuned_policy(drawn):
    title, _, _ = drawn(plot_atlas, summary([2, 2], policy="/data/finetune/runs/render/policy"))
    assert title.startswith("SmolVLA (fine-tuned: render) success rate by camera")


@pytest.mark.parametrize("ns, says", [([2, 2], "(2 seeds each)"), ([1, 1], "(1 seed each)"), ([2, 1], "(1–2 seeds each)")])
def test_cell_plot_counts_its_seeds(drawn, ns, says):
    assert says in drawn(plot_cells, summary(ns))[0]
