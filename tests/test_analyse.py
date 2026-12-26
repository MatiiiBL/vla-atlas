"""The paired statistics of scripts/analyse.py and the pre-registered stock vs fine-tuned comparison of
scripts/finetune/compare_policies.py, checked against independent reference computations (scipy's Wilson
interval, brute-force sign-flip enumeration in exact arithmetic, textbook Holm examples) and against the
analysis intent written down in README.md ("How the larger runs are analysed") and PLAN.md.

Light: numpy, scipy and pyyaml only (no torch, no simulator).

  PYTHONPATH=.:scripts python -m pytest tests/test_analyse.py -q
"""
import itertools
import json
import math
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts", REPO / "scripts" / "finetune"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyse as A  # noqa: E402
import compare_policies as C  # noqa: E402

CAMERA2_LEVELS = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]


# --- independent references ---------------------------------------------------------------------------------
def ref_signflip_p(values) -> float:
    """Exact two-sided sign-flip p over clusters, by enumerating every sign vector in exact arithmetic."""
    vals = [Fraction(v) for v in values]
    obs = abs(sum(vals))
    hits = sum(abs(sum(s * v for s, v in zip(signs, vals))) >= obs
               for signs in itertools.product((1, -1), repeat=len(vals)))
    return hits / 2 ** len(vals)


def ref_mcnemar(lost: int, gained: int) -> float:
    """Exact McNemar: two-sided binomial test of the discordant pairs at p = 1/2."""
    n = lost + gained
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n)


def ref_holm(ps):
    """Holm step-down, straight from the definition: adj_(r) = min(1, max_{q <= r} (m - q) p_(q))."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    for r, i in enumerate(order):
        out[i] = min(1.0, max((m - q) * ps[order[q]] for q in range(r + 1)))
    return out


def ref_trend(by: dict, levels: list, scores: list):
    """Per-state T_i = sum over complete blocks and levels of (score - mean score) x success, exactly."""
    mean = Fraction(sum(scores), len(scores))
    keys = set.intersection(*(set(by[lv]) for lv in levels))
    inits = sorted({k[0] for k in keys})
    t = [sum((Fraction(s) - mean) * int(by[lv][k]) for k in keys if k[0] == i for lv, s in zip(levels, scores))
         for i in inits]
    return t, ref_signflip_p(t)


def by_state(table: dict) -> dict:
    """{init: [success per repeat]} -> {(init, seed): success}, seeds numbered as the sweep does."""
    return {(i, 1000 + i + 1000 * r): bool(v) for i, row in table.items() for r, v in enumerate(row)}


# --- Wilson -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k,n", [(0, 1), (1, 1), (0, 4), (3, 4), (0, 10), (6, 10), (10, 10), (1, 40), (28, 40),
                                 (42, 60), (59, 60), (500, 1000)])
def test_wilson_matches_scipy(k, n):
    ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    lo, hi = A.wilson(k, n)
    assert (lo, hi) == pytest.approx((ref.low, ref.high), abs=1e-12)
    assert 0.0 <= lo <= k / n + 1e-12 and k / n - 1e-12 <= hi <= 1.0


@pytest.mark.parametrize("n", [1, 4, 20, 60])
def test_wilson_all_or_nothing_has_its_closed_form(n):
    z2 = A.Z ** 2
    assert A.wilson(0, n) == pytest.approx([0.0, z2 / (n + z2)], abs=1e-12)
    assert A.wilson(n, n) == pytest.approx([n / (n + z2), 1.0], abs=1e-12)


def test_wilson_with_no_episodes_is_uninformative():
    assert A.wilson(0, 0) == [0.0, 1.0]


@pytest.mark.parametrize("k,n,quoted", [(6, 10, "31–83%"), (42, 60, "57–80%"), (29, 60, "36–61%"),
                                        (46, 60, "65–86%")])
def test_wilson_reproduces_intervals_quoted_in_readme(k, n, quoted):
    lo, hi = A.wilson(k, n)
    assert f"{A.pct(lo)[:-1]}–{A.pct(hi)}" == quoted


# --- Holm ---------------------------------------------------------------------------------------------------
def test_holm_textbook_example():
    # sorted: 0.005 x 4 = 0.02, 0.01 x 3 = 0.03, 0.03 x 2 = 0.06, 0.04 x 1 = 0.04 -> raised to 0.06 (monotone)
    assert A.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_ties_share_an_adjustment():
    assert A.holm([0.5, 0.2, 0.9]) == pytest.approx([1.0, 0.6, 1.0])
    assert A.holm([0.01, 0.01, 0.04]) == pytest.approx([0.03, 0.03, 0.04])
    assert A.holm([0.3]) == pytest.approx([0.3])
    assert A.holm([]) == []


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_the_definition_on_random_families(seed):
    rng = np.random.default_rng(seed)
    ps = np.round(rng.uniform(0, 0.3, size=rng.integers(2, 10)), 2).tolist()  # rounding makes ties
    adj = A.holm(ps)
    assert adj == pytest.approx(ref_holm(ps))
    assert all(x >= p for x, p in zip(adj, ps))
    order = np.argsort(ps, kind="stable")
    assert all(np.diff(np.array(adj)[order]) >= 0)  # never reverses the order of the raw p-values


# --- compare: McNemar, permutation over states, cluster bootstrap --------------------------------------------
def test_compare_counts_only_shared_pairs_and_orients_b_minus_a():
    a = by_state({0: [1, 1], 1: [1, 0], 2: [0, 0], 3: [0, 1]})
    b = by_state({0: [0, 1], 1: [1, 1], 2: [1, 1], 3: [0, 1]})
    a[(9, 9999)] = True  # a pair only one side has is ignored
    r = A.compare(a, b, np.random.default_rng(0))
    assert r["pairs"] == 8
    assert (r["rate_a"], r["rate_b"], r["diff"]) == pytest.approx((0.5, 0.75, 0.25))
    assert (r["lost"], r["gained"]) == (1, 3)  # lost: a succeeded, b failed
    assert r["p_mcnemar_exact"] == pytest.approx(ref_mcnemar(1, 3))
    assert r["p_perm_states"] == pytest.approx(ref_signflip_p([-1, 1, 2, 0]))
    lo, hi = r["diff_ci95_cluster_bootstrap"]
    assert lo <= r["diff"] <= hi


@pytest.mark.parametrize("seed", range(6))
def test_compare_matches_brute_force_on_random_tables(seed):
    rng = np.random.default_rng(100 + seed)
    states, reps = int(rng.integers(1, 9)), int(rng.integers(1, 4))
    ta = {i: rng.integers(0, 2, reps).tolist() for i in range(states)}
    tb = {i: rng.integers(0, 2, reps).tolist() for i in range(states)}
    r = A.compare(by_state(ta), by_state(tb), np.random.default_rng(0))
    lost = sum(x and not y for i in ta for x, y in zip(ta[i], tb[i]))
    gained = sum(y and not x for i in ta for x, y in zip(ta[i], tb[i]))
    assert (r["lost"], r["gained"]) == (lost, gained)
    assert r["diff"] == pytest.approx((sum(map(sum, tb.values())) - sum(map(sum, ta.values()))) / (states * reps))
    assert r["p_mcnemar_exact"] == pytest.approx(ref_mcnemar(lost, gained))
    assert r["p_perm_states"] == pytest.approx(ref_signflip_p([sum(tb[i]) - sum(ta[i]) for i in ta]))


def test_permutation_respects_clustering_where_mcnemar_does_not():
    # README: seeds of one initial state are not independent. Ten gained pairs that all come from one start
    # are strong evidence to McNemar (pairs as independent) and none to the state-level permutation test.
    a = by_state({0: [0] * 10, 1: [1] * 10, 2: [0] * 10, 3: [1] * 10, 4: [0] * 10})
    b = by_state({0: [1] * 10, 1: [1] * 10, 2: [0] * 10, 3: [1] * 10, 4: [0] * 10})
    r = A.compare(a, b, np.random.default_rng(0))
    assert (r["lost"], r["gained"]) == (0, 10)
    assert r["p_mcnemar_exact"] == pytest.approx(2 / 2 ** 10)
    assert r["p_perm_states"] == 1.0


@pytest.mark.parametrize("states", [4, 5, 6])
def test_permutation_floor_is_two_over_two_to_the_states(states):
    # README: "With 4 initial states, the permutation test cannot go below p = 0.125"
    r = A.compare(by_state({i: [0, 1] for i in range(states)}), by_state({i: [1, 1] for i in range(states)}),
                  np.random.default_rng(0))
    assert r["p_perm_states"] == pytest.approx(2 / 2 ** states)


def test_compare_equal_discordance_and_no_overlap():
    r = A.compare(by_state({0: [1, 0], 1: [0, 1]}), by_state({0: [0, 1], 1: [1, 0]}), np.random.default_rng(0))
    assert (r["lost"], r["gained"], r["diff"]) == (2, 2, 0.0)
    assert r["p_mcnemar_exact"] == 1.0 and r["p_perm_states"] == 1.0
    assert r["diff_ci95_cluster_bootstrap"] == [0.0, 0.0]
    assert A.compare({(0, 1): True}, {(1, 1): True}, np.random.default_rng(0)) == {"pairs": 0}


def test_identical_levels_give_p_one():
    t = by_state({i: [i % 2, 1, 0] for i in range(5)})
    r = A.compare(t, dict(t), np.random.default_rng(0))
    assert (r["lost"], r["gained"], r["diff"], r["p_mcnemar_exact"], r["p_perm_states"]) == (0, 0, 0.0, 1.0, 1.0)


def test_cluster_bootstrap_resamples_states_and_weights_by_pairs():
    # One start: nothing to resample, the interval is the point.
    r = A.compare(by_state({0: [0, 0, 1]}), by_state({0: [1, 1, 1]}), np.random.default_rng(0))
    assert r["diff_ci95_cluster_bootstrap"] == pytest.approx([2 / 3, 2 / 3])
    # Two starts of unequal size: state 0 has 1 pair (+1), state 1 has 3 pairs (0). A resample of states is
    # {0,0} -> 2/2 = 1, {0,1} -> 1/4, {1,1} -> 0/6 = 0, each end with probability 1/4, so the 95% interval is
    # [0, 1] around the pooled difference 1/4 (a ratio over pairs, not a mean of state means).
    a = {(0, 1000): False, (1, 1001): True, (1, 2001): False, (1, 3001): True}
    b = {(0, 1000): True, (1, 1001): True, (1, 2001): False, (1, 3001): True}
    r = A.compare(a, b, np.random.default_rng(0))
    assert r["diff"] == pytest.approx(0.25)
    assert r["diff_ci95_cluster_bootstrap"] == pytest.approx([0.0, 1.0])


def test_compare_is_reproducible_with_the_same_seed():
    rng = np.random.default_rng(7)
    a = by_state({i: rng.integers(0, 2, 3).tolist() for i in range(6)})
    b = by_state({i: rng.integers(0, 2, 3).tolist() for i in range(6)})
    assert A.compare(a, b, np.random.default_rng(0)) == A.compare(a, b, np.random.default_rng(0))


def test_monte_carlo_branch_above_twenty_states_approximates_the_exact_p():
    # 21 states: 3 gain one pair, 18 unchanged. Exact p = P(|sum of 3 random signs| >= 3) = 2/8.
    a = by_state({i: [0] for i in range(21)})
    b = by_state({i: [int(i < 3)] for i in range(21)})
    r = A.compare(a, b, np.random.default_rng(0))
    assert r["p_perm_states"] == pytest.approx(0.25, abs=0.01)


# --- trend --------------------------------------------------------------------------------------------------
def test_trend_hand_computed():
    # 4 starts, 3 levels, rank scores 0,1,2 (centred x3: -3, 0, 3). Every start succeeds at the first level only:
    # T_i = -3 each, statistic = sum (score - mean) x success = 4 x (0 - 1) = -4; only the all-same sign vectors
    # reach |12|: p = 2/16.
    by = {lv: by_state({i: [lv == 0.15] for i in range(4)}) for lv in (0.15, 1.0, 1.6)}
    t = A.trend(by, [0.15, 1.0, 1.6], np.random.default_rng(0))
    assert t["statistic"] == pytest.approx(-4.0)
    assert (t["states_falling"], t["states_rising"], t["initial_states"], t["blocks"]) == (4, 0, 4, 4)
    assert t["p_perm_states"] == pytest.approx(0.125)
    assert t["scores"] == [0, 1, 2] and t["levels"] == [0.15, 1.0, 1.6]


@pytest.mark.parametrize("seed", range(4))
def test_trend_with_abs_angle_scores_matches_exact_reference(seed):
    # PLAN (camera2 primary): scores 0,1,2,3 for 0,10,20,30 degrees, both directions together. Their mean (12/7)
    # is not an integer; the reference centres it exactly with fractions.
    rng = np.random.default_rng(seed)
    scores = [3, 2, 1, 0, 1, 2, 3]
    by = {lv: by_state({i: rng.integers(0, 2, 2).tolist() for i in range(6)}) for lv in CAMERA2_LEVELS}
    t = A.trend(by, CAMERA2_LEVELS, np.random.default_rng(0), scores)
    ref_t, ref_p = ref_trend(by, CAMERA2_LEVELS, scores)
    assert t["statistic"] == pytest.approx(float(sum(ref_t)))
    assert t["p_perm_states"] == pytest.approx(ref_p)
    assert t["states_falling"] == sum(x < 0 for x in ref_t) and t["states_rising"] == sum(x > 0 for x in ref_t)


def test_trend_is_invariant_to_shifting_scores_and_antisymmetric_to_reversing_them():
    rng = np.random.default_rng(3)
    levels = [0.0, 10.0, 20.0, 30.0]
    by = {lv: by_state({i: rng.integers(0, 2, 2).tolist() for i in range(5)}) for lv in levels}
    base = A.trend(by, levels, np.random.default_rng(0))
    shifted = A.trend(by, levels, np.random.default_rng(0), [5, 6, 7, 8])
    rev = A.trend(by, levels, np.random.default_rng(0), [3, 2, 1, 0])
    assert shifted["statistic"] == base["statistic"] and shifted["p_perm_states"] == base["p_perm_states"]
    assert rev["statistic"] == -base["statistic"] and rev["p_perm_states"] == base["p_perm_states"]
    assert (rev["states_falling"], rev["states_rising"]) == (base["states_rising"], base["states_falling"])


def test_trend_flat_success_gives_no_evidence():
    # Starts differ a lot (some always fail), but none changes with the level.
    by = {lv: by_state({i: [i % 3 > 0, i % 2 > 0] for i in range(6)}) for lv in (0.0, 10.0, 20.0)}
    t = A.trend(by, [0.0, 10.0, 20.0], np.random.default_rng(0))
    assert (t["statistic"], t["p_perm_states"], t["states_falling"], t["states_rising"]) == (0.0, 1.0, 0, 0)


def test_trend_uses_only_blocks_complete_at_every_level():
    by = {lv: by_state({i: [lv == 0.0, 1] for i in range(4)}) for lv in (0.0, 10.0, 20.0)}
    del by[20.0][(3, 1003)]  # start 3, first seed, missing at one level: that block drops out everywhere
    t = A.trend(by, [0.0, 10.0, 20.0], np.random.default_rng(0))
    assert t["blocks"] == 7 and t["initial_states"] == 4
    ref_t, ref_p = ref_trend(by, [0.0, 10.0, 20.0], [0, 1, 2])
    assert t["statistic"] == pytest.approx(float(sum(ref_t))) and t["p_perm_states"] == pytest.approx(ref_p)


def test_trend_monte_carlo_branch_above_twenty_states():
    levels = [0.0, 10.0]
    by = {lv: by_state({i: [i < 3 and lv == 0.0] for i in range(21)}) for lv in levels}
    t = A.trend(by, levels, np.random.default_rng(0))
    assert t["p_perm_states"] == pytest.approx(0.25, abs=0.01)
    assert t["states_falling"] == 3


# --- analyse(): the tables of a sweep ------------------------------------------------------------------------
def write_run(results: Path, run_id: str, factor: str, levels, inits, repeats, outcome) -> None:
    d = results / run_id
    d.mkdir(parents=True)
    rows = [{"episode_id": f"{factor}-{lv:g}_init{i:02d}_r{r}", "factor": factor, "level": float(lv),
             "init_state": i, "repeat": r, "seed": 1000 + i + 1000 * r, "success": bool(outcome(i, r, lv))}
            for r in range(repeats) for i in inits for lv in levels]
    (d / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def camera2_like(tmp_path):
    # success falls with |angle| at a start-dependent threshold; the negative side is a little worse
    write_run(tmp_path, "cam", "camera", CAMERA2_LEVELS, range(6), 2,
              lambda i, r, lv: abs(lv) < 10 * (1 + (i + r) % 3) - (5 if lv < 0 else 0))
    return A.analyse("cam", tmp_path)


def test_analyse_camera_confirmation_tables_follow_the_plan(tmp_path):
    out = camera2_like(tmp_path)
    assert json.loads((tmp_path / "cam" / "analysis.json").read_text()) == json.loads(json.dumps(out))
    assert [L["label"] for L in out["levels"]] == ["-30°", "-20°", "-10°", "0°", "10°", "20°", "30°"]
    for L in out["levels"]:
        assert L["n"] == 12 and L["ci95"] == A.wilson(L["successes"], 12)
    # primary: |angle| rank scores, both directions together
    eps = [json.loads(x) for x in (tmp_path / "cam" / "episodes.jsonl").read_text().splitlines()]
    by = {lv: {(e["init_state"], e["seed"]): e["success"] for e in eps if e["level"] == lv} for lv in CAMERA2_LEVELS}
    assert out["trend"]["scores"] == [3, 2, 1, 0, 1, 2, 3] and out["trend"]["note"].startswith("primary")
    ref_t, ref_p = ref_trend(by, CAMERA2_LEVELS, [3, 2, 1, 0, 1, 2, 3])
    assert out["trend"]["p_perm_states"] == pytest.approx(ref_p) and out["trend"]["statistic"] < 0
    # secondary: each direction's own trend, ordered outwards from 0
    assert out["trend_by_direction"]["positive"]["levels"] == [0.0, 10.0, 20.0, 30.0]
    assert out["trend_by_direction"]["negative"]["levels"] == [0.0, -10.0, -20.0, -30.0]
    assert out["trend_by_direction"]["negative"]["scores"] == [0, 1, 2, 3]
    # secondary tables, Holm within each
    assert [(r["a"], r["b"]) for r in out["vs_stock"]] == [("0°", L) for L in ("-30°", "-20°", "-10°", "10°", "20°", "30°")]
    assert [(r["a"], r["b"]) for r in out["mirror"]] == [("-10°", "10°"), ("-20°", "20°"), ("-30°", "30°")]
    for table in ("vs_stock", "mirror"):
        assert [r["p_holm"] for r in out[table]] == pytest.approx(ref_holm([r["p_perm_states"] for r in out[table]]))
    assert "lowest_vs_highest" not in out  # dim/bright only makes sense on one side of the stock level
    assert out["stock_rate_by_init"] == {i: np.mean([by[0.0][k] for k in by[0.0] if k[0] == i]) for i in range(6)}


def test_analyse_direction_trends_are_holm_adjusted(tmp_path):
    out = camera2_like(tmp_path)
    rows = out["trend_by_direction"]
    ps = [rows[k]["p_perm_states"] for k in ("positive", "negative")]
    assert [rows[k]["p_holm"] for k in ("positive", "negative")] == pytest.approx(ref_holm(ps))


def test_analyse_lighting_adds_dim_vs_bright_and_a_post_hoc_trend(tmp_path):
    write_run(tmp_path, "light", "lighting", [0.15, 0.35, 1.0, 1.6], range(4), 2, lambda i, r, lv: lv < 1.2 or i == 0)
    out = A.analyse("light", tmp_path)
    assert [(r["a"], r["b"]) for r in out["vs_stock"]] == [("1x", "0.15x"), ("1x", "0.35x"), ("1x", "1.6x")]
    assert [(r["a"], r["b"]) for r in out["lowest_vs_highest"]] == [("0.15x", "1.6x")]
    assert out["lowest_vs_highest"][0]["p_holm"] == out["lowest_vs_highest"][0]["p_perm_states"]  # family of one
    assert "added after" in out["trend"]["note"] and out["trend"]["scores"] == [0, 1, 2, 3]
    assert "mirror" not in out and "trend_by_direction" not in out and "pooled" not in out
    # two levels: a plain stock comparison, no trend
    write_run(tmp_path, "light2", "lighting", [1.0, 1.6], range(4), 1, lambda i, r, lv: i % 2)
    out2 = A.analyse("light2", tmp_path)
    assert "trend" not in out2 and "lowest_vs_highest" not in out2 and len(out2["vs_stock"]) == 1


def test_analyse_colour_said_vs_unsaid_and_pooled(tmp_path):
    # 3 starts x 2 seeds. stock fails at start 0; red fails at start 1; green succeeds at start 2 only; "red, said"
    # always succeeds; "green, said" did not run.
    rule = {0.0: lambda i: i != 0, 1.0: lambda i: i != 1, 2.0: lambda i: i == 2, 11.0: lambda i: True}
    write_run(tmp_path, "col", "colour", list(rule), range(3), 2, lambda i, r, lv: rule[lv](i))
    out = A.analyse("col", tmp_path)
    assert [L["label"] for L in out["levels"]] == ["black", "red", "green", "red, said"]
    assert [(r["a"], r["b"]) for r in out["said_vs_unsaid"]] == [("red", "red, said")]
    p = out["pooled"]
    # every stock pair is reused once per colour present
    assert p["stock_vs_unsaid"]["pairs"] == 12
    assert (p["stock_vs_unsaid"]["rate_a"], p["stock_vs_unsaid"]["rate_b"]) == pytest.approx((4 / 6, 6 / 12))
    assert (p["stock_vs_unsaid"]["lost"], p["stock_vs_unsaid"]["gained"]) == (4, 2)
    # said arm: only red ran, so only red's stock pairs and red's unsaid pairs take part
    assert p["stock_vs_said"]["pairs"] == 6 and p["stock_vs_said"]["rate_b"] == 1.0
    assert p["unsaid_vs_said"]["pairs"] == 6
    assert (p["unsaid_vs_said"]["rate_a"], p["unsaid_vs_said"]["gained"]) == (pytest.approx(4 / 6), 2)
    assert "trend" not in out


def test_show_prints_every_table(tmp_path, capsys):
    A.show(camera2_like(tmp_path))
    rule = {0.0: lambda i: i != 0, 1.0: lambda i: i != 1, 11.0: lambda i: True}
    write_run(tmp_path, "col", "colour", list(rule), range(3), 2, lambda i, r, lv: rule[lv](i))
    A.show(A.analyse("col", tmp_path))
    text = capsys.readouterr().out
    for needle in ("## cam (84 episodes)", "| -30° |", "vs_stock:", "mirror:", "| -10° → 10° |", "trend over levels",
                   "  negative:", "said_vs_unsaid:", "| red → red, said |", "pooled stock_vs_unsaid:",
                   "stock rate by initial state:"):
        assert needle in text


# --- the committed results are what the current code computes ------------------------------------------------
@pytest.fixture(scope="module")
def reanalysed(tmp_path_factory):
    """Run analyse() on a committed run's episodes (in a temporary results dir), once per module."""
    cache = {}

    def get(run_id):
        src = REPO / "results" / run_id
        if not (src / "analysis.json").exists():
            pytest.skip(f"no committed results for {run_id}")
        if run_id not in cache:
            d = tmp_path_factory.mktemp("results")
            (d / run_id).mkdir()
            shutil.copy(src / "episodes.jsonl", d / run_id)
            cache[run_id] = A.analyse(run_id, d)
        return cache[run_id]
    return get


ANALYSED = ["camera1-5x20x2", "colour-green-6seeds", "colour1-5x4", "colour2-9x20x3", "colour3-green-3x20x3",
            "lighting2-5x4x8", "lighting3-3x20x3", "slice1-lighting"]


@pytest.mark.parametrize("run_id", ANALYSED)
def test_committed_analysis_reproduces(reanalysed, run_id):
    def not_json(token):  # Python writes and reads NaN; a browser or jq rejects the file
        raise AssertionError(f"{token} in {run_id}/analysis.json")
    ref = json.loads((REPO / "results" / run_id / "analysis.json").read_text(), parse_constant=not_json)
    assert json.loads(json.dumps(reanalysed(run_id))) == ref


def test_the_ends_of_a_one_sided_sweep_are_not_compared_twice(reanalysed):
    """camera1 starts at the stock view, so its lowest_vs_highest was the last vs_stock row again, as a "family" of one:
    p 0.017 labelled Holm, next to the 0.068 it has among the four angles."""
    cam = reanalysed("camera1-5x20x2")
    assert "lowest_vs_highest" not in cam
    assert f"{cam['vs_stock'][-1]['p_holm']:.2g}" == "0.068"
    (row,) = reanalysed("lighting2-5x4x8")["lowest_vs_highest"]  # two non-stock ends: a comparison of its own
    assert (row["a"], row["b"]) == ("0.15x", "1.6x")


def test_camera1_headline_numbers_in_readme(reanalysed):
    # PLAN/README: "success 70% -> 38%, trend p 0.007 over starts"
    out = reanalysed("camera1-5x20x2")
    rates = {L["label"]: L["rate"] for L in out["levels"]}
    assert (A.pct(rates["0°"]), A.pct(rates["30°"])) == ("70%", "38%")
    assert f"{out['trend']['p_perm_states']:.1g}" == "0.007"


def test_monte_carlo_p_is_never_zero():
    """Above 20 states the sign flips are sampled. No sampled p can be below 1 / (draws + 1): the observed labelling is
    itself one of the flips (Phipson & Smyth 2010). 40 states that all fall gave "p = 0"."""
    n, rng = 40, np.random.default_rng(0)
    up, down = by_state({i: [1] for i in range(n)}), by_state({i: [0] for i in range(n)})
    floor = 1 / 200001
    assert A.compare(up, down, rng)["p_perm_states"] == pytest.approx(floor)
    assert A.trend({0.0: up, 1.0: down}, [0.0, 1.0], rng)["p_perm_states"] == pytest.approx(floor)
    levels = [-10.0, 0.0, 10.0]
    a = {lv: up if lv == 0 else down for lv in levels}
    assert C.slope_difference(a, {lv: up for lv in levels}, levels, rng)["p_perm_states"] == pytest.approx(floor)


def test_monte_carlo_p_agrees_with_the_exact_one():
    """22 states of which 16 changed, 12 down and 4 up: the exact p is McNemar's, 0.0768."""
    a = by_state({i: [i < 12] for i in range(22)})
    b = by_state({i: [12 <= i < 16] for i in range(22)})
    r = A.compare(a, b, np.random.default_rng(0))
    assert r["p_perm_states"] == pytest.approx(ref_mcnemar(12, 4), abs=0.003)


def test_a_run_without_the_stock_level_says_so(tmp_path):
    """results/room1-livingroom has only the room (its stock episodes are the lighting slice's): not a KeyError: 0.0."""
    (tmp_path / "r").mkdir()
    rows = [{"factor": "background", "level": 1.0, "init_state": i, "seed": 1000 + i, "success": True} for i in range(4)]
    (tmp_path / "r" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="no episodes at the stock level"):
        A.analyse("r", tmp_path)


# --- compare_policies: the pre-registered stock vs fine-tuned comparison --------------------------------------
def write_arm(runs: Path, arm: str, rule, inits_a=range(20, 24), inits_b=range(24, 28)) -> None:
    for half, inits in (("a", inits_a), ("b", inits_b)):
        d = runs / f"camft-{arm}-{half}"
        d.mkdir(parents=True, exist_ok=True)
        rows = [{"init_state": i, "seed": 20000 + i, "level": lv, "success": bool(rule(i, lv)), "factor": "camera"}
                for i in inits for lv in CAMERA2_LEVELS]
        (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_slope_difference_hand_computed():
    # levels -10, 0, 10: |angle| ranks 1, 0, 1, centred x3: 1, -2, 1. Stock succeeds only at 0 on starts 0, 2, 3;
    # the fine-tuned policy succeeds everywhere. T = 1 + 0 + 1 = 2 on those starts, 0 on start 1.
    levels = [-10.0, 0.0, 10.0]
    a = {lv: by_state({0: [lv == 0], 1: [1], 2: [lv == 0], 3: [lv == 0]}) for lv in levels}
    b = {lv: by_state({i: [1] for i in range(4)}) for lv in levels}
    r = C.slope_difference(a, b, levels, np.random.default_rng(0))
    assert r["statistic"] == pytest.approx(2.0)  # sum over (centred |angle| rank) x (b - a) = 3 x (1/3 + 1/3)
    assert (r["states_b_flatter"], r["states_b_steeper"], r["initial_states"]) == (3, 0, 4)
    assert r["p_perm_states"] == pytest.approx(ref_signflip_p([2, 0, 2, 2]))
    r = C.slope_difference(b, a, levels, np.random.default_rng(0))  # swapping the arms flips the direction
    assert r["statistic"] == pytest.approx(-2.0) and r["states_b_steeper"] == 3


def test_pooled_keys_cells_by_angle_within_state():
    by = {0.0: {(1, 5): True}, 10.0: {(1, 5): False, (2, 6): True}}
    assert C.pooled(by, (10.0, 20.0)) == {(1, (5, 10.0)): False, (2, (6, 10.0)): True}


def test_compare_policies_worse_and_cost_rules(tmp_path):
    write_arm(tmp_path, "stock", lambda i, lv: True)
    write_arm(tmp_path, "render", lambda i, lv: lv == 0.0)  # loses every rotated view, keeps 0 degrees
    write_arm(tmp_path, "image", lambda i, lv: lv != 0.0)  # keeps rotated views, loses 0 degrees
    out = C.analyse(tmp_path, ["render", "image"])
    r = out["render"]
    p = r["primary_rotated_pooled"]
    assert p["pairs"] == 8 * 6 and p["diff"] == -1.0 and p["p_perm_states"] == pytest.approx(2 / 2 ** 8)
    assert r["verdict_primary"] == "fine-tuned worse at rotated views (p < 0.05)"
    assert [x["p_holm"] for x in r["by_angle"]] == pytest.approx(ref_holm([x["p_perm_states"] for x in r["by_angle"]]))
    # PLAN: claim "no cost at 0 degrees" only if the 0-degree interval's lower end is above -15 points
    assert r["stock_view_cost"]["no_cost_claim"] is True and r["stock_view_cost"]["ci95"] == [0.0, 0.0]
    i = out["image"]
    assert i["verdict_primary"] == "no significant difference at rotated views"
    assert i["stock_view_cost"]["diff"] == -1.0 and i["stock_view_cost"]["no_cost_claim"] is False
    # PLAN: "Holm-corrected within each table: ... the |angle| trend test of camera2 within each policy"
    trends = [r["trend_stock"], r["trend_finetuned"]]
    assert [t["p_holm"] for t in trends] == pytest.approx(ref_holm([t["p_perm_states"] for t in trends]))
    # controls: render against each other arm, pooled rotated views, Holm across them
    (row,) = out["render_vs_other_arms"]
    assert (row["a"], row["b"], row["diff"]) == ("image", "render", -1.0) and row["p_holm"] == row["p_perm_states"]
    assert out["arms"]["stock"]["episodes"] == 56 and out["arms"]["render"]["levels"][3]["rate"] == 1.0


def test_compare_policies_show(tmp_path, capsys):
    write_arm(tmp_path, "stock", lambda i, lv: abs(lv) < 15 or i % 2)
    write_arm(tmp_path, "render", lambda i, lv: i % 4 != 0)
    write_arm(tmp_path, "image", lambda i, lv: lv == 0.0)
    C.show(C.analyse(tmp_path, ["render", "image"]))
    text = capsys.readouterr().out
    for needle in ("| angle | stock | render | image |", "| -30° |", "**render vs stock, rotated views pooled (primary):**",
                   "slope difference:", "0°: ", "render vs image (rotated, pooled)"):
        assert needle in text


def test_compare_policies_arm_not_run_yet_is_not_evaluated(tmp_path, capsys):
    write_arm(tmp_path, "stock", lambda i, lv: True)
    write_arm(tmp_path, "render", lambda i, lv: i % 2)
    out = C.analyse(tmp_path, ["render", "image"])  # PLAN: the image/stock controls run "if a later night allows"
    assert out["image"]["verdict_primary"] == "not evaluated"
    assert out["render"]["primary_rotated_pooled"]["pairs"] == 48
    C.show(out)
    assert "image: no paired cells yet" in capsys.readouterr().out


def test_the_checkpoints_name_is_refused_as_a_fine_tuned_arm(tmp_path):
    """Until the control is renamed (below): "--arms render stock" compared render with the checkpoint and printed it as
    the control."""
    write_arm(tmp_path, "stock", lambda i, lv: True)
    write_arm(tmp_path, "render", lambda i, lv: True)
    with pytest.raises(SystemExit, match="unmodified checkpoint"):
        C.analyse(tmp_path, ["render", "stock"])


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_overnight_eval_refuses_the_checkpoints_name_as_an_arm(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "VLA_ATLAS_DATA": str(tmp_path / "data"), "STAGE": "eval",
           "EVAL_ARMS": "render stock"}
    r = subprocess.run(["bash", str(REPO / "scripts" / "finetune" / "overnight.sh"), "run", "now"], env=env,
                       capture_output=True, text=True, timeout=60)
    logs = "".join(p.read_text() for p in (tmp_path / "data").rglob("*.log"))
    assert r.returncode == 2 and "unmodified checkpoint" in r.stdout + r.stderr + logs


@pytest.mark.xfail(strict=True, reason="BUG: the stock-view control arm is named 'stock' (configs/finetune/"
                   "stock.yaml), the name compare_policies.py and scripts/finetune/overnight.sh give the unmodified "
                   "checkpoint. Both refuse it as a fine-tuned arm, so the control cannot be compared until it is renamed")
def test_stock_control_arm_is_a_different_policy_from_the_checkpoint(tmp_path):
    # PLAN: "the augmentation claim needs render > stock-control, not only render > checkpoint"
    control = yaml.safe_load((REPO / "configs" / "finetune" / "stock.yaml").read_text())["name"]
    write_arm(tmp_path, "stock", lambda i, lv: lv == 0.0)  # the checkpoint: fails every rotated view
    write_arm(tmp_path, "render", lambda i, lv: True)
    write_arm(tmp_path, control, lambda i, lv: True)  # the fine-tuned control: as good as render
    out = C.analyse(tmp_path, ["render", control])
    assert len(out["arms"]) == 3  # checkpoint, render, control
    assert out["render"]["primary_rotated_pooled"]["rate_a"] == 0.0  # render vs checkpoint
    (row,) = out["render_vs_other_arms"]
    assert row["a"] == control and row["rate_a"] == 1.0  # render vs control
