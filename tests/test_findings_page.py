"""docs/findings.html, the page README.md links for readers: it is what scripts/findings_page.py builds from the
committed results, and it says no more than README.md does. Standard library only.

  PYTHONPATH=.:scripts python -m pytest tests/test_findings_page.py -q
"""
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import findings_page as F  # noqa: E402

README = (REPO / "README.md").read_text()


@pytest.fixture(scope="module")
def text():
    """The page as a reader sees it: no tags, one space between words."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", F.build()))


def test_the_committed_page_is_what_the_script_builds():
    assert (REPO / "docs" / "findings.html").read_text() == F.build()


def test_the_camera_effect_is_reported_as_not_confirmed(text):
    """The page said "one clear effect: move the camera and success falls by half" and that a confirmation run "is
    scheduled", weeks after that run had failed its pre-registered test."""
    assert "not confirmed" in text and f"p = {F.CAMERA2['primary_p']}" in text
    for stale in ("one clear effect", "first real effect", "is scheduled", "still waiting for a run", "Confirm the camera effect"):
        assert stale not in text


def test_the_uncommitted_camera2_numbers_are_the_readmes():
    c = F.CAMERA2
    assert f"p = {c['primary_p']} ({c['falling']} layouts falling, {c['rising']} rising)" in re.sub(r"\s+", " ", README)
    assert f"p = {c['positive_p']}; Holm {c['positive_holm']} over the two directions" in re.sub(r"\s+", " ", README)
    assert f"(p = {c['negative_p']}, Holm" in re.sub(r"\s+", " ", README)


def test_green_is_not_blamed_on_too_few_layouts(text):
    for run in ("colour2-9x20x3", "colour3-green-3x20x3"):  # the drop and the replication: 20 layouts each
        a = json.loads((REPO / "results" / run / "analysis.json").read_text())
        assert len(a["stock_rate_by_init"]) == 20
    assert "Both early effects" not in text


def test_a_null_result_is_not_called_no_effect(text):
    for claim in ("no effect", "changes nothing", "is not reading the colour word"):
        assert claim not in text
    assert "+5 points (95% interval −2 to +12, p = 0.23)" in text  # the wording comparison, with its interval


def test_repeated_conditions_ended_the_same_way():
    seen = {}
    for run in F.RUNS:
        for line in (REPO / "results" / run / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            stock = e["level"] == (1.0 if e["factor"] == "lighting" else 0.0)
            key = ("stock" if stock else (e["factor"], e["level"]), e["init_state"], e["seed"])
            assert seen.setdefault(key, (e["success"], e["n_steps"])) == (e["success"], e["n_steps"]), (run, key)


def test_episode_counts_and_the_episode_level_trend(text):
    assert "1280 simulated episodes, 168 of them deliberate repeats" in text
    assert "bit-for-bit" not in text and "p ≈ 0)" not in text
    # Cochran-Armitage on lighting2's 23, 18, 16, 14, 9 of 32: z = -3.58
    assert F.cochran_armitage_p([23, 18, 16, 14, 9], [32] * 5) == pytest.approx(3.466e-4, rel=1e-3)
    assert "(p = 0.0003)" in text
