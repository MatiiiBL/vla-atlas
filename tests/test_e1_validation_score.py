"""Tests of scripts/e1_validation_score.py on synthetic sheets and keys (never the real key)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e1_validation_score as S  # noqa: E402


def make_key(path: Path, phases: list[str], dup: dict[int, int] | None = None) -> Path:
    """phases[i] is clip i+1's classifier phase; dup maps a clip number to an earlier one with the same video."""
    dup = dup or {}
    clips = [{"clip_id": f"clip_{i:02d}", "run": "camera1-5x20x2", "episode_id": f"ep{i}", "phase": p,
              "category": "grasp_miss" if p == "no_lift" else "lift_no_place", "lift_outcome": None,
              "clip_sha256": f"h{dup.get(i, i)}"} for i, p in enumerate(phases, 1)]
    path.write_text(json.dumps({"clips": clips}))
    return path


def make_sheet(path: Path, answers: list[str | None], gripper: list[str] | None = None) -> Path:
    rows = ["clip_id,category,gripper,notes"]
    for i, a in enumerate(answers, 1):
        rows.append(f"clip_{i:02d},{a or ''},{(gripper or [''] * len(answers))[i - 1]},")
    path.write_text("\n".join(rows) + "\n")
    return path


KEY20 = ["lift_no_place"] * 20 + ["no_lift"] * 20


def test_perfect_agreement(tmp_path):
    key = make_key(tmp_path / "key.json", KEY20)
    sheet = make_sheet(tmp_path / "s.csv", ["carried"] * 20 + ["never_carried"] * 20)
    r = S.score(sheet, key)
    assert r["primary_all_clips"]["kappa"] == 1.0
    assert r["primary_all_clips"]["rule"] == "keep the lift rule"
    assert r["secondary_distinct_episodes"]["n"] == 40


def test_kappa_by_hand_and_the_rule(tmp_path):
    # of 20 lift_no_place, 18 rated carried; of 20 no_lift, 3 rated carried: po = 35/40, pe = 0.5, kappa = 0.75
    ans = ["carried"] * 18 + ["never_carried"] * 2 + ["carried"] * 3 + ["never_carried"] * 17
    r = S.score(make_sheet(tmp_path / "s.csv", ans), make_key(tmp_path / "key.json", KEY20))["primary_all_clips"]
    assert r["table_rater_by_classifier"] == {"lift_no_place": {"lift_no_place": 18, "no_lift": 3},
                                              "no_lift": {"lift_no_place": 2, "no_lift": 17}}
    assert r["observed_agreement"] == pytest.approx(0.875)
    assert r["chance_agreement"] == pytest.approx(0.5)
    assert r["kappa"] == pytest.approx(0.75)
    assert r["rule"].startswith("revise")


def test_kappa_exactly_at_threshold_keeps(tmp_path):
    ans = ["carried"] * 18 + ["never_carried"] * 2 + ["carried"] * 2 + ["never_carried"] * 18  # po 0.9, kappa 0.8
    r = S.score(make_sheet(tmp_path / "s.csv", ans), make_key(tmp_path / "key.json", KEY20))["primary_all_clips"]
    assert r["kappa"] == pytest.approx(0.8)
    assert r["rule"] == "keep the lift rule"


def test_distinct_episodes_use_the_lowest_numbered_clip(tmp_path):
    # clips 21 and 25 are the same no_lift episode, rated differently: distinct n = 39, clip 21's answer counts
    key = make_key(tmp_path / "key.json", KEY20, dup={25: 21})
    ans = ["carried"] * 20 + ["never_carried"] * 20
    ans[24] = "carried"
    r = S.score(make_sheet(tmp_path / "s.csv", ans), key)
    sec = r["secondary_distinct_episodes"]
    assert sec["n"] == 39 and sec["duplicate_groups"] == 1
    assert sec["groups_rated_inconsistently"] == 1 and sec["groups_with_differing_classifier_phase"] == 0
    assert sec["kappa"] == 1.0
    assert r["primary_all_clips"]["kappa"] < 1.0


def test_gripper_is_descriptive_and_optional(tmp_path):
    grip = ["closed_at_bowl"] * 30 + ["other"] * 5 + [""] * 5
    r = S.score(make_sheet(tmp_path / "s.csv", ["carried"] * 20 + ["never_carried"] * 20, grip),
                make_key(tmp_path / "key.json", KEY20))
    d = r["descriptive_gripper_by_rater_phase"]
    assert d["lift_no_place"] == {"closed_at_bowl": 20, "other": 0, "None": 0}
    assert d["no_lift"] == {"closed_at_bowl": 10, "other": 5, "None": 5}


@pytest.mark.parametrize("answers", [[None] * 40, ["carried"] * 39 + [None]])
def test_incomplete_sheet_refused_before_the_key_is_opened(tmp_path, capsys, answers):
    sheet = make_sheet(tmp_path / "s.csv", answers)
    with pytest.raises(SystemExit) as e:
        S.main(["--sheet", str(sheet), "--key", str(tmp_path / "no-such-key.json")])
    msg = str(e.value)
    assert "not complete" in msg  # the missing key was never reached
    assert capsys.readouterr().out == ""


def test_errors_never_name_a_label(tmp_path, capsys):
    key = make_key(tmp_path / "key.json", KEY20)
    for answers in (["carried"] * 39, ["maybe"] + ["carried"] * 39):
        with pytest.raises(SystemExit) as e:
            S.main(["--sheet", str(make_sheet(tmp_path / "s.csv", answers)), "--key", str(key)])
        msg = str(e.value)
        assert "lift_no_place" not in msg and "no_lift" not in msg and "camera1" not in msg
        assert not re.search(r"\bep\d", msg)
    assert capsys.readouterr().out == ""


def test_main_prints_json_and_writes_out(tmp_path, capsys):
    out = tmp_path / "res" / "e1_validation.json"
    S.main(["--sheet", str(make_sheet(tmp_path / "s.csv", ["Carried"] * 20 + ["never carried"] * 20)),
            "--key", str(make_key(tmp_path / "key.json", KEY20)), "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text())
    assert printed["primary_all_clips"]["kappa"] == 1.0
