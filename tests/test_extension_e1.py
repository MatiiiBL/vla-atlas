"""Tests of scripts/extension_e1.py (the proposed E1 family) on synthetic runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extension_e1 as E  # noqa: E402
from test_failure_modes import write_run  # noqa: E402

POLICY = "/models/smolvla_libero"


def run(root, name, rule, quant=None, commit="abc1234567", inits=range(20)):
    d = write_run(root, name, rule, inits=inits)
    h = {"config": {"run_id": name, "suite": "libero_spatial", "task_id": 0, "repeat_seed_stride": 1000,
                    "device": "mps", "n_action_steps": None, "observation_size": 360, "max_steps": None,
                    "policy_path": POLICY},
         "versions": {"torch": "2.15.0"}, "machine": {"model": "Mac16,12", "os": "macOS 27.2.1"},
         "sessions": [{"git": {"commit": commit, "dirty_code": False}}]}
    if quant:
        h["quant"] = quant
    (d / "run.json").write_text(json.dumps(h))
    return d


def args(tmp_path, *extra):
    return ["--ref", "ref", "--int8", "q8", "--int4", "q4,q4-later", "--commit", "abc1234", "--policy", POLICY,
            "--runs-dir", str(tmp_path), "--allow-missing", "--out", str(tmp_path / "e1.json"), *extra]


def test_family_is_the_lift_split_and_descriptive_rows_have_no_holm(tmp_path):
    run(tmp_path, "ref", lambda lv, i, s: "grasp_miss" if lv == 30.0 and i % 3 == 0 else "success")
    run(tmp_path, "q8", lambda lv, i, s: "lift_no_place" if lv > 0 else "success", quant="w8a8")
    run(tmp_path, "q4", lambda lv, i, s: "drift" if lv > 0 and i < 5 else "success", quant="w4g32a8")
    E.main(args(tmp_path, "--floor-stop", "int4"))
    res = json.loads((tmp_path / "e1.json").read_text())
    fam = res["family"]
    assert sorted(fam["holm_over"]) == sorted(["int8:lift_no_place", "int8:no_lift", "int4:lift_no_place",
                                               "int4:no_lift"])
    assert fam["tests"]["int8:lift_no_place"]["delta"] == pytest.approx(1.0)
    assert fam["tests"]["int8:lift_no_place"]["decision"].startswith("more lift_no_place")
    assert fam["tests"]["int4:no_lift"]["delta"] == pytest.approx(0.25 - 7 / 40)
    assert fam["tests"]["int4:no_lift"]["floor_stop"] and not fam["tests"]["int8:no_lift"]["floor_stop"]
    assert all("p_holm" not in r and r["decision"] == "descriptive" for r in res["descriptive"].values())
    assert res["descriptive"]["int4:drift"]["delta"] == pytest.approx(0.25)
    assert res["missing_runs"] == {"int4": ["q4-later"]}
    assert res["lift_no_place_end_states"]["int8"]["('camera', 20.0)"] == {"held": 40}


def test_runs_are_checked(tmp_path):
    run(tmp_path, "ref", lambda lv, i, s: "success")
    run(tmp_path, "q8", lambda lv, i, s: "success", quant="w8a8", commit="9c68041aaa")
    run(tmp_path, "q4", lambda lv, i, s: "success", quant="w4g32a8")
    with pytest.raises(SystemExit, match="expected abc1234"):
        E.main(args(tmp_path))
    with pytest.raises(SystemExit, match="not a commit SHA"):
        E.main(args(tmp_path)[:7] + ["", *args(tmp_path)[8:]])


def test_empty_family_test_is_an_error(tmp_path):
    run(tmp_path, "ref", lambda lv, i, s: "success")
    run(tmp_path, "q8", lambda lv, i, s: "success", quant="w8a8")
    run(tmp_path, "q4", lambda lv, i, s: "success", quant="w4g32a8", inits=range(20, 25))  # no shared block
    with pytest.raises(SystemExit, match="no complete block"):
        E.main(args(tmp_path))


def test_validation_sample_is_balanced_blind_and_reproducible(tmp_path, capsys):
    import e1_validation_sample as V
    write_run(tmp_path, "old", lambda lv, i, s: "lift_no_place" if lv > 0 and i < 6 else
              "grasp_miss" if i % 2 else "success")
    V.main(["old", "--runs-dir", str(tmp_path), "--n", "5", "--key", str(tmp_path / "key.json")])
    lines = capsys.readouterr().out.splitlines()
    key = json.loads((tmp_path / "key.json").read_text())
    assert len(lines) == 10 and [ln.split()[1] for ln in lines] == [e["episode_id"] for e in key]
    assert sorted(e["phase"] for e in key) == ["lift_no_place"] * 5 + ["no_lift"] * 5
    assert not any("lift" in ln or "miss" in ln for ln in lines)
    V.main(["old", "--runs-dir", str(tmp_path), "--n", "5", "--key", str(tmp_path / "key2.json")])
    assert (tmp_path / "key2.json").read_text() == (tmp_path / "key.json").read_text()
    with pytest.raises(SystemExit, match="needed"):
        V.main(["old", "--runs-dir", str(tmp_path), "--n", "999", "--key", str(tmp_path / "k3.json")])
