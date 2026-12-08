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


def test_family_is_four_tests_and_descriptive_rows_have_no_holm(tmp_path):
    write_run(tmp_path, "ref", lambda lv, i, s: "grasp_miss" if lv == 30.0 and i % 3 == 0 else "success",
              inits=range(20))
    write_run(tmp_path, "q8", lambda lv, i, s: "lift_no_place" if lv > 0 else "success", inits=range(20))
    write_run(tmp_path, "q4", lambda lv, i, s: "drift" if lv > 0 and i < 5 else "success", inits=range(20))
    out = tmp_path / "e1.json"
    E.main(["--ref", "ref", "--int8", "q8", "--int4", "q4,q4-later", "--runs-dir", str(tmp_path),
            "--allow-missing", "--out", str(out)])
    res = json.loads(out.read_text())
    fam = res["family"]
    assert sorted(fam["holm_over"]) == sorted(["int8:lift_no_place", "int8:grasp_miss",
                                               "int4:lift_no_place", "int4:grasp_miss"])
    assert fam["tests"]["int8:lift_no_place"]["delta"] == pytest.approx(1.0)
    assert fam["tests"]["int8:lift_no_place"]["decision"].startswith("more lift_no_place")
    assert all("p_holm" not in r and r["decision"] == "descriptive" for r in res["descriptive"].values())
    assert res["descriptive"]["int4:drift"]["delta"] == pytest.approx(0.25)
    assert res["missing_runs"] == {"int4": ["q4-later"]}
