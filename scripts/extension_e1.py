"""The proposed E1 analysis (paper/quantization-robustness/PREREG_EXTENSION.md), with its family fixed here.

Family F-E1, Holm over four tests: {int8, int4} x {lift_no_place, no_lift}, camera +20/+30 pooled against 0,
each quantised arm against the reference. lift_no_place = the target bowl was lifted (a carry) but the task
failed; no_lift = a failure before any lift. Their two interactions add up to minus the success interaction, so
the family says where any extra drop sits: before or after the lift. No reach threshold enters the family.

Descriptive, outside the family (no Holm, no decision): the four no_lift sub-categories (grasp_miss,
wrong_object, freeze, drift), and the lift_no_place end states (held, on_plate, elsewhere) as counts per arm and
level.

The runs are checked as in the primary analysis (scripts/analyze_quant.py check_runs: one quant arm and policy per
arm, the quantised arms at the given commit, no uncommitted outcome code, same settings, versions and machine).
A family test with no complete block is an error.

  python scripts/extension_e1.py --ref RUNS --int8 RUNS --int4 RUNS --commit SHA [--policy PATH]
         [--floor-stop ARM] [--runs-dir DIR] [--allow-missing] [--allow-os-change] --out FILE
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_quant as Q  # noqa: E402
import failure_modes as F  # noqa: E402

FAMILY = ("lift_no_place", "no_lift")
SUBCATEGORIES = ("grasp_miss", "wrong_object", "freeze", "drift")
TESTS = [("int8", "ref", "int8", "camera", [20.0, 30.0]), ("int4", "ref", "int4", "camera", [20.0, 30.0])]
QUANT = {"ref": "fp32", "int8": "w8a8", "int4": "w4g32a8"}


def analyse(phases: dict[str, dict], cats: dict[str, dict], seed: int = 0) -> dict:
    fam = F.category_family(phases, TESTS, categories=FAMILY, seed=seed)
    empty = [n for n, r in fam["tests"].items() if not r.get("blocks")]
    if empty:
        raise SystemExit(f"family tests with no complete block: {empty}")
    desc = F.category_family(cats, TESTS, categories=SUBCATEGORIES, seed=seed)
    for r in desc["tests"].values():
        r.pop("p_holm", None)
        r["decision"] = "descriptive"
    return {"family": fam, "descriptive": desc["tests"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ("ref", "int8", "int4"):
        ap.add_argument(f"--{arm}", required=True, help="RUN_ID[,RUN_ID...]")
    ap.add_argument("--commit", required=True, help="RUNSHA: the commit every int8 and int4 session ran at")
    ap.add_argument("--policy", default=str(Path.home() / "vla-atlas-data" / "models" / "smolvla_libero"))
    ap.add_argument("--floor-stop", action="append", default=[], choices=["int8", "int4"])
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--allow-missing", action="store_true", help="leave out runs without run.json (listed)")
    ap.add_argument("--allow-os-change", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{7,40}", a.commit):
        raise SystemExit(f"--commit {a.commit!r}: not a commit SHA")
    arm_runs, missing = {}, {}
    for arm in ("ref", "int8", "int4"):
        paths = [a.runs_dir / r for r in getattr(a, arm).split(",")]
        gone = [p.name for p in paths if not (p / "run.json").exists()]
        if gone and not a.allow_missing:
            raise SystemExit(f"runs not found: {gone}")
        missing[arm] = gone
        arm_runs[arm] = [p for p in paths if (p / "run.json").exists()]
    checked = Q.check_runs(arm_runs, QUANT, {k: a.policy for k in arm_runs}, {"int8": a.commit, "int4": a.commit},
                           a.allow_os_change)
    phases = {arm: F.load_categories(runs, arm, "phase") for arm, runs in arm_runs.items()}
    cats = {arm: F.load_categories(runs, arm) for arm, runs in arm_runs.items()}
    out = analyse(phases, cats)
    ends: dict[str, dict] = {}
    for arm, runs in arm_runs.items():
        cnt: dict = collections.defaultdict(collections.Counter)
        for rd in runs:
            for k, c in F.classify_run(rd).items():
                if c["lift_outcome"]:
                    cnt[str(k[0])][c["lift_outcome"]] += 1
        ends[arm] = {lv: dict(v) for lv, v in cnt.items()}
    for n, r in out["family"]["tests"].items():
        r["floor_stop"] = r["arm"] in a.floor_stop
    out |= {"lift_no_place_end_states": ends, "missing_runs": {k: v for k, v in missing.items() if v},
            "runs": checked}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out["family"]["holm_over"]))


if __name__ == "__main__":
    main()
