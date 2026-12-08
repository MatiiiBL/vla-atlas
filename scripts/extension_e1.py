"""The proposed E1 analysis (paper/quantization-robustness/PREREG_EXTENSION.md), with its family fixed here: Holm
over four tests, {int8, int4} x {lift_no_place, grasp_miss}, camera +20/+30 pooled against 0, each quantised arm
against the reference. The other categories (wrong_object, freeze, drift) and the lighting factor are
descriptive and reported in the same output, outside the family. Uses scripts/failure_modes.py unchanged.

  python scripts/extension_e1.py --ref RUNS --int8 RUNS --int4 RUNS [--runs-dir DIR] [--allow-missing] --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import failure_modes as F  # noqa: E402

FAMILY = ("lift_no_place", "grasp_miss")
DESCRIPTIVE = ("wrong_object", "freeze", "drift")
TESTS = [("int8", "ref", "int8", "camera", [20.0, 30.0]), ("int4", "ref", "int4", "camera", [20.0, 30.0])]


def analyse(cats: dict[str, dict], seed: int = 0) -> dict:
    fam = F.category_family(cats, TESTS, categories=FAMILY, seed=seed)
    desc = F.category_family(cats, TESTS, categories=DESCRIPTIVE, seed=seed)
    for r in desc["tests"].values():  # outside the family: no Holm, no decision
        r.pop("p_holm", None)
        r["decision"] = "descriptive"
    return {"family": fam, "descriptive": desc["tests"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ("ref", "int8", "int4"):
        ap.add_argument(f"--{arm}", required=True, help="RUN_ID[,RUN_ID...]")
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cats, missing = {}, {}
    for arm in ("ref", "int8", "int4"):
        paths = [a.runs_dir / r for r in getattr(a, arm).split(",")]
        gone = [p.name for p in paths if not (p / "run.json").exists()]
        if gone and not a.allow_missing:
            raise SystemExit(f"runs not found: {gone}")
        missing[arm] = gone
        cats[arm] = F.load_categories([p for p in paths if (p / "run.json").exists()], arm)
    out = analyse(cats) | {"missing_runs": {k: v for k, v in missing.items() if v}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out["family"]["holm_over"]))


if __name__ == "__main__":
    main()
