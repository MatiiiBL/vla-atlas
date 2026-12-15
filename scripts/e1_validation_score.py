"""Score E1's blind video validation (PREREG_EXTENSION.md, E1, "Validation before adoption"; DEVIATIONS.md D4).

The statistic the extension names is Cohen's kappa between the rater's carried / never-carried answer and the
classifier's phase (carried = lift_no_place, never carried = no_lift), over the 40 clips; if kappa is below 0.8
the lift rule is revised on the old runs only. D4 adds, as a secondary, the same kappa over the distinct
episodes: two pairs of clips are the same episode (byte-identical videos), and each such group counts once, with
the rating of its lowest-numbered clip. The rater's gripper column is descriptive and enters no statistic.

The filled sheet is checked completely before the key is opened, and any error names only clip IDs and counts,
never a label, so the script prints nothing about the key until it runs on a complete, returned sheet.

  python scripts/e1_validation_score.py --sheet ~/vla-atlas-data/e1-blind-answers/answer_sheet.csv \\
      --key ~/vla-atlas-data/e1-blind-key/key.json [--out FILE]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

THRESHOLD = 0.8
PHASE = {"carried": "lift_no_place", "never_carried": "no_lift"}  # rater answer -> classifier phase
GRIPPER = ("closed_at_bowl", "other")


def _norm(v: str | None) -> str:
    return "_".join((v or "").strip().lower().replace("-", " ").split())


def read_sheet(path: Path) -> dict[str, dict]:
    """The filled sheet, checked before anything else: every row has a clip ID and a valid category."""
    if not path.is_file():
        raise SystemExit(f"no sheet at {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"clip_id", "category"} <= set(rows[0]):
        raise SystemExit("the sheet needs the columns clip_id and category")
    sheet, blank, bad = {}, [], []
    for r in rows:
        cid = (r.get("clip_id") or "").strip()
        if not cid:
            continue
        if cid in sheet:
            raise SystemExit(f"clip {cid} appears twice in the sheet")
        cat, grip = _norm(r.get("category")), _norm(r.get("gripper"))
        if not cat:
            blank.append(cid)
        elif cat not in PHASE:
            bad.append(cid)
        if grip and grip not in GRIPPER:
            bad.append(cid)
        sheet[cid] = {"category": cat, "gripper": grip or None}
    if blank:
        raise SystemExit(f"the sheet is not complete: {len(blank)} clips have no category ({', '.join(blank[:5])}"
                         f"{', ...' if len(blank) > 5 else ''}); score only the returned, filled sheet")
    if bad:
        raise SystemExit(f"invalid answers for clips {', '.join(sorted(set(bad)))}: category must be one of "
                         f"{', '.join(PHASE)}; gripper one of {', '.join(GRIPPER)} or blank")
    return sheet


def kappa(pairs: list[tuple[str, str]]) -> dict:
    """Cohen's kappa for (rater phase, classifier phase) pairs over the two phases, with its 2 x 2 table."""
    cats = ("lift_no_place", "no_lift")
    n = len(pairs)
    table = {r: {c: sum(1 for a, b in pairs if a == r and b == c) for c in cats} for r in cats}
    po = sum(table[c][c] for c in cats) / n
    pe = sum(sum(table[c].values()) * sum(table[r][c] for r in cats) for c in cats) / n ** 2
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "table_rater_by_classifier": table, "observed_agreement": po, "chance_agreement": pe,
            "kappa": k, "rule": None if k is None else ("keep the lift rule" if k >= THRESHOLD else
                                                        "revise the lift rule (old runs only)")}


def score(sheet_path: Path, key_path: Path) -> dict:
    sheet = read_sheet(sheet_path)  # before the key is opened
    if not key_path.is_file():
        raise SystemExit(f"no key at {key_path}")
    key = json.loads(key_path.read_text())
    clips = {c["clip_id"]: c for c in key["clips"]}
    missing, extra = sorted(set(clips) - set(sheet)), sorted(set(sheet) - set(clips))
    if missing or extra:
        raise SystemExit(f"the sheet's clips do not match the key's: missing {missing or 'none'}, "
                         f"extra {extra or 'none'}")
    ids = sorted(clips)
    primary = kappa([(PHASE[sheet[i]["category"]], clips[i]["phase"]) for i in ids])
    groups: dict[str, list[str]] = {}
    for i in ids:  # the same episode = the same video bytes
        groups.setdefault(clips[i]["clip_sha256"], []).append(i)
    first = [g[0] for g in groups.values()]
    dup = [g for g in groups.values() if len(g) > 1]
    secondary = kappa([(PHASE[sheet[i]["category"]], clips[i]["phase"]) for i in first])
    secondary["duplicate_groups"] = len(dup)
    secondary["groups_rated_inconsistently"] = sum(len({sheet[i]["category"] for i in g}) > 1 for g in dup)
    secondary["groups_with_differing_classifier_phase"] = sum(len({clips[i]["phase"] for i in g}) > 1 for g in dup)
    grip = {r: {g: sum(1 for i in ids if PHASE[sheet[i]["category"]] == r and sheet[i]["gripper"] == g)
                for g in (*GRIPPER, None)} for r in ("lift_no_place", "no_lift")}
    return {"sheet": str(sheet_path), "sheet_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
            "key_sha256": hashlib.sha256(key_path.read_bytes()).hexdigest(), "threshold": THRESHOLD,
            "primary_all_clips": primary, "secondary_distinct_episodes": secondary,
            "descriptive_gripper_by_rater_phase": {r: {str(g): v for g, v in d.items()} for r, d in grip.items()}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = score(a.sheet.expanduser(), a.key.expanduser())
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
