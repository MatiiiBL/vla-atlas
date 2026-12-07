"""Does the same episode (initial state, level, seed) replay the same way?

  python scripts/compare_repeats.py RUN_A RUN_B

For every episode in RUN_B, finds the episode in RUN_A with the same initial
state, level and seed, and compares the action sequences step by step and the
outcomes. Writes results/RUN_B/repeatability.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

import atlas.paths as P

REPO = Path(__file__).resolve().parents[1]


def load(run_id):
    run = P.DATA / "runs" / run_id
    out = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        meta = json.loads((run / "episodes" / e["episode_id"] / "meta.json").read_text())
        out[(e["init_state"], e["level"], e["seed"])] = meta
    return out


def main():
    a_id, b_id = sys.argv[1], sys.argv[2]
    a, b = load(a_id), load(b_id)
    rows = []
    for key, mb in sorted(b.items()):
        ma = a.get(key)
        if ma is None:
            continue
        xa, xb = np.array(ma["actions"]), np.array(mb["actions"])
        n = min(len(xa), len(xb))
        diff = np.abs(xa[:n] - xb[:n]).max(axis=1)
        # actions are stored rounded to 4 decimals (as float32), so one stored unit is ~1e-4 and may come out
        # just below it; half a unit separates "same" from "one unit apart"
        differs = diff > 0.5e-4
        first = int(np.argmax(differs)) if differs.any() else None
        rows.append({
            "init_state": key[0], "level": key[1], "seed": key[2],
            "success": [ma["success"], mb["success"]],
            "steps": [ma["n_steps"], mb["n_steps"]],
            "identical_actions": first is None and len(xa) == len(xb),
            "first_differing_step": first,
            "max_abs_diff_first_step": round(float(diff[0]), 4) if n else None,
            "max_abs_diff_overall": round(float(diff.max()), 4) if n else None,
        })
    summary = {
        "runs": [a_id, b_id],
        "pairs": len(rows),
        "same_outcome": sum(r["success"][0] == r["success"][1] for r in rows),
        "identical_action_sequences": sum(r["identical_actions"] for r in rows),
        "rows": rows,
        "note": "actions compared at the 4-decimal resolution they are stored at",
    }
    out = REPO / "results" / b_id / "repeatability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
