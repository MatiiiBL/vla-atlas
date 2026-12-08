"""Summarize a closed-loop shield pilot: per arm, episodes, success, violations, interventions, shield time and
per-episode wall time against the unshielded arm (the overhead factor).

  python scripts/safety_pilot_summary.py ~/vla-atlas-data/runs/safety-pilot-2026-12-08

Reads every episodes.jsonl under the directory (one per run: task x arm). Pilot episodes (seed base 59000) are
excluded from any confirmatory analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atlas.safety.pilot import summarize_arms  # noqa: E402


def load(root: Path) -> list[dict]:
    rows = []
    for log in sorted(root.rglob("episodes.jsonl")):
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "safety" in r:
                    rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path, help="also write the summary here")
    a = ap.parse_args()
    rows = load(a.root)
    if not rows:
        raise SystemExit(f"no shield episodes under {a.root}")
    s = summarize_arms(rows)
    cols = ("episodes", "success", "violation", "interventions", "intervention_rate", "shield_ms_mean",
            "monitor_ms_mean", "wall_s_mean", "overhead_factor")
    print(f"{'arm':16s} " + " ".join(f"{c:>17s}" for c in cols))
    for arm, v in s.items():
        print(f"{arm:16s} " + " ".join(f"{str(v[c]):>17s}" for c in cols))
    print("\nshield_ms = CBF filter only; monitor_ms = logging (true spheres, mj_geomDistance, contacts), "
          "which a confirmatory run also pays. overhead_factor = mean wall s / unshielded mean wall s, paired by "
          "(task, init state).")
    if a.json:
        a.json.write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
