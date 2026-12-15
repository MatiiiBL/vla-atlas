"""The E1 validation sample (PREREG_EXTENSION.md, E1): failed episodes of the stock policy's earlier runs (seen
data, not the study), N labelled lift_no_place and N labelled no_lift by scripts/failure_modes.py, each half drawn
at random with the given seed, then shuffled together. Prints one "run episode_id path-to-agentview.mp4" line per
episode, without labels; the labels go to --key, which the person labelling must not open until they are done.

  python scripts/e1_validation_sample.py --key FILE [--n 20] [--seed 0] [--runs-dir DIR] [RUN ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import failure_modes as F  # noqa: E402

RUNS = ["camera1-5x20x2", "camera2-7x20x2-fresh", "lighting3-3x20x3"]


def sample(run_dirs: list[Path], n: int, seed: int) -> list[dict]:
    pool: dict[str, list[dict]] = {"lift_no_place": [], "no_lift": []}
    for rd in run_dirs:
        for _, c in sorted(F.classify_run(rd).items(), key=lambda kv: kv[1]["episode_id"]):
            if c["phase"] in pool:
                pool[c["phase"]].append({"run": rd.name, "episode_id": c["episode_id"], "phase": c["phase"],
                                         "category": c["category"], "lift_outcome": c["lift_outcome"],
                                         "video": str(rd / "episodes" / c["episode_id"] / "agentview.mp4")})
    rng = np.random.default_rng(seed)
    picked = []
    for phase in ("lift_no_place", "no_lift"):
        if len(pool[phase]) < n:
            raise SystemExit(f"only {len(pool[phase])} {phase} failures, {n} needed")
        picked += [pool[phase][i] for i in sorted(rng.choice(len(pool[phase]), n, replace=False))]
    return [picked[i] for i in rng.permutation(len(picked))]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", default=RUNS)
    ap.add_argument("--runs-dir", type=Path, default=Path.home() / "vla-atlas-data" / "runs")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--key", type=Path, required=True)
    a = ap.parse_args(argv)
    s = sample([a.runs_dir / r for r in a.runs], a.n, a.seed)
    a.key.parent.mkdir(parents=True, exist_ok=True)
    a.key.write_text(json.dumps(s, indent=1) + "\n")
    for e in s:
        print(e["run"], e["episode_id"], e["video"])


if __name__ == "__main__":
    main()
