"""Are the evaluation layouts held out from the training demos?

LIBERO's stored initial states (what the atlas evaluates on) and the human demos' first states are both
flattened MuJoCo states of the same model. For each stored initial state this finds the nearest demo start
(Euclidean distance over qpos, i.e. robot joints and object poses) and reports it next to the spread of
distances between demo starts, so "held out" means: no demo starts closer to an eval layout than demos
start to each other.

  python scripts/finetune/check_heldout.py [--task 0] [--inits 20-39]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import atlas.paths as P  # noqa: E402

P.point_libero_at_assets()
from lerobot.sim.integrations import libero as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="libero_spatial")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--inits", default="20-39")
ap.add_argument("--demos", type=Path, default=P.DATA / "finetune" / "demos" / "libero_spatial")
ap.add_argument("--out", type=Path, default=REPO / "results" / "finetune" / "heldout_check.json")
a = ap.parse_args()
lo, hi = (int(x) for x in a.inits.split("-"))
suite = L._get_suite(a.suite)
task = suite.get_task(a.task)
init = np.asarray(L.get_task_init_states(suite, a.task))
d = np.load(a.demos / f"{task.name}.npz")
starts = d["states"][d["offsets"][:-1]]
if starts.shape[1] != init.shape[1]:
    raise SystemExit(f"state sizes differ: demos {starts.shape[1]}, init states {init.shape[1]}")
# flattened MjData state: [time, qpos (nq), qvel (nv)]
from atlas.finetune.render import make_env  # noqa: E402

env = make_env(a.task, a.suite)
nq = env.atlas_model().nq
env.close()
q_init, q_demo = init[:, 1:1 + nq], starts[:, 1:1 + nq]
dist = np.linalg.norm(q_init[:, None] - q_demo[None], axis=-1)
demo_demo = np.linalg.norm(q_demo[:, None] - q_demo[None], axis=-1)
nn_demo = np.sort(demo_demo, axis=1)[:, 1]
sel = list(range(lo, hi + 1))
out = {"task": task.name, "nq": int(nq), "init_states": sel,
       "nearest_demo_dist_per_init": {i: round(float(dist[i].min()), 4) for i in sel},
       "min_over_inits": round(float(dist[sel].min()), 4),
       "demo_to_nearest_other_demo": {"min": round(float(nn_demo.min()), 4), "median": round(float(np.median(nn_demo)), 4)},
       "exact_matches": int((dist[sel] < 1e-6).sum())}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "nearest_demo_dist_per_init"}, indent=2))
