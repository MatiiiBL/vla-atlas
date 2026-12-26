"""Run a one-factor sweep and record every episode.

Example (the first slice):
  python scripts/run_sweep.py --run-id slice-lighting --factor lighting \
      --levels 0.15 0.35 0.6 1.0 1.6 --init-states 0 1 2 3 4 5

Raw output goes to ~/vla-atlas-data/runs/<run-id>/ (not in git); summarize it
with scripts/summarize.py. --resume continues a stopped run with the same
settings, skipping the episodes it already recorded.
"""
import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# This checkout's atlas/, whatever an editable install of the shared venv points at (it maps `atlas` to one
# workspace; without this a run from another worktree would execute that workspace's code while run.json
# records this checkout's commit).
sys.path.insert(0, str(REPO))

import atlas.paths as P  # noqa: E402
from atlas.sweep import DeadlineReached, SweepConfig, git_state, run_sweep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True)
ap.add_argument("--suite", default="libero_spatial")
ap.add_argument("--task-id", type=int, default=0)
ap.add_argument("--factor", default="lighting")
ap.add_argument("--levels", type=float, nargs="+", required=True)
ap.add_argument("--init-states", type=int, nargs="+", required=True)
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--seed-base", type=int, default=1000)
ap.add_argument("--policy-path", default=str(P.SMOLVLA_LIBERO))
ap.add_argument("--device", default="mps")
ap.add_argument("--n-action-steps", type=int, default=None)
ap.add_argument("--max-steps", type=int, default=None)
ap.add_argument("--shield-mode", choices=["shield", "monitor"], default=None,
                help="safety shield run (needs --factor extrinsic_error; levels = the shield's extrinsic error, "
                "degrees): 'shield' filters actions, 'monitor' only logs (the unshielded arm)")
ap.add_argument("--shield-margin", type=float, default=0.02, help="metres")
ap.add_argument("--shield-gamma", type=float, default=0.2)
ap.add_argument("--shield-fit", default="sphere")
ap.add_argument("--shield-gain", type=float, default=None,
                help="plant tracking gain k in (0, 1] (atlas/safety/shield.py); omitted = 1, the pilot-1 model")
ap.add_argument("--shield-reach", choices=["none", "auto", "fingers"], default=None,
                help="gripper reach added to the barrier radius (atlas/safety/sim.py); omitted = none")
ap.add_argument("--obstacle", choices=["inpath"], default=None,
                help="add one fixed obstacle on the target -> place line (atlas/safety/obstacle.py); default: stock scene")
ap.add_argument("--allow-dirty", action="store_true", help="run from a tree with uncommitted changes")
ap.add_argument("--resume", action="store_true", help="continue a run with the same settings")
ap.add_argument("--stop-by", help="HH:MM today (or YYYY-MM-DD HH:MM): start no episode that might end after it; "
                "exit code 3 if it stopped there")
ap.add_argument("--reserve-s", type=float, default=240.0, help="time an episode is given before --stop-by")
ap.add_argument("--quant", default="fp32", help="quantisation arm (atlas/quantize.py): fp32 (default: the policy as "
                "loaded, untouched), w8, w4, w8a8, w4a8, or a variant such as w4g32, w8a8t, fp32lin")
a = ap.parse_args()
if a.quant != "fp32":
    from atlas.quantize import parse_arm

    try:
        parse_arm(a.quant)  # a typo fails here, before anything is loaded
    except ValueError as e:
        raise SystemExit(str(e))

code = git_state(REPO)
if not code["commit"] and not a.allow_dirty:
    raise SystemExit(f"refusing to run: {REPO} is not a git checkout, and "
                     "results must name the commit of the code that produced them; clone the repo or pass --allow-dirty")
if code["dirty_code"] and not a.allow_dirty:
    raise SystemExit("refusing to run with uncommitted changes in atlas/, scripts/, pyproject.toml or viewer/tools/ "
                     "(results must name the commit of the code that produced them); commit or pass --allow-dirty")

cfg = SweepConfig(
    run_id=a.run_id, suite=a.suite, task_id=a.task_id, factor=a.factor, levels=a.levels,
    init_states=a.init_states, repeats=a.repeats, seed_base=a.seed_base, policy_path=a.policy_path,
    device=a.device, n_action_steps=a.n_action_steps, max_steps=a.max_steps,
    shield=None if a.shield_mode is None else {"mode": a.shield_mode, "margin": a.shield_margin,
                                               "gamma": a.shield_gamma, "fit": a.shield_fit,
                                               **({} if a.shield_gain is None else {"gain": a.shield_gain}),
                                               **({} if a.shield_reach is None else {"reach": a.shield_reach})},
    obstacle=a.obstacle,
)
if (a.shield_mode is not None) != (a.factor == "extrinsic_error"):
    raise SystemExit("--shield-mode and --factor extrinsic_error go together")
run_dir = P.DATA / "runs" / a.run_id
deadline = None
if a.stop_by:
    when = a.stop_by if " " in a.stop_by else time.strftime("%Y-%m-%d ") + a.stop_by
    deadline = time.mktime(time.strptime(when, "%Y-%m-%d %H:%M"))
    if " " not in a.stop_by and deadline <= time.time():  # say so now, not after loading the policy
        tomorrow = time.strftime("%Y-%m-%d", time.localtime(time.time() + 86400))
        print(f"{a.stop_by} has already passed today, so no episode can start; for tomorrow pass "
              f'--stop-by "{tomorrow} {a.stop_by}"', file=sys.stderr)
        sys.exit(3)
try:
    # fp32 calls run_sweep exactly as before --quant existed
    run_sweep(cfg, run_dir, REPO, resume=a.resume, deadline=deadline, reserve_s=a.reserve_s,
              **({} if a.quant == "fp32" else {"quant": a.quant}))
except DeadlineReached:
    sys.exit(3)
print("done:", run_dir)
