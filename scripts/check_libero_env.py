"""Smoke test: build a stock LIBERO task offscreen on this Mac, step it, save a frame.

Usage: python scripts/check_libero_env.py OUT_DIR
"""
import sys
import time
from pathlib import Path

import atlas.paths as P  # noqa: F401  (sets LIBERO config before libero import)

P.point_libero_at_assets()
import numpy as np
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
print("task:", task.language)
t = time.time()
env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
obs = env.reset()
print(f"build+reset {time.time() - t:.2f}s, obs keys: {sorted(obs)[:6]}...")
t = time.time()
n = 50
for _ in range(n):
    obs, r, done, info = env.step(np.zeros(7))
dt = (time.time() - t) / n
print(f"step (incl. 2 cameras @256): {dt * 1000:.1f} ms")
Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(out / "agentview.png")
Image.fromarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).save(out / "wrist.png")
print("nbody", env.sim.model.nbody, "ngeom", env.sim.model.ngeom, "nmesh", env.sim.model.nmesh)
env.close()
