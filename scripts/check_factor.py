"""Render the first policy frame of one initial state at every level of a factor,
and export the scene for the viewer. No policy.

Usage: python scripts/check_factor.py OUT_DIR [--factor lighting] [--levels ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from atlas import integration
from atlas.export_scene import export_scene
from atlas.factors import FACTORS
from atlas.sweep import SweepConfig, make_vector_env

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--factor", default="lighting")
ap.add_argument("--levels", type=float, nargs="*")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
levels = a.levels or list(FACTORS[a.factor].levels)
cfg = SweepConfig(run_id="check", factor=a.factor, levels=levels)
tiles = []
for i, lv in enumerate(levels):
    t = time.time()
    vec = make_vector_env(cfg, lv, 0)
    obs, _ = vec.reset(seed=[1000])
    img = vec.render()[0]
    inner = vec._envs[0]
    print(f"level {lv}: mean pixel {img.mean():.1f}, factor_info {json.dumps(inner.factor_info)[:160]}, "
          f"{time.time() - t:.1f}s")
    tiles.append(img)
    if i == 0:
        t = time.time()
        sc = export_scene(inner.atlas_model(), out / "scene")
        size = sum(p.stat().st_size for p in (out / "scene").iterdir())
        groups = np.bincount(np.asarray(inner.atlas_model().geom_group))
        print(f"scene export: {len(sc['geoms'])} visual geoms, {len(sc['meshes'])} meshes, "
              f"{len(sc['textures'])} textures, {size / 1e6:.2f} MB, {time.time() - t:.1f}s; geom groups {groups.tolist()}")
        print("cameras:", [c["name"] for c in sc["cameras"]], "keys:", sorted(obs))
    vec.close()
Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{a.factor}_levels.png")
print("saved", out / f"{a.factor}_levels.png")
