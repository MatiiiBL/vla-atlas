"""The first frame the policy saw at each level of a sweep, side by side.

  python scripts/levels_strip.py RUN_ID [--init-state I] [--size 200]   # default: the run's lowest initial state

Reads the raw run in ~/vla-atlas-data/runs/RUN_ID and writes
results/RUN_ID/levels.jpg (small, committed).
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import atlas.paths as P
from atlas.factors import FACTORS

REPO = Path(__file__).resolve().parents[1]


def first_frame(mp4: Path, size: int) -> Image.Image:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4), "-frames:v", "1", "-vf", f"scale={size}:{size}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(size, size, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--init-state", type=int, default=None)
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    a = ap.parse_args()
    run = P.DATA / "runs" / a.run_id
    eps = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines() if l.strip()]
    inits = sorted({e["init_state"] for e in eps})
    init = a.init_state if a.init_state is not None else min(inits, default=None)
    if init not in inits:
        raise SystemExit(f"{a.run_id} has no episodes from initial state {init}; it has {', '.join(map(str, inits)) or 'none'}")
    eps = sorted((e for e in eps if e["init_state"] == init and e["repeat"] == 0), key=lambda e: e["level"])
    factor = FACTORS[eps[0]["factor"]]
    pad, label_h = 6, 22
    W = len(eps) * (a.size + pad) - pad
    canvas = Image.new("RGB", (W, a.size + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, e in enumerate(eps):
        x = i * (a.size + pad)
        canvas.paste(first_frame(run / "episodes" / e["episode_id"] / "agentview.mp4", a.size), (x, 0))
        mark = "succeeded" if e["success"] else "failed"
        text = f"{factor.label(e['level'])}{' (stock)' if e['level'] == factor.stock else ''}: {mark}"
        draw.text((x + 2, a.size + 5), text, fill=(25, 25, 25))
    out = a.results_dir / a.run_id / "levels.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=88, optimize=True)
    print("wrote", out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
