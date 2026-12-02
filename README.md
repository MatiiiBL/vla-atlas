# vla-atlas

Where do vision-language-action models break? A scene generator, a failure
atlas and a browser viewer.

The project runs a small open VLA in simulation, changes one thing about the
scene at a time (lighting, colour, clutter, wording...), and measures how often
it still succeeds. Every episode is recorded so the atlas can be explored down
to single episodes in a browser.

**Status: a first vertical slice.** One scene, one task, one factor
(lighting), SLICE_COUNT episodes. Everything else is planned in
[PLAN.md](PLAN.md), which also gives the evidence for each choice below.

## What exists

- **Simulator:** LIBERO (MuJoCo 3.8.1 via robosuite 1.4.0, `hf-libero`
  0.1.5), driven through lerobot 0.7.0, running on macOS. lerobot marks LIBERO
  as Linux-only; it installs and runs here when required directly (versions
  pinned in `pyproject.toml`).
- **Policy:** SmolVLA fine-tuned on LIBERO (`HuggingFaceVLA/smolvla_libero`,
  about 450M parameters) in PyTorch on Apple's MPS.
- **One factor:** lighting. Every light in the scene is scaled by one number
  after reset (`atlas/factors.py`). The physics is untouched.
- **A sweep runner** (`scripts/run_sweep.py`): every level of the factor on
  the same stored initial states with the same seeds (a paired design), using
  lerobot's own rollout loop. Per episode it records the actions, the outcome,
  every body's pose per step and the policy's camera.
- **Results as JSON** (`results/<run>/summary.json`, `episodes.jsonl`): counts,
  rates, 95% Wilson intervals, timings, machine, versions and commit.
- **A static viewer** (`viewer/`): success rate per level, every episode in an
  initial-state × level grid, and a replay (3D scene from the recorded poses,
  the policy's camera video, the instruction, the actions and the outcome on
  one timeline). It builds to plain static files with relative URLs.

## What does not exist yet

- Other factors (object colour, size, distractors, clutter, wording, camera),
  generated scene layouts, a second scene family, the phone-scanned room: see
  PLAN.md.
- Enough episodes to say much. SLICE_CAVEAT
- A web-ready scene: the exported scene is 23 MB (8.4 MB gzipped) and needs
  decimation before it goes on a site.
- Anything about real robots. These are simulated episodes.

## Results

RESULTS_SECTION

## Run it

Requirements: macOS on Apple silicon (developed on an M4 MacBook Air, 16 GB,
macOS 27.2), Python 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg, Node 24.

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e .

# Large files live outside git, in ~/vla-atlas-data (override with VLA_ATLAS_DATA)
python -c "
from huggingface_hub import snapshot_download as d
d('lerobot/libero-assets', repo_type='dataset', local_dir='$HOME/vla-atlas-data/libero_assets')
d('HuggingFaceVLA/smolvla_libero', local_dir='$HOME/vla-atlas-data/models/smolvla_libero')"
shasum -a 256 ~/vla-atlas-data/models/smolvla_libero/model.safetensors
# 71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f  (the file these numbers were measured with)

python scripts/check_libero_env.py /tmp/libero-check     # offscreen LIBERO smoke test
python scripts/check_factor.py /tmp/factor-check          # one frame per lighting level, + scene export

# Calibration: lerobot's stock evaluator, unchanged
python scripts/lerobot_eval_local.py --policy.path=$HOME/vla-atlas-data/models/smolvla_libero \
  --policy.device=mps --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
  --eval.batch_size=1 --eval.n_episodes=10 --seed=1000 --output_dir=$HOME/vla-atlas-data/runs/calib

# The slice
SLICE_COMMAND
python scripts/summarize.py SLICE_RUN_ID --viewer

cd viewer && npm ci && npx vite build && npx vite preview   # or serve viewer/dist/ with any static server
```

`run_sweep.py` refuses to run from a tree with uncommitted changes, so every
result names a commit.

## Layout

```
atlas/        paths (data outside git), factors, the lerobot integration, the sweep, the scene exporter
scripts/      smoke tests, the stock-eval wrapper, run_sweep.py, summarize.py
results/      the numbers: one folder per run (summary.json, episodes.jsonl)
viewer/       the static three.js viewer (data is exported into viewer/public/data/, not committed)
PLAN.md       choices with evidence, milestones, risks, what is out of reach
```

## Prior work

The question this asks has been studied at a much larger scale:
[LIBERO-Plus](https://arxiv.org/abs/2510.13626) (seven perturbation
dimensions, about 10,000 episodes, several models) and
[LIBERO-PRO](https://arxiv.org/abs/2510.03827). This project does not
out-measure them. What it adds is visibility (every episode can be replayed),
a paired design, and a setup that runs on a 16 GB laptop.
