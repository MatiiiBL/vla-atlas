# vla-atlas

Where do vision-language-action models break? A scene generator, a failure
atlas and a browser viewer.

The project runs a small open VLA in simulation, changes one thing about the
scene at a time (lighting, colour, clutter, wording...), and measures how often
it still succeeds. Every episode is recorded so the atlas can be explored down
to single episodes in a browser.

**Status: a first vertical slice.** One scene, one task, one factor
(lighting), 20 episodes, plus a 10-episode calibration and a 4-episode
repeatability check. Everything else is planned in [PLAN.md](PLAN.md), which
also gives the evidence for each choice below.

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
- **A web-sized scene** (`viewer/tools/pack-scene.mjs`): the raw MuJoCo export
  is 23.1 MB (9.8 MB gzipped, 250k triangles). The packer simplifies each mesh
  with [meshoptimizer](https://github.com/zeux/meshoptimizer) up to an error
  that grows with its distance from the policy camera (0.25 mm per metre, so
  far objects get simpler geometry), quantizes it, encodes it with
  meshoptimizer's codec, and stores identical textures once, as JPEG. The
  result is 0.92 MB (0.78 MB gzipped, 84k triangles), and runs of the same
  scene share one copy. Rendered side by side in headless Chromium (10 views,
  two episodes, orbit and policy camera), the mean pixel difference from the
  unpacked scene is under 1/255, and about 1% of pixels differ by more than
  8/255, along silhouettes and texture detail. One change is visible: the
  robot, which MuJoCo stores with flat per-face normals, is now smooth-shaded.

## What does not exist yet

- Other factors (object colour, size, distractors, clutter, wording, camera),
  generated scene layouts, a second scene family, the phone-scanned room: see
  PLAN.md.
- Enough episodes to say much. Four episodes per level cannot separate a
  lighting effect from chance (see below); the next milestone is 20 or more
  initial states per level, with several seeds each.
- Anything about real robots. These are simulated episodes.

## Results

All numbers below come from an Apple M4 MacBook Air (Mac16,12, 16 GB, macOS
27.2.1) on 2026-12-02. Each sweep episode was run once; four were run a second
time to check repeatability. The policy is
`HuggingFaceVLA/smolvla_libero` with its own settings (it replans at every
step: `n_action_steps=1`, 10 flow-matching steps), on LIBERO-Spatial task 0:
*"pick up the black bowl between the plate and the ramekin and place it on the
plate"*. An episode succeeds when LIBERO's own goal check passes within the
suite's 280-step limit (14 s of simulated time at 20 Hz).

### Calibration: the stock evaluator

lerobot's `lerobot-eval`, unchanged, on stored initial states 0–9 (commit
`4c7667e`): **6 of 10 succeeded (60%; 95% Wilson interval 31–83%)**. This
number checks that the setup works on this Mac. It is not a benchmark of the
model: it covers one task, and no published per-task rate for this
checkpoint exists to compare it with.

### The slice: lighting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/slice1-lighting/rate-dark.png">
  <img alt="Success rate by lighting scale, 4 episodes per level: 0.15x 4/4, 0.35x 3/4, 0.6x 3/4, 1x (stock) 3/4, 1.6x 1/4, with 95% Wilson intervals that overlap at every level." src="results/slice1-lighting/rate.png" width="640">
</picture>

![The first frame the policy saw at each lighting level, initial state 0](results/slice1-lighting/levels.jpg)

`results/slice1-lighting/` (commit `1bc6783`), 5 levels × stored initial
states 0–3, one episode each, the same seed for a given initial state at every
level:

| lighting scale | 0.15× | 0.35× | 0.6× | 1× (stock) | 1.6× |
| --- | :-: | :-: | :-: | :-: | :-: |
| initial state 0 | ✓ | ✓ | ✓ | ✓ | ✗ |
| initial state 1 | ✓ | ✓ | ✓ | ✓ | ✗ |
| initial state 2 | ✓ | ✗ | ✗ | ✗ | ✗ |
| initial state 3 | ✓ | ✓ | ✓ | ✓ | ✓ |
| **succeeded** | **4/4** | **3/4** | **3/4** | **3/4** | **1/4** |
| 95% Wilson interval | 51–100% | 30–95% | 30–95% | 30–95% | 5–70% |

What this does and does not show:

- **No lighting effect is established.** Every interval overlaps every other.
  With four episodes per level, a 3/4 against a 1/4 is well within chance.
- Two patterns are worth a larger run. Brighter light (1.6×) failed on two
  starts (0 and 1) that succeeded at every dimmer level. The darkest level
  (0.15×) succeeded on start 2, which failed at every other level, including
  stock.
- **Each cell is one sample of a stochastic policy.** SmolVLA samples its
  actions from noise. Initial state 1 succeeded at stock lighting here and
  failed in the calibration above: same start, different noise (lerobot-eval
  seeds once per run, the sweep seeds each episode). So the matrix mixes the
  factor's effect with sampling luck, and the next sweeps need several seeds
  per cell.
- **All six failures look alike.** Every failed episode ran the full 280
  steps, with the gripper command flipping between open and closed 85–104
  times. The 14 successes flipped it 1–14 times. The policy gets stuck
  re-grasping instead of finishing. That comes from six failures on one task;
  the viewer's gripper trace shows it episode by episode.

**Repeatability** (`results/slice1-repeat/`, commit `a991457`): the stock level
was run again on initial states 0–3 with the same seeds. All 4 episodes
reproduced exactly: the same action at every step (at the 4-decimal precision
actions are stored at), the same outcome, the same step count
(`repeatability.json`). So with one seed per episode, MPS replays an episode
deterministically, and within a row of the table above the policy's noise
draws are the same at every level. A change of outcome along a row is caused
by the lighting change, *for that noise draw*. Whether it holds for other draws
is what more seeds will show.

Speed, from the sweep (the machine was otherwise mostly idle): a policy call
took a median 525 ms (per-episode medians 478–577 ms), and a full loop step
(policy, simulation, recording) took 550 ms. Successful episodes took 41–60 s
of wall time and failures 146–163 s. The 20 episodes took 26.4 minutes. The
process used 3.7 GB of physical memory (4.3 GB peak).

### One detail worth knowing

LIBERO turns robosuite's upside-down render by 180° before the policy sees it,
which leaves every policy image mirrored left-right relative to the scene. I
checked this against the raw render. The policy is consistent with its
training data, which was stored the same way. The viewer mirrors its 3D
"policy camera" view to match and labels both.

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
python scripts/run_sweep.py --run-id slice1-lighting --factor lighting \
  --levels 0.15 0.35 0.6 1.0 1.6 --init-states 0 1 2 3
python scripts/run_sweep.py --run-id slice1-repeat --factor lighting --levels 1.0 --init-states 0 1 2 3
(cd viewer && npm ci)   # the scene packer (Node) needs viewer/node_modules
python scripts/summarize.py slice1-lighting slice1-repeat --viewer   # results/ + viewer/public/data/
python scripts/plot_atlas.py slice1-lighting && python scripts/levels_strip.py slice1-lighting

cd viewer && npx vite build && npx vite preview   # or serve viewer/dist/ with any static server
```

The viewer opens on the first successful episode; `?run=slice1-lighting&episode=lighting-1.6_init00_r0&view=policy`
links straight to one episode and camera. `viewer/dist/` is plain static files with relative URLs. I checked it
served from a subfolder inside an iframe, as a Next.js `public/` folder would serve it (again after the scene
packing, from `/deep/sub/new/` in an iframe: deep link, policy view, video and replay all loaded, no errors).

`run_sweep.py` refuses to run from a tree with uncommitted changes, so every
result names a commit.

## Layout

```
atlas/        paths (data outside git), factors, the lerobot integration, the sweep, the scene exporter
scripts/      smoke tests, the stock-eval wrapper, run_sweep.py, summarize.py, the figures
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
