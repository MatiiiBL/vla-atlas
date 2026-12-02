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
- **Three factors:** lighting, where every light in the scene is scaled by one
  number after reset and the physics is untouched; object colour, where the
  target bowl is recoloured after reset; and background, where LIBERO's floor
  and walls are replaced by a phone-scanned room (`atlas/factors.py`,
  `atlas/room.py`).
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

- Other factors (object size, distractors, clutter, wording, camera),
  generated scene layouts, a second scene family: see PLAN.md. The scanned
  room exists only as a route test with a public scan (below); Matías's own
  scan, RoomPlan's boxes and scanned objects are next (docs/scanning.md).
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

### Part C route test: a phone-scanned room behind the table

Before Matías's own scan exists, I tested the route with a public iPhone LiDAR
scan of a living room: "Day 6: Living room - 1scanaday" by Emm (edemaistre),
[Sketchfab](https://sketchfab.com/3d-models/day-6-living-room-1scanaday-0502edd28d574a0a856ac4c582a93029),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was captured with
an iPhone 12 Pro and 3D Scanner App, and is 88,613 triangles with one 1024²
texture. It is converted for this project, kept out of git, and the download
is pinned in `scripts/room_test.py`. The capture guide for the real scan is
[docs/scanning.md](docs/scanning.md).

![The policy's first frame on the stock scene (top) and inside the scanned room (bottom), initial states 0-3](results/room1-livingroom/frames.jpg)

`results/room1-livingroom/` (commit `6a02c61`): the same task, initial states
0–3 and seeds 1000–1003 as the stock episodes of the lighting slice (lighting
1×), so each room episode has a stock twin. The repeatability check above
showed that a twin replays identically.

| initial state | 0 | 1 | 2 | 3 | succeeded |
| --- | :-: | :-: | :-: | :-: | :-: |
| stock scene | ✓ (101 steps) | ✓ (92) | ✗ | ✓ (72) | 3/4 (30–95%) |
| scanned room | ✗ | ✗ | ✗ | ✓ (70) | 1/4 (5–70%) |

**What works:**

- **Loading.** The GLB becomes a visual-only MuJoCo mesh around LIBERO's
  table, robot, objects, lights and cameras. LIBERO's stored initial states
  still apply, because the room adds no joints. Episodes ran at about the
  slice's speed: a median policy call of 534 ms (the slice: 525 ms) and a
  median loop step of 571 ms (550 ms). Failures took 147–177 s.
- **Gravity and yaw come from the scan.** The floor is found from
  upward-facing surface, and the walls are turned to the axes (here by 2.75°).
  The ceiling comes out at 2.47 m above the floor, which is plausible. I have
  no tape measurement for a public scan; the real scan gets one
  (docs/scanning.md).
- **Collision from the height map.** Objects dropped onto the scanned sofa,
  coffee table and armchair (`room_test.py drop`) came to rest within 1 cm of
  the scanned surface when collision is a 5 cm MuJoCo height field: 0.408 m on
  a 0.409 m seat, 0.469 on 0.470, 0.508 on 0.504. Rays cast on the height field
  match the height map with a median error of 1 mm (90th percentile 16 mm,
  at edges).
- **The viewer** replays a room episode like any other. The packed scene with
  the room is 1.45 MB (1.27 MB gzipped).

**What breaks or needs care:**

- **Holes.** The scan has holes (an unscanned wall, window panes). Through
  them the policy camera sees MuJoCo's sky. Of the four orientations I
  rendered (the camera facing each wall), one showed mostly sky behind the
  robot and one showed patches of it. The room's placement is therefore
  decided by where the scan is complete. In this run the camera faces the sofa
  (`room_test.py place --yaw -90`).
- **No free floor.** A furnished room had no free floor for LIBERO's 1.65 ×
  1.2 m table-plus-robot footprint, so the table stands over the scanned
  coffee table. The coffee table is hidden under the table top in the policy's
  view, but in the orbit view the two pass through each other.
- **Box proxies are wrong for soft furniture.** One box per piece of
  furniture is right for the coffee table (0.478 m against 0.470 m) and 38–43 cm
  too high on the sofa and armchair, because the box takes the backrest's
  height. The height field fixes this, at a cost: with it, a ball dropped on
  the scanned floor was still rolling at 0.27 m/s after 2.5 s, because the
  scanned floor is not flat. Objects dropped on the floor's box simply stay
  put.
- **One pitfall, caught by that drop test:** MuJoCo reads a height field's
  `elevation` rows like image rows (+y first), so the first version was
  mirrored, and an object "on the coffee table" fell to the floor.
- **Lighting.** The scan's light is baked into its texture (its glTF
  material is unlit), so the room is mostly emissive in MuJoCo (emission 0.7,
  set by eye, not calibrated) and LIBERO's lights add to it.
- **The policy.** It lost 2 of its 3 stock successes. Both lost episodes
  failed like the slice's lighting failures: they ran the full 280 steps, with
  the gripper flipping open and closed 64 and 87 times. The slice's failures
  flipped it 85–104 times and its successes 1–14 times. The bright red cushions behind the robot are the most obvious
  change in its image. With 4 episodes the two rates' intervals overlap, so
  this is a direction, not a measurement. LIBERO-Plus reports that background
  changes alone hurt these models.

### The second factor: the target bowl's colour

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/colour1-5x4/rate-dark.png">
  <img alt="Success rate by colour of the target bowl, 4 episodes per level: black (stock) 3/4, red 1/4, green 1/4, blue 2/4, yellow 2/4, with 95% Wilson intervals that overlap at every level." src="results/colour1-5x4/rate.png" width="640">
</picture>

![The first frame the policy saw at each colour, initial state 0](results/colour1-5x4/levels.jpg)

The factor (`colour` in `atlas/factors.py`) recolours only the target, the
bowl the instruction names (`akita_black_bowl_1`, the object in the task's
BDDL goal). After each reset its material loses its texture and takes one flat
colour. Nothing else changes: the other black bowl, the instruction and the
physics stay stock. So at every level except stock, the instruction's "black
bowl" no longer describes the target, and the other bowl is still black. That
is part of what this factor tests, not a separate effect it can isolate.

`results/colour1-5x4/` (commit `206ce98`), 5 levels × stored initial states
0–3, one episode each, the same seeds as the lighting slice (1000 + initial
state):

| target bowl | black (stock) | red | green | blue | yellow |
| --- | :-: | :-: | :-: | :-: | :-: |
| initial state 0 | ✓ | ✗ | ✗ | ✓ | ✓ |
| initial state 1 | ✓ | ✗ | ✗ | ✗ | ✗ |
| initial state 2 | ✗ | ✗ | ✗ | ✗ | ✗ |
| initial state 3 | ✓ | ✓ | ✓ | ✓ | ✓ |
| **succeeded** | **3/4** | **1/4** | **1/4** | **2/4** | **2/4** |
| 95% Wilson interval | 30–95% | 5–70% | 5–70% | 15–85% | 15–85% |

- **No colour effect is established.** Every interval overlaps the others.
  The direction is consistent, though: no colour succeeded on a start where
  stock failed, and stock's successes on starts 0 and 1 were lost at 2–4 of
  the 4 colours. Start 3 succeeds at every level and start 2 at none.
- **The stock column reproduces the lighting slice's stock column exactly**
  (the same outcomes, in 101, 92 and 72 steps), another check that a seed
  replays deterministically.
- Every failure ran the full 280 steps, like the lighting failures.
- Timing: the 20 episodes took 36.4 minutes (12:39–13:15, with only the
  quick checks below running beside it), median policy call 530 ms.
  Successes took 41–69 s, failures 143–168 s.
  A 2-episode dry run first (`dryrun-colour`: red and blue, initial state 0)
  took 4 minutes including model load.

Checks: `python scripts/check_factor.py /tmp/colour-check --factor colour`
renders the first frame at every level (above). The lighting levels render
the same pixels as before the change, so the overnight lighting sweep's code
path is unchanged. The viewer recolours the bowl in its 3D replay from each
episode's recorded material and colour (`setMaterialColour` in
`viewer/src/scene.js`). It builds, but I have not yet checked it in a browser
with this run's data.

Not done: distractor objects. They change the scene's physics, so they need
generated BDDL files and newly sampled initial states (PLAN.md), which is not
a short job.

To run it again:

```sh
python scripts/run_sweep.py --run-id colour1-5x4 --factor colour --levels 0 1 2 3 4 --init-states 0 1 2 3
python scripts/summarize.py colour1-5x4 && python scripts/plot_atlas.py colour1-5x4 && python scripts/levels_strip.py colour1-5x4
```

### Next: the full colour experiment, chained after the lighting sweep (prepared, not started)

The slice above cannot separate colour from wording. The next run adds a
**wording arm**: colour levels 11–14 use the same red, green, blue and yellow,
and the instruction names the colour ("pick up the *red* bowl between the
plate and the ramekin…"). It runs 9 levels (stock; four colours with the stock
instruction; four with the named colour) × stored initial states 0–19 × 3
seeds = **540 episodes**. The order is seed, then initial state, then level, so
every complete seed round (180 episodes) is a fully paired block.

It is chained after the overnight lighting sweep. It waits until
`scripts/overnight.sh run` and every policy process have exited, then starts.
It does not touch the overnight wrapper, which keeps waiting for 23:00
unchanged.

```sh
scripts/after_overnight.sh check    # the plan, and what it would wait for; runs nothing
scripts/after_overnight.sh start    # detached; waits for the lighting sweep to end, then runs under caffeinate -i
scripts/after_overnight.sh status   # episodes recorded out of 540, last log lines
scripts/after_overnight.sh stop     # stop; recorded episodes are kept
scripts/after_overnight.sh resume   # continue, skipping recorded episodes
```

**Estimate.** From the slices (about 50 s for a success and 157 s for a
failure), with stock succeeding about 65% of the time and the colours about
40%, 540 episodes take about **17 hours** (7.5 h if all succeed, 24 h if all
fail), about 5.7 h per seed round. If the lighting sweep ends around 02:30,
the first seed round ends around 08:15 Thursday and the whole run around
19:30 Thursday. The Mac is busy all that time. `stop` after any round still
leaves a complete paired result. When all 540 are recorded, the wrapper
writes `results/colour2-9x20x3/` (summary, rate chart, cell grid, level
strip). Nothing is committed automatically.

**Dry run** (2026-12-02, commit `6744888`): `dryrun-colour2`, red-named and
blue-named bowls on initial state 4, seed 1004. The instruction was rewritten
as intended, and both episodes succeeded (67 and 69 steps, 36–38 s each).
`run_sweep.py --stop-by HH:MM` (optional, not used by the chain) refused to
start an episode inside its 240 s reserve and exited with code 3. Resuming
without it then ran both episodes.

### Next: lighting with 8 seeds per cell (scheduled overnight, not run yet)

The slice above has one noise draw per cell. The next sweep repeats it with 8
seeds per cell: 5 lighting levels × 4 layouts (stored initial states 0–3) ×
8 seeds = 160 episodes. Every layout sees the same 8 seeds at every level
(seed 1000 + initial state + 1000 × repeat). It runs seed by seed, so a stopped
run still holds complete paired blocks. Repeat 0 uses the slice's seeds, which
also re-checks the slice's 20 episodes.

From the slice's measured episode times (47 s for a success, 155 s for a
failure, with about 0.2 s overhead), 160 episodes take about 3.5 h if 70%
succeed, between 2.1 h (all succeed) and 6.9 h (all fail). It runs as one
process (3.7 GB physical, 4.3 GB peak in the slice) on the otherwise idle Mac,
from 23:00. Run these from the repository root:

```sh
scripts/overnight.sh start 23:00   # (done 2026-12-02) detached; waits until 23:00, then runs under caffeinate -i
scripts/overnight.sh status        # alive?, episodes recorded out of 160, the last log lines
tail -f ~/vla-atlas-data/runs/lighting2-5x4x8/sweep.log   # one line per episode, with ETA and peak memory
scripts/overnight.sh resume        # after a stop, crash or reboot: continue now, skipping recorded episodes
scripts/overnight.sh stop          # stop it; recorded episodes are kept
```

Closing the terminal does not stop it. `caffeinate -i` only prevents idle
sleep, so closing the lid or choosing Sleep pauses the wait or the run. If the
Mac is asleep at 23:00, the run starts when it wakes. Tracebacks and progress
bars go to `sweep.err` in the same folder. An interrupted episode is re-run
from its start. At 23:00 the sweep refuses to start if the code that decides
outcomes has uncommitted changes (see "Run it"). In that case, commit or
revert, then `scripts/overnight.sh resume`.

**Dry run** (2026-12-02, 10:51–10:57, commit `6defdf8`): the same wrapper ran
2 episodes (lighting 1×, initial state 0, seeds 1000 and 2000), scheduled a
minute ahead. It waited until the minute and detached (parent PID 1, its own
process group, no terminal), holding an idle-sleep assertion (`pmset -g
assertions`). It reproduced the slice's seed-1000 episode exactly (success in
101 steps). `stop` during the second episode left no process behind. `resume`
skipped the recorded episode and ran the other (a failure: 280 steps, 168 s,
3.4 GB peak). A second `resume` while it ran was refused. It then wrote the
summary with the cell interval, the figures and the viewer data (to a scratch
folder). Its scene packed to the same file as the slice's. Its episodes are
in `~/vla-atlas-data/runs/dryrun-lighting2/`.

When all 160 are recorded, the wrapper writes `results/lighting2-5x4x8/`. That
holds `summary.json` with per-level and per-cell 95% Wilson intervals, the
rate chart, the cell grid (`cells.png`) and the level strip. It also exports
the viewer data and rebuilds `viewer/dist/`. Nothing is committed
automatically, and the numbers in this README are not updated by it.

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
# Part C route test: a public phone scan as the background (docs/scanning.md)
python scripts/room_test.py convert && python scripts/room_test.py drop --collision heightfield
python scripts/room_test.py place --yaw -90 --table-at 0.23 -0.19
python scripts/run_sweep.py --run-id room1-livingroom --factor background --levels 1 --init-states 0 1 2 3
python scripts/room_test.py report

# The 160-episode lighting sweep, detached (see "Next" above)
scripts/overnight.sh start 23:00

(cd viewer && npm ci)   # the scene packer (Node) needs viewer/node_modules
python scripts/summarize.py slice1-lighting slice1-repeat room1-livingroom --viewer   # results/ + viewer/public/data/
python scripts/plot_atlas.py slice1-lighting && python scripts/levels_strip.py slice1-lighting

cd viewer && npx vite build && npx vite preview   # or serve viewer/dist/ with any static server
```

The viewer opens on the first successful episode; `?run=slice1-lighting&episode=lighting-1.6_init00_r0&view=policy`
links straight to one episode and camera. `viewer/dist/` is plain static files with relative URLs. I checked it
served from a subfolder inside an iframe, as a Next.js `public/` folder would serve it (again after the scene
packing, from `/deep/sub/new/` in an iframe: deep link, policy view, video and replay all loaded, no errors).

`run_sweep.py` refuses to run with uncommitted changes to the code that
decides outcomes (`atlas/`, `scripts/`, `pyproject.toml`, `viewer/tools/`),
so every result names the commit that produced it. `run.json` also lists any
other uncommitted file.

## Layout

```
atlas/        paths (data outside git), factors, the lerobot integration, the sweep, the scene exporter,
              the scanned-room converter (room.py)
scripts/      smoke tests, the stock-eval wrapper, run_sweep.py, overnight.sh, room_test.py, summarize.py, figures
docs/         scanning.md: what to scan, how to export it, how the pipeline takes it in
results/      the numbers: one folder per run (summary.json, episodes.jsonl)
viewer/       the static three.js viewer (data is exported into viewer/public/data/, not committed);
              tools/pack-scene.mjs packs scenes for the web
PLAN.md       choices with evidence, milestones, risks, what is out of reach
```

## Prior work

The question this asks has been studied at a much larger scale:
[LIBERO-Plus](https://arxiv.org/abs/2510.13626) (seven perturbation
dimensions, about 10,000 episodes, several models) and
[LIBERO-PRO](https://arxiv.org/abs/2510.03827). This project does not
out-measure them. What it adds is visibility (every episode can be replayed),
a paired design, and a setup that runs on a 16 GB laptop.
