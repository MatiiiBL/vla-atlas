# vla-atlas

[![tests](https://github.com/MatiiiBL/vla-atlas/actions/workflows/tests.yml/badge.svg)](https://github.com/MatiiiBL/vla-atlas/actions/workflows/tests.yml)

Where do vision-language-action models break? Scene perturbations, a failure
atlas and a browser viewer.

The project runs a small open VLA in simulation, changes one thing about the
scene at a time (lighting, colour, clutter, wording...), and measures how often
it still succeeds. Every episode is recorded locally and can be replayed down
to single episodes in the browser viewer; the recordings and viewer data are not published.

**Status: three factors measured.** One scene, one task: camera pose (200
episodes, 20 initial states × 2 seeds, then a 280-episode confirmation in both directions on fresh seeds), lighting (160
episodes on 4 initial states × 8 seeds, re-run with 180 on 20 × 3, where the dim-is-better trend did not hold) and the target bowl's colour with and
without the colour named in the instruction (540 episodes, 20 initial states
× 3 seeds), plus the first slices, a 4-episode background test, a 10-episode calibration and a
repeatability check. The other factors are planned in [PLAN.md](PLAN.md), which
also gives the evidence for each choice below.

## What exists

- **Simulator:** LIBERO (MuJoCo 3.8.1 via robosuite 1.4.0, `hf-libero`
  0.1.5), driven through lerobot 0.7.0, running on macOS. lerobot marks LIBERO
  as Linux-only; it installs and runs here when required directly (versions
  pinned in `pyproject.toml`).
- **Policy:** SmolVLA fine-tuned on LIBERO (`HuggingFaceVLA/smolvla_libero`,
  about 605M parameters in this checkpoint, which keeps all 32 of SmolVLM2's layers; the published SmolVLA is about 450M) in PyTorch on Apple's MPS.
- **Four factors:** camera pose (the policy camera orbited around the table), lighting, where every light in the scene is scaled by one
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
  with [meshoptimizer](https://github.com/zeux/meshoptimizer) to a target error
  that grows with its distance from the policy camera (0.25 mm per metre, so
  far objects get simpler geometry; the target is meshoptimizer's estimate, and
  single points can be further off), quantizes it, encodes it with
  meshoptimizer's codec, and stores identical textures once, as JPEG. The
  result is 0.92 MB (0.78 MB gzipped, 84k triangles), and runs of the same
  scene share one copy. Rendered side by side in headless Chromium (10 views,
  two episodes, orbit and policy camera), the mean pixel difference from the
  unpacked scene is under 1/255, and about 1% of pixels differ by more than
  8/255, along silhouettes and texture detail. One change is visible: the
  robot, which MuJoCo stores with flat per-face normals, is now smooth-shaded.

## What does not exist yet

- Other factors (texture, instruction wording beyond naming the colour, object size, distractors, clutter),
  generated scene layouts, a second scene family: see PLAN.md. The scanned
  room exists only as a route test with a public scan (below); Matías's own
  scan, RoomPlan's boxes and scanned objects are next (docs/scanning.md).
- A confirmed effect. Camera pose gave a trend of p = 0.007 over 20 layouts,
  but that test was chosen after seeing the data, and the pre-registered run on
  fresh seeds (trend over |angle|, both directions together) was not significant
  (p = 0.12), so the effect is not confirmed. In `camera1`'s direction alone the
  drop recurred (p = 0.006, Holm 0.012, a secondary test); the other direction
  did not fall (below). Lighting and colour show nothing that
  survives correction on its own data (pooling green's two runs gives Holm p = 0.03,
  but the pool includes the episodes that raised it).
- Anything about real robots. These are simulated episodes.

## Results

A one-page summary with charts is in [`docs/findings.html`](docs/findings.html) (open it locally; GitHub shows its source; rebuilt by
`scripts/findings_page.py` from the committed results).

All numbers below come from an Apple M4 MacBook Air (Mac16,12, 16 GB, macOS
27.2.1) between 2026-12-02 and 2026-12-07. 192 of the 1,308 committed episodes deliberately repeat an earlier condition
(same seed) as reproducibility checks, and every one ended with the same outcome after the same number of steps. The policy is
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
is pinned in `scripts/room_test.py`, which checks its sha256. The capture guide for the real scan is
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
  this is a direction, not a measurement. LIBERO-Plus found the VLAs it tested (not
  SmolVLA) mostly resilient to background texture changes, so this is worth a larger run.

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

### How the larger runs are analysed

`scripts/analyse.py RUN_ID` writes `results/RUN_ID/analysis.json`. Every level
of a sweep runs the same (initial state, seed) pairs, so it compares two levels
pair by pair. It reports:

- **The difference in success rate**, with a 95% interval from a bootstrap
  that resamples initial states (seeds of one start are not independent:
  some starts almost always succeed and some never do).
- **A sign-flip permutation test over initial states.** This is the primary
  p, Holm-adjusted across the comparisons in a table. It respects that
  clustering.
- **The exact McNemar test.** It treats every pair as independent, so it
  overstates the evidence here. It is listed for reference only.

### The colour experiment: 9 levels × 20 initial states × 3 seeds

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/colour2-9x20x3/rate-dark.png">
  <img alt="Success rate by colour of the target bowl, 60 episodes per level: black (stock) 42/60, red 39, green 29, blue 39, yellow 40; with the colour named in the instruction: red 38, green 33, blue 42, yellow 46." src="results/colour2-9x20x3/rate.png" width="640">
</picture>

`results/colour2-9x20x3/` (commit `ee40259`, 540 episodes, one session from
2026-12-02 20:59 to 2026-12-03 09:55, 12.9 h; my estimate was 17 h). It was
started by `scripts/after_overnight.sh`, which had been waiting since 20:13.
It began when the lighting wrapper exited at 20:59. That sweep had started at
20:14 rather than 23:00 and was ended by a SIGTERM (exit 143) after 29
episodes. The log does not say what sent it. The levels are the stock bowl, four flat colours
with the stock instruction ("the black bowl"), and the same four colours with
the instruction naming them ("the red bowl", "said" below). Stored initial
states 0–19 are used, with seeds 1000 + state + 1000 × repeat at every level.

| target bowl | succeeded | rate (95% Wilson) | vs stock, paired (95% CI) | permutation p (Holm) |
| --- | --: | --: | --: | --: |
| black (stock) | 42/60 | 70% (57–80%) | | |
| red | 39/60 | 65% (52–76%) | −5 pts (−17 to +8) | 0.62 (1) |
| green | 29/60 | 48% (36–61%) | **−22 pts (−35 to −8)** | 0.017 (0.13) |
| blue | 39/60 | 65% (52–76%) | −5 pts (−17 to +7) | 0.59 (1) |
| yellow | 40/60 | 67% (54–77%) | −3 pts (−13 to +7) | 0.77 (1) |
| red, said | 38/60 | 63% (51–74%) | −7 pts (−20 to +5) | 0.46 (1) |
| green, said | 33/60 | 55% (42–67%) | −15 pts (−27 to −3) | 0.047 (0.33) |
| blue, said | 42/60 | 70% (57–80%) | 0 pts (−12 to +12) | 1 (1) |
| yellow, said | 46/60 | 77% (65–86%) | +7 pts (−3 to +17) | 0.36 (1) |

What this shows:

- **Recolouring the target bowl showed no clear effect.** Red, blue and
  yellow stay within 7 points of stock in both arms, and their intervals
  are centred near zero. Pooled over the four colours, the stock instruction
  loses 9 points (70% to 61%; −18 to +0.4; p = 0.10).
- **Green is the one candidate effect.** It lost 16 pairs that stock won and
  gained 3, for −22 points with an interval that excludes zero. Naming it
  ("green, said") left it at −15. After correcting for eight comparisons it
  is not significant (Holm p = 0.13), so it was a lead to test, not a
  finding. On fresh seeds it did not replicate (next section).
- **Naming the colour did not measurably help.** Said against unsaid, pooled
  over the four colours: 61% to 66%, +5 points (−2 to +12), p = 0.23.
  Per colour it ranges from −2 (red) to +10 (yellow) points, none
  significant. This model seems to locate "the bowl between the plate and
  the ramekin" without relying on the word "black". It could be relying on
  "bowl" and the spatial phrase. This run cannot tell which.
- **The start matters far more than the colour.** At stock, initial states
  2 and 13 never succeeded (0 of 3 seeds) and 9 of the 20 always did. Every
  failure ran to the 280-step limit, as before.
- The stock level on initial states 0–3, seed round 0, repeats the slice's
  stock episodes exactly.

### Follow-up: green on 3 fresh seeds (did not replicate)

`results/colour3-green-3x20x3/` (commit `2ea12c3`, 180 episodes, 2026-12-04
00:00–04:34). It ran stock, green and green-said on the same 20 initial
states, with 3 new seeds (4000 + state + 1000 × repeat) that the colour
experiment had not used. It was set to stop at 07:45 and did not need to.

| target bowl | succeeded | vs stock, paired (95% CI) | permutation p |
| --- | --: | --: | --: |
| black (stock) | 36/60 (60%) | | |
| green | 34/60 (57%) | −3 pts (−12 to +5) | 0.69 |
| green, said | 33/60 (55%) | −5 pts (−17 to +5) | 0.56 |

- **On fresh seeds the green drop mostly disappears:** −3 points against
  −22 in the run that suggested it. Most of that −22 was the luck of those
  seeds, which is the usual fate of the largest of eight comparisons.
- Pooling both runs (`results/colour-green-6seeds/`, 120 pairs per level):
  green −12 points (−21 to −4, p = 0.016) and green-said −10 (−18 to −2,
  p = 0.039). That pool includes the episodes that raised the question, so
  it overstates the effect. The fair reading is that a green effect of
  more than about 12 points is unlikely, and a small one is not ruled out.
- Naming the colour made no difference here either (green-said against
  green: −2 points fresh, +2 pooled).

### Lighting: 5 levels × 4 initial states × 8 seeds

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/lighting2-5x4x8/rate-dark.png">
  <img alt="Success rate by lighting scale, 32 episodes per level: 0.15x 23/32, 0.35x 18/32, 0.6x 16/32, 1x (stock) 14/32, 1.6x 9/32; the rate falls steadily as the light gets brighter." src="results/lighting2-5x4x8/rate.png" width="640">
</picture>

`results/lighting2-5x4x8/` (commit `ee40259`, 160 episodes, three sessions
2026-12-02 20:14–20:59 (29 episodes), 2026-12-03 09:55–11:21 (stopped with
`overnight.sh stop`), 21:01–23:59; 304 min of running time;
cell grid in `cells.png`). Seed round 0 reproduced all 20 of the slice's
episodes exactly.

| lighting scale | 0.15× | 0.35× | 0.6× | 1× (stock) | 1.6× |
| --- | :-: | :-: | :-: | :-: | :-: |
| succeeded | 23/32 | 18/32 | 16/32 | 14/32 | 9/32 |
| rate (95% Wilson) | 72% (55–84%) | 56% (39–72%) | 50% (34–66%) | 44% (28–61%) | 28% (16–45%) |
| vs stock, paired (95% CI) | +28 pts (+6 to +53) | +12 (−3 to +25) | +6 (−6 to +19) | | −16 (−31 to −3) |

- **The rate falls steadily as the light gets brighter**, from 72% at
  0.15× to 28% at 1.6×, monotone across all five levels. Pairs moved in the
  same direction. Against stock, 0.15× won 11 pairs and lost 2, and 1.6× lost
  7 and won 2.
- **It rests on four layouts.** With 4 initial states, the permutation test
  cannot go below p = 0.125, and every comparison is above it (0.25 for both
  ends). The seeds' consistency within those layouts is real. Whether the
  gradient holds on other layouts is what 20 initial states would show,
  as the colour run did.
- On 20 layouts the dim-is-better trend does not hold (next section). That dimmer is better was unexpected, and here it was a property of these four layouts. These four
  starts are hard ones: stock succeeded 44% here against 70% over the colour
  run's 20 starts, and starts 1 and 2 succeeded 1 time in 8.

### Lighting on 20 layouts: the dim-is-better trend does not hold

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/lighting3-3x20x3/rate-dark.png">
  <img alt="Success rate by lighting scale on 20 layouts, 60 episodes per level: 0.15x 43/60, 1x (stock) 42/60, 1.6x 34/60." src="results/lighting3-3x20x3/rate.png" width="640">
</picture>

`results/lighting3-3x20x3/` (commit `57fd185`, 180 episodes, 2026-12-04
22:00 to 2026-12-05 02:00, 239 min; armed with `scripts/overnight.sh start
22:00` and a 07:30 stop it did not need). It used 0.15×, 1× and 1.6× on the
colour run's 20 layouts (initial states 0–19) × 3 seeds, with the same seeds
at every level.

| lighting scale | succeeded | rate (95% Wilson) | vs stock, paired (95% CI) | permutation p (Holm) |
| --- | --: | --: | --: | --: |
| 0.15× | 43/60 | 72% (59–81%) | +2 pts (−15 to +18) | 1 (1) |
| 1× (stock) | 42/60 | 70% (57–80%) | | |
| 1.6× | 34/60 | 57% (44–68%) | −13 pts (−27 to −2) | 0.09 (0.18) |

Dim against bright: −15 points (−37 to +5), permutation p = 0.24 (on the 4
layouts it was −44 points).

- **Dim light does not help.** On 20 layouts 0.15× is level with stock
  (+2 points; it won 9 pairs and lost 8). The +28 points measured on 4
  layouts came from those layouts. On initial states 0–3 this run replays
  12 pairs of the 4-layout run exactly, so dim is ahead there again (11/12
  against stock's 6/12). On states 4–19 dim is slightly behind (32/48
  against 36/48): no sign of it on the other 16 layouts.
- **Bright light may hurt a little.** 1.6× lost 13 pairs and gained 5, −13
  points with an interval just excluding zero. The permutation test gives
  p = 0.09, which is not significant. This is the direction the 4-layout run
  showed, smaller.
- **Reproducibility:** all 60 stock (1×) episodes repeat the colour run's
  stock episodes exactly (same seeds, same outcome, same step count). The
  stock scene under the lighting factor at 1× and under the colour factor at
  its stock level is the same scene.
- So the lesson of the 4-layout run is about the design, not about light.
  Four layouts × 8 seeds gave a clean-looking monotone gradient that 20
  layouts erased. Seeds cannot stand in for layouts.

### Camera pose: the strongest candidate so far, one direction only

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/camera1-5x20x2/rate-dark.png">
  <img alt="Success rate by camera orbit, 40 episodes per level: 0 degrees (stock) 28/40, 5 degrees 27/40, 10 degrees 23/40, 20 degrees 16/40, 30 degrees 15/40; the rate falls as the camera orbits further in this direction." src="results/camera1-5x20x2/rate.png" width="640">
</picture>

![The first frame the policy saw at each camera orbit, initial state 0](results/camera1-5x20x2/levels.jpg)

The factor (`camera` in `atlas/factors.py`) moves the policy's third-person
camera (`agentview`) around the table. It orbits about the vertical line
through the point the camera looks at on the table, keeping its height,
distance and tilt. The wrist camera, the scene and the physics stay stock. I
chose it for the free night of 2026-12-05 for two reasons. Lighting and
colour had shown nothing that survives correction, and LIBERO-Plus reports
viewpoint as one of the most damaging changes for these models. It changes
only the image, so the 20 layouts stay exactly paired.

`results/camera1-5x20x2/` (commit `697b16e`, 200 episodes, 2026-12-05 23:42
to 2026-12-06 05:04, 320 min, 07:30 stop not needed). It covers 0°, 5°, 10°,
20° and 30° × initial states 0–19 × 2 seeds (the colour run's seeds 1000 +
state + 1000 × repeat).

| camera orbit | succeeded | rate (95% Wilson) | vs stock, paired (95% CI) | permutation p (Holm, 4 tests) |
| --- | --: | --: | --: | --: |
| 0° (stock) | 28/40 | 70% (55–82%) | | |
| 5° | 27/40 | 68% (52–80%) | −2 pts (−15 to +12) | 1 (1) |
| 10° | 23/40 | 57% (42–71%) | −12 pts (−30 to +5) | 0.27 (0.55) |
| 20° | 16/40 | 40% (26–55%) | −30 pts (−52 to −5) | 0.041 (0.12) |
| 30° | 15/40 | 38% (24–53%) | **−32 pts (−52 to −10)** | 0.017 (0.068) |

**Trend over the five angles:** 14 of the 20 layouts lose successes as the
camera moves, 3 gain and 3 are flat. The permutation test over layouts
gives **p = 0.007**.

- **Orbiting this way hurts, and more the further it goes.** 5° is
  harmless and 10° costs about 12 points. At 20–30° success falls from 70%
  to 38–40%. At 30°, 16 pairs that succeeded at stock failed and 3 went
  the other way.
- **How strong the evidence is.** This was the strongest candidate effect in
  the atlas (trend p = 0.007, layouts as the unit). Two caveats. The trend test was added to
  `scripts/analyse.py` after these results were seen, although it is the
  natural test for an ordered factor. And no single angle passes Holm
  correction on its own (30°: 0.068). The run on fresh seeds below did
  not confirm a general camera effect (its pre-registered test, both directions
  together, p = 0.12), though in this direction the drop recurred (secondary
  test, p = 0.006, Holm 0.012). The same trend test gives p = 0.24 for lighting on 20 layouts, and on
  the 4-layout lighting run it cannot go below 0.125.
- **The failures look like every other failure here.** All 91 ran the full
  280 steps. Successes got slower as the angle grew (median 72 steps at 0°,
  86–88.5 at 20–30°).
- **Reproducibility:** all 40 stock (0°) episodes repeat the colour run's
  stock episodes exactly.
- This run orbits in one direction only (the camera moves left of the robot
  in the scene). The confirmation run below adds the other direction;
  changes of height or distance are untested.
- The viewer's 3D "policy camera" view replays each episode's moved camera
  (from `factor_info`). The recorded policy video shows the same view.

### Camera confirmation on fresh seeds: not confirmed; the drop is one-sided

`camera2-7x20x2-fresh` (commit `0cb46c6`, 280 episodes; results not yet
committed). The analysis was fixed in PLAN.md before it ran. It covers −30° to
+30° in 10° steps (positive is `camera1`'s direction) × initial states 0–19 ×
2 fresh seeds (10000 + state + 1000 × repeat). It ran 2026-12-06 22:00 to
2026-12-07 07:26, stopped before its 07:30 deadline with 199/280 recorded, and
was resumed with `--resume` 08:18–11:02 on the same commit. Because it ran
seed by seed, the first seed was complete at every angle when it stopped; the
resume completed the second.

| camera orbit | succeeded | rate (95% Wilson) | vs stock, paired (95% CI) | permutation p (Holm, 6 tests) |
| --- | --: | --: | --: | --: |
| −30° | 24/40 | 60% (45–74%) | +8 pts (−12 to +28) | 0.61 (1) |
| −20° | 27/40 | 68% (52–80%) | +15 pts (+2 to +28) | 0.070 (0.28) |
| −10° | 27/40 | 68% (52–80%) | +15 pts (+2 to +28) | 0.070 (0.28) |
| 0° (stock) | 21/40 | 52% (37–67%) | | |
| +10° | 19/40 | 48% (33–63%) | −5 pts (−25 to +15) | 0.81 (1) |
| +20° | 11/40 | 28% (16–43%) | −25 pts (−42 to −8) | 0.030 (0.18) |
| +30° | 12/40 | 30% (18–45%) | −22 pts (−40 to −8) | 0.031 (0.18) |

- **Primary test, as pre-registered: not significant.** The trend over
  |angle| with both directions together gives p = 0.117 (14 layouts falling,
  5 rising). By the rule fixed in advance, the camera effect is not confirmed.
- **The drop is in one direction.** The positive direction alone falls again
  (13 falling, 4 rising, p = 0.006; Holm 0.012 over the two directions), and its 20° and 30° lose 22–25 points
  against stock. The negative direction does not fall (p = 0.51, Holm 0.51) and, if
  anything, is above stock. Each angle against its mirror: −20° vs +20° is
  −40 pts (−55 to −25), Holm p = 0.0007; −30° vs +30° Holm 0.054; −10° vs
  +10° Holm 0.076.
- **What that means.** "Moving the camera hurts" does not hold as a general
  statement. Orbiting in `camera1`'s direction hurts, on fresh seeds as well;
  orbiting the other way does not. These are secondary tests, so this is a
  strong lead rather than a confirmed result. Moving the camera also changes
  what is in view, so the asymmetry could come from the content of the image
  rather than the angle. The one content change noted in advance (at −30° the
  cabinet on the right covers more of the table, PLAN.md) is on the side that
  did not get worse, so it does not explain the drop; what changes in view on
  the positive side has not been checked.
- Stock succeeded 52% on these seeds against 70% on `camera1`'s, within the
  noise of 40 episodes.

### Running the long sweeps

Both wrappers run detached under `caffeinate -i`, can be stopped and resumed
without losing recorded episodes, and write their results into the working
tree without committing them:

```sh
scripts/overnight.sh start 23:00     # the lighting sweep (status | stop | resume)
scripts/after_overnight.sh start     # the colour experiment; waits until no other policy process runs (check | status | stop | resume)
python scripts/run_sweep.py ... --stop-by "2026-12-08 07:45"   # optional: start no episode that might end after it (exit 3), resume later
```

`caffeinate -i` only prevents idle sleep. Closing the lid pauses a run.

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

# Large files live outside git, in ~/vla-atlas-data; to put them elsewhere, change this line
export VLA_ATLAS_DATA=$HOME/vla-atlas-data
python -c "
from huggingface_hub import snapshot_download as d
d('lerobot/libero-assets', repo_type='dataset', local_dir='$VLA_ATLAS_DATA/libero_assets')
d('HuggingFaceVLA/smolvla_libero', local_dir='$VLA_ATLAS_DATA/models/smolvla_libero')"
shasum -a 256 $VLA_ATLAS_DATA/models/smolvla_libero/model.safetensors
# 71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f  (the file these numbers were measured with)

python scripts/check_libero_env.py /tmp/libero-check     # offscreen LIBERO smoke test
python scripts/check_factor.py /tmp/factor-check          # one frame per lighting level, + scene export

# Calibration: lerobot's stock evaluator, unchanged
python scripts/lerobot_eval_local.py --policy.path=$VLA_ATLAS_DATA/models/smolvla_libero \
  --policy.device=mps --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
  --eval.batch_size=1 --eval.n_episodes=10 --seed=1000 --output_dir=$VLA_ATLAS_DATA/runs/calib

# The slice
python scripts/run_sweep.py --run-id slice1-lighting --factor lighting \
  --levels 0.15 0.35 0.6 1.0 1.6 --init-states 0 1 2 3
python scripts/run_sweep.py --run-id slice1-repeat --factor lighting --levels 1.0 --init-states 0 1 2 3
# Part C route test: a public phone scan as the background (docs/scanning.md)
curl -L --create-dirs -o $VLA_ATLAS_DATA/room_test/source/living_room_1scanaday.glb \
  https://huggingface.co/datasets/allenai/objaverse/resolve/556637099bf4fa79ea7b239d0d9c328b8a2e9ac8/glbs/000-083/0502edd28d574a0a856ac4c582a93029.glb
python scripts/room_test.py convert && python scripts/room_test.py drop --collision heightfield
python scripts/room_test.py place --yaw -90 --table-at 0.23 -0.19
python scripts/run_sweep.py --run-id room1-livingroom --factor background --levels 1 --init-states 0 1 2 3
python scripts/room_test.py report

# The 160-episode lighting sweep, detached (see "Running the long sweeps" above)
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
decides outcomes (`atlas/`, `scripts/`, `pyproject.toml`, `viewer/tools/`)
unless given `--allow-dirty`, which no run here used, so every result names the commit that produced it. `run.json` also lists any
other uncommitted file.

## Layout

```
atlas/        paths (data outside git), factors, the lerobot integration, the sweep, the scene exporter,
              the scanned-room converter (room.py), policy quantisation (quantize.py);
              finetune/: demos re-rendered with a moved camera, and training on them; safety/: a collision shield
scripts/      smoke tests, the stock-eval wrapper, run_sweep.py, overnight.sh, room_test.py, summarize.py, figures
configs/      the fine-tuning arms
tests/        pytest; what needs the simulator, the policy or the assets skips itself without them
docs/         scanning.md: what to scan, how to export it, how the pipeline takes it in; findings.html: the summary page
results/      the numbers: one folder per run (summary.json, episodes.jsonl, analysis.json)
paper/        a pre-registered study of how quantising the policy changes its robustness: a draft, results still blinded
research/     safety/: a collision shield for the policy, with a frozen pre-registration and pilot episodes only, no
              confirmatory result; scouting/: literature notes
viewer/       the static three.js viewer (data is exported into viewer/public/data/, not committed);
              tools/pack-scene.mjs packs scenes for the web
PLAN.md       choices with evidence, milestones, risks, what is out of reach
```

## Prior work

The question this asks has been studied at a much larger scale:
[LIBERO-Plus](https://arxiv.org/abs/2510.13626) (seven perturbation
dimensions, about 10,000 perturbed tasks, several models) and
[LIBERO-PRO](https://arxiv.org/abs/2510.03827). This project does not
out-measure them. What it adds is visibility (every episode can be replayed),
a paired design, and a setup that runs on a 16 GB laptop.

## Follow-up: can the camera failure be trained away? (in progress)

In camera1, orbiting the policy camera one way dropped SmolVLA-LIBERO from 70% to 38% at 30°;
the pre-registered confirmation run did not confirm the trend (p = 0.117), so this follow-up tests a
one-direction effect. `atlas/finetune/`
re-renders LIBERO-Spatial's 500 demos with the camera orbited by up to ±35°, continues fine-tuning the same
checkpoint on MPS (action expert only, about 100M parameters), and evaluates it with the unchanged atlas sweep
on layouts and seeds that nothing else used. The design, the arms and the analysis are fixed in PLAN.md
("Camera-robust fine-tuning") before any training ran. No results yet.

    scripts/finetune/overnight.sh start "YYYY-MM-DD 22:00"              # render + train (stop by 07:30, resumable)
    STAGE=eval scripts/finetune/overnight.sh start "YYYY-MM-DD 22:00"   # stock vs fine-tuned, 280 episodes
    python scripts/finetune/compare_policies.py                         # the pre-registered tests
    PYTHONPATH=. .venv/bin/python -m pytest tests -q                    # ATLAS_SIM_TESTS=1 adds the simulator tests
