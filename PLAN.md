# vla-atlas: plan

Written 2026-12-02 after a day-one check on the machine the project runs on:
an Apple M4 MacBook Air (Mac16,12, 16 GB, macOS 27.2.1, fanless, no NVIDIA
GPU). "Verified" below means it was run on that machine. "Docs" means it was
read in current documentation and not tried here.

## Decision

- **Simulator: LIBERO** (MuJoCo 3.8.1 through robosuite 1.4.0, packaged as
  `hf-libero` 0.1.5) driven through **lerobot 0.7.0**.
- **Policy: SmolVLA**, the LIBERO fine-tune `HuggingFaceVLA/smolvla_libero`
  (about 605M parameters in this checkpoint, 1.2 GB of weights), run in PyTorch 2.15 on MPS.
- **Viewer:** three.js 0.187, built with Vite 8 into relative-path static
  files. It replays recorded body poses next to the exact camera frames the
  policy saw.

The reason is one constraint that outranks the others: **a failure atlas needs
a policy that succeeds in the unmodified scene.** A VLA run zero-shot in a
simulator it was not trained on scores near 0% everywhere. Then every factor
looks equally bad, and the atlas says nothing. So the simulator has to be one
a small open VLA was fine-tuned in, and the scene generator has to vary scenes
from that simulator's own distribution, one factor at a time. LIBERO plus
SmolVLA-LIBERO is the only such pair I verified that runs at usable speed on
this Mac.

## Evidence

### Simulators

| | Status on this Mac | What was run | Measured |
| --- | --- | --- | --- |
| **LIBERO** (hf-libero 0.1.5, robosuite 1.4.0, MuJoCo 3.8.1) | **verified** | LIBERO-Spatial task 0 built offscreen (GLFW/CGL), stepped, both cameras saved to PNG; then full SmolVLA episodes | build + reset 5.6 s; 73.5 ms per 20 Hz control step with two 256×256 cameras (mean of 50 no-op steps, one run) |
| ManiSkill 3 (mani-skill-nightly 2026.8.2.400, SAPIEN 3.0.3) | verified, with setup | PickCube-v1 and the SimplerEnv-style `PutCarrotOnPlateInScene-v1`, CPU physics, rendered through MoltenVK | PickCube 678 steps/s with 128 px RGB; bridge carrot task 100–165 steps/s at 640×480 |
| Genesis 1.5.0 | verified | plane + Franka, 200 steps, 640×480 offscreen camera, `gs.metal` and `gs.cpu` | about 460–550 steps/s (Metal), about 9,300 (CPU), one env; about 3 ms per rendered frame |
| MuJoCo alone | verified (under LIBERO) | | |

Notes:

- lerobot's `libero` extra is marked `sys_platform == 'linux'`, and its docs
  say "LIBERO requires Linux". The `hf-libero` wheel itself is pure Python, and
  it installs and runs on macOS when required directly (see `pyproject.toml`).
  On macOS robosuite renders offscreen through GLFW on CGL. This is an
  unsupported configuration, so the versions are pinned.
- ManiSkill needed `brew install molten-vk` (1.4.2, installed on this machine
  during the check), `VK_ICD_FILENAMES` pointed at it, and the `pin` package for
  the bridge tasks. GPU-parallel simulation is not available on macOS (docs).
- Genesis on Metal once rendered a stale arm pose after a step loop; one more
  step fixed it. Its CPU backend was faster for a single env.
- ManiSkill and Genesis both run well here. Neither is chosen because I found
  no small VLA fine-tuned in their scenes that runs here. ManiSkill's bridge
  tasks are the one near miss: they are built for Octo/RT-1-style policies
  trained on real Bridge data, and those checkpoints are not small PyTorch
  models (Octo is JAX; I did not try it).

The ManiSkill and Genesis checks are in `~/vla-atlas-data/simcheck/` (scripts
and PNGs, not in git).

### Policies

| | Status | Why |
| --- | --- | --- |
| **SmolVLA-LIBERO** (`HuggingFaceVLA/smolvla_libero`) | **verified** | stock `lerobot-eval` on MPS completes LIBERO episodes; see calibration below |
| SmolVLA base (`lerobot/smolvla_base`) | not tried | not fine-tuned on any simulator: zero-shot in LIBERO it would be the near-0% case above |
| pi0 / pi0.5 LIBERO fine-tunes (lerobot) | not tried | about 3B parameters. SmolVLA plus LIBERO used 3.7 GB of physical memory (4.3 GB peak), so a 3B model in bf16 (about 7 GB) plausibly fits, but it would be several times slower. A candidate for a second model later |
| OpenVLA / OpenVLA-OFT (7B) | out of reach (arithmetic, not tried) | 7.5B parameters are about 15 GB in bf16, which with macOS and the simulator does not fit in 16 GB of unified memory; the 4-bit route (bitsandbytes) is CUDA-only |
| Octo | not tried | JAX, and no LIBERO fine-tune I could find. Its published sim numbers are on SimplerEnv, the ManiSkill route |

### SmolVLA-LIBERO on this Mac (calibration)

Stock `lerobot-eval` (through `scripts/lerobot_eval_local.py`, which only
points LIBERO at `~/vla-atlas-data`): LIBERO-Spatial task 0 ("pick up the
black bowl between the plate and the ramekin and place it on the plate"),
stored initial states 0–9, seed 1000, the checkpoint's own settings (replan
every step: `n_action_steps=1`, 10 flow-matching steps, 360×360 cameras).

| initial state | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| outcome | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |
| steps | 100 | 280 | 280 | 280 | 66 | 280 | 73 | 65 | 75 | 79 |

**6 of 10 succeeded (60%; 95% Wilson interval 31–83%)**, measured once, on
2026-12-02, at commit `4c7667e`. Every success took 65–100 steps. Every
failure ran to the 280-step limit: it timed out and did not end early. The
run took 918 s (91.8 s per episode). Some of my development tests ran on the
machine at the same time, so that time is an upper bound, not a benchmark.
A first single episode of the same task, alone on the machine, took 57.8 s
for 100 steps.

For scale: neither the checkpoint card nor lerobot's LIBERO docs publish a
success rate for this checkpoint. One community report on the model page
gives 79/100 on LIBERO-Spatial (all ten tasks) on an RTX 5090 (not
reproduced here). A per-task rate on one task is not comparable to a
suite-wide rate.

Speed: about 1.7–1.9 control steps/s end to end, with the policy replanning
at every step. An episode takes about 1 minute when it succeeds (65–100 steps)
and about 2.5–3 minutes when it runs to LIBERO-Spatial's 280-step limit. That
is **roughly 25–40 episodes an hour** on this machine, depending on how many
fail. This rate decides the size of everything below.

## Prior work, and what this project adds

The question "how does a VLA's success change when one thing in the LIBERO
scene changes" has been studied at scale:
[LIBERO-Plus](https://arxiv.org/abs/2510.13626) (7 perturbation dimensions,
about 10,000 episodes, several models) and
[LIBERO-PRO](https://arxiv.org/abs/2510.03827). lerobot even ships a
LIBERO-Plus integration (Linux, Docker). This project will not out-measure
them on a laptop.

What it does add:

1. **Every episode can be seen.** The atlas is browsable down to single
   episodes, each replayed in 3D with the instruction, the actions and the
   outcome. The published benchmarks give tables.
2. **A paired design.** Every level of a factor runs the same initial states
   with the same seeds, so a row of the atlas shows the same start under each
   level.
3. **It runs on a 16 GB laptop**, with every number tied to a commit, a
   machine and an episode count.

The README should say this plainly and cite both papers.

## Scope

### A. Scene generator + failure atlas

One scene family first: the LIBERO-Spatial tabletop (bowls, plate, ramekin,
cookie box, wooden cabinet, stove), since its tasks are short and the policy
succeeds on them. A LIBERO kitchen scene (LIBERO-10/90) is the second family.

Factors, one at a time, the others stock:

| factor | how | physics changes? | needs |
| --- | --- | --- | --- |
| lighting | scale every light after reset | no | **done**: on 4 starts × 8 seeds success fell from 72% (0.15×) to 28% (1.6×); on 20 starts × 3 seeds dim = stock (+2 pts), bright −13 pts (p 0.09) |
| object colour | recolour the target bowl, or the distractors, through `geom_rgba` / material | no | **done (target bowl)**: 540 episodes (20 starts × 3 seeds, with and without the colour named); no clear effect; a green drop (−22 pts) shrank to −3 on 180 fresh-seed episodes |
| table / background texture | swap material textures | no | runtime only |
| instruction wording | paraphrases from a fixed, hand-written list; the scene is stock | no | runtime only |
| camera pose | perturb `cam_pos` / `cam_quat` of the agentview camera | no | **done**: orbit 0–30°, 200 episodes (20 starts × 2 seeds); success 70% → 38%, trend p 0.007 over starts; fresh-seed confirmation in both directions not significant (p 0.12), the drop recurs in this direction only |
| object size | scale the object's meshes and geoms in the MJCF before compiling | yes | generated BDDL / XML; new initial states |
| distractors | add k objects from LIBERO's object library to the BDDL | yes | generated BDDL, placement sampling, a settle check |
| clutter / layout | move non-target objects within their regions | yes | generated BDDL, placement sampling |

The visual factors keep LIBERO's stored initial states, so they stay exactly
paired. The physical ones need new initial states. The generator samples them
with LIBERO's own placement code, lets the scene settle, rejects starts where
anything moved more than a threshold, and saves the accepted states so every
level reuses them.

Episode budget: at 25–40 episodes an hour, 5 levels × 20 initial states ×
5 factors is 500 episodes, about 15–20 hours of machine time. That is an
overnight run or two per factor, with the machine otherwise idle. Twenty
episodes per level still gives 95% intervals about ±20 points wide near 50%,
so the atlas can show large effects and cannot show small ones.

### B. Browser viewer

Static files only: `viewer/dist/` plus a `data/` folder. It needs no server
code, so a Next.js site can serve it from `public/` (or an iframe) under any
path. Data: one packed scene per distinct scene (`data/scenes/<hash>/`:
`scene.json` + meshoptimizer-encoded `meshes.bin` + JPEG textures), and per
episode `meta.json` (instruction, outcome, actions), `poses.bin` (float32 body
poses per step) and `agentview.mp4`.

Size: about 0.3 MB of poses and 0.1–0.3 MB of video per episode. The scene was
23.1 MB raw (9.8 MB gzipped, 250k triangles, mostly the robot and two
42k-triangle bowls). Packed by `viewer/tools/pack-scene.mjs` it is 0.92 MB
(0.78 MB gzipped, 84k triangles), with a mean pixel difference under 1/255
in side-by-side renders (done 2026-12-02). So 500 episodes come to about
200–300 MB, almost all of it poses and video. That
is too much to put in git or in a site repo, so the atlas data for the site
will need hosting (decision for Matías: a release asset, a bucket, or a
subset).

### C. A phone-scanned room (route tested 2026-12-02 with a public scan; see docs/scanning.md)

What the test settled (details and numbers in the README, part C):

- A phone LiDAR scan (GLB) goes into LIBERO as a visual-only mesh, with no
  change to LIBERO's stored initial states (`atlas/room.py`). Gravity
  alignment, scale and wall yaw come from the scan itself.
- Collision from the scan's 5 cm height map as a MuJoCo `hfield` matches the
  scanned surfaces to within about 1 cm where objects land (sofa seat, coffee
  table, armchair). One box per piece of furniture is right for tables and
  38–43 cm too high for seats. RoomPlan's boxes would replace the boxes, not
  the height field.
- Holes in the scan show the sky and decide where the robot can face.

The original plan, kept for reference:

- **Capture:** an iPhone with LiDAR and Apple RoomPlan (or Polycam /
  Scaniverse) gives a textured mesh *and*, with RoomPlan, parametric boxes for
  walls, floor, tables and cabinets. Which phone Matías has decides this.
- **Collision:** MuJoCo collides a mesh geom as its convex hull, so a room
  mesh as one geom would be a solid blob. Use RoomPlan's boxes (or hand-placed
  boxes) for collision, and the scanned mesh as a visual-only geom (group 1, no
  contacts). If there are no boxes, run a convex decomposition (CoACD or
  V-HACD) on a simplified mesh.
- **Integration:** a LIBERO scene XML whose arena is the scanned room. The
  robot and a LIBERO table go on a scanned surface, or a LIBERO table is
  placed inside the room, and the same BDDL objects sit on top. Scale and
  gravity alignment come from the scan, with one manual check against a known
  dimension.
- **Expectation, stated now:** SmolVLA-LIBERO has never seen a real room
  behind the table. LIBERO-Plus found the VLAs it tested (not SmolVLA)
  mostly resilient to background texture changes, but a real room is a larger
  shift, so a near-0% result is likely, and it is itself an atlas point
  ("background: scanned room"). The viewer will render the scan the same way
  as the other scenes.
- **Size:** a phone scan is 20–100 MB; decimate to a few MB for the browser.

## Camera confirmation run, analysis fixed in advance (written 2026-12-06, before it ran)

Run `camera2-7x20x2-fresh`: camera orbit −30, −20, −10, 0, +10, +20, +30° (positive is counter-clockwise seen
from above, the direction of `camera1`), LIBERO initial states 0–19, 2 seeds each from seed base 10000
(seeds 10000–10019 and 11000–11019, used by no earlier run), 280 episodes. Starts 2026-12-06 22:00, stops by
2026-12-07 07:30; at ~100 s an episode it needs ~8 h. Episodes run seed by seed, so a run cut short still has
complete, paired first-seed data at every angle.

- **Primary test:** trend of success over |angle| (scores 0, 1, 2, 3 for 0, 10, 20, 30°, both directions
  together), sign-flip permutation over the 20 initial states, two-sided, α = 0.05. The camera effect counts
  as confirmed only if this is significant and falling.
- **Secondary**, Holm-corrected within each table: every angle against 0°; each direction's own trend; each
  angle against its mirror (−θ vs +θ), which asks whether the effect depends on direction.
- Known confound: at −30° the cabinet on the right sits closer to the middle of the image and covers more of
  the table, though not the bowls or the plate. A direction difference could come from what is in view rather
  than the angle.
- Wilson intervals per level and cluster-bootstrap intervals on differences, as in the earlier runs.

## Camera-robust fine-tuning, analysis fixed in advance (written 2026-12-06, before any training or evaluation)

The atlas found that orbiting the policy camera by 30° drops SmolVLA-LIBERO's success on LIBERO-Spatial task 0
from 70% to 38% (`camera1`; replication `camera2-7x20x2-fresh` runs the night of 2026-12-06). The follow-up
asks whether the failure can be trained away on this laptop: continue fine-tuning the same checkpoint on
LIBERO-Spatial's own demos with the camera moved, then rerun the atlas camera sweep on layouts and seeds that
neither the demos nor any earlier sweep used.

**Data.** LIBERO-Spatial's 500 human demos (10 tasks × 50, `yifengzhu-hf/LIBERO-datasets`), with OpenVLA's
no-op filter (62,153 steps kept of 62,250). Each demo's stored MuJoCo states are replayed in the atlas env
(`atlas/finetune/render.py`) and drawn at 256×256 from 4 camera slots: stock, and three angles drawn one each
from the thirds of −35..+35°, seeded per demo. The camera is moved by the atlas's own `apply_camera`, and the
frames and the 8-D state come from lerobot's `canonical_observation`, so a training frame is what the policy
would be given in that state (a test checks this for the stock slot). Every replayed demo of the first 10 of task 0
reaches a state that passes LIBERO's success check (one, demo 5, fails it again in its last two states as the
bowl settles); render.py records this per demo. Demos 9 mod 10 (50) are held out for
validation loss.

**Arms** (same steps, learning rate, batch, seed; only the images differ; `configs/finetune/`):

| arm | agentview images during fine-tuning |
| --- | --- |
| `render` (primary) | a rendered slot: stock on 25% of samples, otherwise one of the three rotated slots |
| `image` (baseline) | the stock render with a random perspective + affine warp on 75% of samples (no parallax) |
| `stock` (control) | the stock render only: separates "more fine-tuning" from "camera augmentation" |

Training: from `HuggingFaceVLA/smolvla_libero` with its own settings (action expert and state projection
train, vision encoder and language model frozen: 97.5M of 604.9M parameters), its own normalisation statistics,
SmolVLA's flow-matching loss, AdamW (betas 0.9/0.95), learning rate 3e-5 (200 warm-up steps, cosine to 3e-6),
batch 8, 4000 steps (32k samples, about 0.6 passes over the 56k training frames). The learning rate and step
count are a guess sized to one night, not tuned: nothing here was tried at full length before the evaluation.

**Evaluation** (`scripts/finetune/overnight.sh`, `STAGE=eval`): the atlas camera sweep, unchanged
(`scripts/run_sweep.py --factor camera`), at −30, −20, −10, 0, +10, +20, +30°, on LIBERO's stored initial
states 20–39 of task 0 (never used by a sweep; the nearest demo start is 0.16 away in joint and object
positions, while demo starts are a median 0.055 from their nearest neighbour, `results/finetune/heldout_check.json`),
one seed each from base 20000 (seeds 20020–20039, never used), for the stock checkpoint and the `render` arm:
280 episodes, about 7.5 h at the camera1 mean of 96 s per episode. Layouts 20–29 run for both policies before
layouts 30–39, so a night cut short still leaves complete pairs.

- **Primary test:** success of `render` against the stock checkpoint, pooled over the six rotated angles
  (120 paired cells), sign-flip permutation over the 20 initial states, two-sided, α = 0.05
  (`scripts/finetune/compare_policies.py`). "The failure can be fixed (on this task)" is claimed only if this is
  significant and positive.
- **Secondary**, Holm-corrected within each table: each angle, fine-tuned against stock; the |angle| trend
  test of `camera2` within each policy; the difference in slopes (does the fine-tuned policy fall less with
  |angle|, same permutation over states).
- **Cost at the stock view:** the 0° difference with its cluster-bootstrap interval. "No cost at 0°" is
  claimed only if the interval's lower end is above −15 points; otherwise the cost is reported as measured.
- **Controls, if a later night allows:** `image` and `stock` arms on the same 280 cells; `render` against each,
  pooled rotated angles, Holm across the two. Without the `stock` arm, a gain from `render` may come partly from
  more fine-tuning on these demos rather than from seeing moved cameras, and the write-up must say so.
- Reported whatever the outcome, with the training curves (`train.jsonl`, held-out loss per camera slot in
  `val.jsonl`). If training stops before step 4000, the last checkpoint is evaluated and the step is reported.
- Not claimed by any outcome: robustness on other tasks, at angles beyond ±30°, to other camera moves (height,
  distance, tilt), or on a real robot. The training angles (±35°) cover the test angles, so this measures
  robustness inside the trained range on new layouts, not extrapolation.

**Schedule (armed 2026-12-06 12:02 with `scripts/finetune/overnight.sh start`, approved by Matías):** training
2026-12-07 22:00 → 2026-12-08 07:30 (4000 steps, lr 3e-5); evaluation 2026-12-08 22:00 → 2026-12-09 07:30. Both
resume with `resume` if cut short; both wait while any other sweep or training process runs.

**Measured so far (daytime smoke tests, M4 Air 16 GB, niced, other work running, 2026-12-06):**
rendering 13 ms per frame (both cameras at 256×256 plus JPEG), so about 54 min for all 249k frames and about
6 GB on disk; training 3.2 s per step at batch 8 in the first smoke run, and 6.9 s per step in a later one right after
rendering (same settings: contention and heat on the fanless Air; the night should sit nearer the low end, unmeasured);
the first step takes 12 s. Memory: MPS driver 5.0 GB, process peak RSS 2.4 GB, about 7.5 GB in all of the 16 GB.
A policy export is 1.1 GB, a resumable checkpoint 0.6 GB. Estimated night 1 (`STAGE=train`): ~1 h render +
3.6–7.7 h training (4000 steps) + ~10 min validation = 4.8–8.9 h of the 9.5 h window. If it runs out of time it
stops with a checkpoint and an exported policy, and `resume` finishes it the next night. Night 2: the evaluation. Nights 3–4 (optional): the `image`
and `stock` arms and their evaluation.

## Milestones

| | what | done when |
| --- | --- | --- |
| M0 | environment, calibration, vertical slice (lighting: 5 levels × 4 initial states, a repeatability check, the viewer) | **done 2026-12-02** (README has the numbers) |
| M1 | calibration at scale: 50 episodes on the stock task, several seeds per initial state; pick tasks with a stock rate between about 40% and 90%; decimate the exported scene for the web (**done 2026-12-02**) | baseline with an interval |
| M2 | runtime factors: colour, texture, wording, camera; 20 initial states per level | colour **done 2026-12-03** (+ a wording arm), lighting at 20 starts **done 2026-12-05**, camera **done 2026-12-06** (confirmation not significant; one-direction drop); texture, wording next |
| M3 | generated scenes: distractors, layout, size, with sampled and saved initial states | 3 more sweeps |
| M4 | viewer: atlas overview across factors, episode filters, embed test in a Next.js page (local only) | Matías's review |
| M5 | scanned room (C) | one scene, one sweep (route tested with a public scan 2026-12-02; Matías's scan pending) |

## Risks

- **Unsupported platform.** LIBERO on macOS works today only because nothing
  in it needs Linux. A lerobot or robosuite update could break it, so the
  versions stay pinned.
- **MPS repeatability.** The paired design assumes the same seed gives the
  same rollout. Measured in the slice: 4 of 4 repeated episodes gave identical
  actions and outcomes (`results/slice1-repeat/repeatability.json`). That holds
  for this torch/MPS version on this machine and should be re-checked after
  any upgrade.
- **One noise draw per cell.** The policy samples its actions. Initial state 1
  succeeded at stock lighting in the sweep and failed in the calibration,
  which seeded differently. One episode per (initial state, level) cell
  measures one draw, so sweeps from M1 on use several seeds per cell.
- **Layouts dominate.** In the colour run, 2 of 20 stored starts never
  succeeded at stock and 9 always did. A factor measured on 4 starts can
  only be reported per layout; comparisons use a permutation test over
  starts (`scripts/analyse.py`), whose smallest possible p is 2/2^n for n starts (0.125 for 4; at least 6 are needed before p < 0.05 is possible), and about 20 for useful power.
- **Small samples.** At this speed, levels get 10–20 episodes, so intervals
  stay wide. The viewer and README show the intervals and the counts next to
  every rate.
- **Task choice drives the result.** One task's stock rate (see calibration)
  can be far from the suite average. The atlas must name the task and say
  that it is one task.
- **Sim only.** Nothing here says how a real robot behaves.
- **Thermal.** The M4 Air is fanless; long runs slow down. That changes
  timings, not outcomes (the loop is synchronous), so speed numbers are quoted
  only from short runs.
- **Mirrored images.** LIBERO turns robosuite's upside-down render by 180°,
  which mirrors the policy's images left-right (checked against the raw
  render). It matches the training data, but any factor that names a side
  ("the bowl on the left") must account for it.

## Out of reach on 16 GB (honestly)

- 7B VLAs (OpenVLA, OpenVLA-OFT) in bf16, and any CUDA-only quantization.
- Fine-tuning a VLA from scratch or in full. SmolVLA's LIBERO fine-tune was
  trained on GPUs. What fits is a continued, expert-only fine-tune of the
  published checkpoint (about 100M trainable parameters, 3.2 s per batch of 8
  on MPS): a night per run, see "Camera-robust fine-tuning" above.
- LIBERO-Plus-scale sweeps (about 10,000 episodes would take 10–16 days here),
  and GPU-parallel simulation (ManiSkill GPU sim, batched Genesis on CUDA).
- Real-robot validation of anything the atlas shows.
