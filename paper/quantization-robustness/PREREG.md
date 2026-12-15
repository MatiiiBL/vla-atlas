# Pre-registration: does quantising SmolVLA make it more sensitive to camera and lighting shifts?

Written 2026-12-07 (Monday), before any quantised episode exists and before 22:00 that day, when the
camera-robust fine-tune evaluation starts recording the unquantised cells that this plan reuses (block set A).
**The pre-registration is this file as of its last commit before 2026-12-07 22:00 (EST).** Changes after it go under "Amendments" at the end,
dated, with the reason. Once anyone has seen a quantised outcome (W2's smoke and fidelity runs included) or a
block-A reference outcome, the only amendments allowed are:

- recording the SHA of the commit the runs use;
- the contingencies of sections 4, 10 and 11, carried out exactly as written there;
- the number of nights (section 8).

Anything else becomes a reported deviation, and the analysis as written here is still run and reported first.
The queue never changes by a commit: the contingencies act only through `~/vla-atlas-data/qr-skip.txt`,
`~/vla-atlas-data/qr-rerun.txt` and the flag files named in `scripts/qr_chain.sh`. The run checkout's `scripts/qr_chain.sh` and
`scripts/analyze_quant.py` must be identical to the pre-registration commit's (`git diff` empty), and its
`atlas/quantize.py` must differ from `bfcf55a` in no arithmetic.

Machine: the Apple M4 MacBook Air (Mac16,12, 16 GB, macOS 27.2.1) that ran every earlier sweep. Stack, as in
every reference run: lerobot 0.7.0, torch 2.15.0, transformers 5.22.2, mujoco 3.8.1, robosuite 1.4.0, hf-libero
0.1.5, numpy 2.2.6 (the shared venv of the `scope-and-slice` worktree). Task: LIBERO-Spatial task 0 ("pick up
the black bowl between the plate and the ramekin and place it on the plate"), the atlas env
(`atlas/integration.py`), the checkpoint's own settings (replan every step, 10 flow-matching steps, 360×360
cameras), the 280-step limit.

Files: this document; `scripts/analyze_quant.py` (the analysis, run once on the final data, decisions
included); `tests/test_analyze_quant.py` (its tests on synthetic data); `scripts/qr_chain.sh` (the night
queue); `scripts/power_quant.py`, with `power.json` and `power.txt` here (the power and budget simulation).

## 1. Question and hypotheses

Motivation: FPGA and edge deployment run a VLA in low-precision integer arithmetic. Quantisation is usually
judged by accuracy on the training distribution. The question here is whether it also makes the policy more
fragile when the scene shifts, which an in-distribution check would not show.

What the unquantised policy does under these shifts (layouts 0–19; every one of these runs was analysed before
this document):

| run | shift | success, stock → shifted |
| --- | --- | --- |
| `camera1-5x20x2` | camera orbit +20°, +30° | 70% → 40%, 38% (40 episodes per level) |
| `camera2-7x20x2-fresh` | +20°, +30° | 52.5% → 27.5%, 30%; the −20° and −30° views do not drop (67.5%, 60%) |
| `lighting3-3x20x3` | lighting ×0.15, ×1.6 | 70% → 72%, 57% (60 per level) |

The camera drop is the one effect replicated on fresh seeds, and only in the positive direction
(counter-clockwise seen from above). In `camera2` the positive-direction trend has p = 0.006 (Holm 0.012), the
negative p = 0.51, and the pre-registered both-direction trend p = 0.117. The camera shift tested here is
therefore the positive direction.

**Notation.** For an arm a, its *drop* is its success rate at the shifted levels minus its rate at the stock
level, over the same (layout, seed) blocks. The interaction **Δ = drop(compared arm) − drop(control arm)** is
negative when the compared arm loses more under the shift. Δ is in success-rate points.

**H1, primary (two co-primary arms).** Quantisation increases the drop under the camera shift (orbit +20° and
+30° pooled, against 0°): Δ < 0 for **int8** against the unquantised reference (H1a), and for **int4** (H1b).

**H2, secondary.**

- **H2a, H2b:** the same for the lighting shift (×0.15 and ×1.6 pooled, against ×1.0), for int8 and int4.
  - The two lighting levels are pooled on purpose. The test is on the interaction, so the reference's own
    responses to dim and bright light, which go in opposite directions, do not cancel in it.
  - A quantised arm hurt at either level adds to Δ. An effect at only one of the two levels is diluted by half
    (power, section 7).
- **H2c:** int4 increases the camera drop more than int8 does (int8 is the control, int4 the compared arm). The
  two arms differ in bit width and in weight granularity (section 2), so H2c compares the two deployment
  configurations, not bit width alone.

**Descriptive only.** These are estimates with intervals; none is in a test family and none supports a claim:

- **D1 (int8), D2 (int4):** the camera-robust fine-tuned policy (`render`, PLAN.md "Camera-robust fine-tuning"),
  quantised, against its unquantised self. Δ < 0 would mean quantisation erodes its robustness. With 20 blocks
  this has little power (section 7).
- **D3:** the `fp32lin` control (section 2).
- The main effect of quantisation at the stock view.
- Δ at +20° and at +30° separately.

## 2. Arms, frozen here

The quantisation is W2's simulated ("fake") quantisation, `atlas/quantize.py` on branch `MatiiiBL/qr-quantize`.
The arms below are defined by the code of `atlas/quantize.py` at commit `bfcf55a` (2026-12-07 18:51); its
module docstring describes them. That branch's head at
the time of writing, `9c68041`, adds a guard and docstring clarifications but does not change the arithmetic.

The runs must use a commit that meets two conditions:

- its `atlas/quantize.py` computes these four arms exactly as `bfcf55a` does;
- its `scripts/run_sweep.py` imports its own checkout's `atlas` (W2's `c2b58b6`).

The SHA of that commit is recorded by amendment before night 1.

| label | `QUANT` | what it is |
| --- | --- | --- |
| **ref** | `fp32` | the unquantised reference: the checkpoint exactly as lerobot loads it, untouched. W2's "fp32" names the arm, not a dtype: SmolVLA-LIBERO's VLM and action expert are stored and run in bfloat16, and a few small layers (the heads, the expert's cross-attention key/value projections) in float32 |
| **int8** | `w8a8` | int8 weights (symmetric, one scale per output channel) and int8 inputs to every quantised layer (dynamic, one scale per token; the patch-embedding input one scale per image); vision encoder, connector, LLM, action expert and heads |
| **int4** | `w4g32a8` | int4 weights (symmetric, one scale per output channel per group of 32 inputs) and int8 inputs as above; same components |
| fp32lin | `fp32lin` | descriptive control: the quantised layers' code path (float32 matmul of upcast weights) without any rounding |

These choices were made from the code, its docstring and the checkpoint's weight shapes only. W3 did not look at
any fidelity or rollout result of any quantised arm and has not opened W2's fidelity outputs.

- **int8 is `w8a8`, not weight-only `w8`.** An integer accelerator multiplies integer weights by integer
  activations; weight-only int8 still needs a floating-point datapath.
- **int4 is `w4g32a8`.**
  - 4-bit weights are the memory-bound deployment case.
  - Round-to-nearest int4 with one scale per output channel is known to be lossy for transformer language
    models, and an arm at the floor would answer nothing (section 11).
  - Groups of 32 are the conventional small group, and 32 divides every quantised layer's input size here (32,
    320, 480, 768, 960, 1280, 2560, 3072, 12288); 128 does not.
- **Activations are scaled dynamically per token, with no calibration data.** That is what W2 implements.
  - A typical FPGA int8 pipeline instead uses static scales calibrated in advance.
  - Dynamic scaling partly normalises away a global brightness change, so the lighting result is about this
    scheme (section 12).

The fine-tuned arms use the same `QUANT` values on the `render` policy (`~/vla-atlas-data/finetune/runs/
render/policy`). The checkpoint hashes, recorded now, are in Amendment A0.

## 3. Cells: levels, layouts, seeds

**Levels** are the atlas's own.

- Camera (`--factor camera`): 0° (stock), +20°, +30°. The negative camera direction is not run.
- Lighting (`--factor lighting`): ×0.15 and ×1.6. The stock lighting cell is the stock camera cell (below).

**One stock cell.** Every factor's stock level renders the unmodified scene:

- `apply_lighting(1.0)` multiplies every light by exactly 1, and `apply_camera(0)` leaves the agentview camera's
  position and quaternion bit-identical.
- Measured as well: on the 40 cells that `lighting3-3x20x3` (×1.0) and `camera1-5x20x2` (0°) share, every
  episode's stored body poses (`poses.npy`) are byte-identical.

So camera 0° and lighting ×1.0 are one cell for every policy. `analyze_quant.py` keys every stock episode as one
cell, and stops with an error if the same cell was recorded twice with different outcomes.

**Blocks.** A block is one (layout, seed) pair. Within a block every arm runs every level (a paired design).
Seeds follow `run_sweep.py`: seed = `SEED_BASE` + layout (every run here has one repeat).

| block set | layouts (stored initial states of task 0; there are 50) | seeds | reference arm |
| --- | --- | --- | --- |
| **A** | 20–39 | 20020–20039 (base 20000) | **reused**: `camft-stock-a`, `camft-stock-b` (fine-tune evaluation, night of 2026-12-07); for D1/D2, `camft-render-a`, `camft-render-b` |
| **B** | 0–19 | 40000–40019 (base 40000) | run here |
| **C** | 0–39 | 41000–41039 (base 41000) | run here |
| **D** | 0–39 | 42000–42039 (base 42000) | run here |
| **E** (extension) | 0–39 | 43000–43039 (base 43000) | run here |

Seed bases used before:

- 1000 (seeds 1000–8003), 4000 (4000–6019) and 10000 (10000–11019), from every `run.json` under
  `~/vla-atlas-data/runs`;
- 20000 (20020–20039), the fine-tune evaluation's, from its waiter (`scripts/finetune/overnight.sh` at `f29cea0`);
- 50040–50041, from W2's `quant_fidelity.py` and `quant_smoke.sh` (stock scene, layouts 40–41).

Bases 40000–43000 have never been used.

How many blocks each comparison gets:

- **Camera:** every layout 0–39 gets one block per block set: A or B, then C, D, and E if granted. That is
  40 layouts × 3 blocks × 3 levels per arm as planned, or × 4 with E.
- **Lighting:** block sets A and B, 40 layouts × 1 block × 2 levels per arm.
- **Fine-tuned (descriptive):** block set A, 20 × 1 × 3.

## 4. Which earlier runs can serve as the reference arm, and why

What was inspected:

- the four runs named in the task: their `run.json` (config, sessions, commit, versions, machine),
  `episodes.jsonl`, the stored actions (`meta.json`) and body poses (`poses.npy`);
- the code that decides an episode's outcome (`atlas/integration.py`, `atlas/factors.py`, `atlas/sweep.py`,
  `atlas/paths.py`, `scripts/run_sweep.py`, `pyproject.toml`), from each run's commit to `220c220`.

| run | commit (sessions) | layouts × seeds | levels | outcome-code diff to `220c220` |
| --- | --- | --- | --- | --- |
| `camera1-5x20x2` | `697b16e` (1, clean) | 0–19 × 1000+i, 2000+i | 0, 5, 10, 20, 30° | none: `atlas_init_state_id` bookkeeping, `git_state`, the resume log, the camera levels tuple and description, pytest config |
| `camera2-7x20x2-fresh` | `0cb46c6` (2, clean) | 0–19 × 10000+i, 11000+i | ±10, ±20, ±30, 0° | none (as above) |
| `lighting2-5x4x8` | `ee40259` (3; 2 with uncommitted non-code files) | 0–3 × 1000+i … 8000+i | ×0.15, 0.35, 0.6, 1.0, 1.6 | none: the camera factor was added; lighting unchanged |
| `lighting3-3x20x3` | `57fd185` (1, clean) | 0–19 × 1000+i, 2000+i, 3000+i | ×0.15, 1.0, 1.6 | none (as above) |

All four share the machine, the versions, the policy path `~/vla-atlas-data/models/smolvla_libero`,
`n_action_steps` 1 and the 280-step limit.

**Determinism across runs.** Wherever two runs recorded the same cell, the episodes are byte-identical in
`poses.npy` (and identical in actions): 84 of 84 comparisons of a shared cell (68 distinct cells), across
nights, commits and factor code paths.

- `lighting2` and `lighting3` share 36 cells (layouts 0–3, ×0.15/1.0/1.6).
- `lighting3` (×1.0) and `camera1` (0°) share 40.
- `lighting2` (×1.0) and `camera1` (0°) share 8.

`.venv/bin/python scripts/analyze_quant.py --repro RUN_A RUN_B` (from a checkout with the venv link) reproduces these
counts.

An episode is therefore a function of (layout, seed, level, weights, outcome code). Time of night, heat and load
change only how long it takes: `camera2`'s first hours shared the machine with a training run, and failed
episodes took up to 783 s instead of ~155 s. Determinism of the quantised arms is not verified yet; it is
checked in section 9. Determinism while another job loads the machine is not checked; the nights here run alone.

**Verdict.**

- **All four runs are reproducible.** The same code would recreate their cells exactly, and a quantised arm run
  on their cells would be exactly paired with them.
- **None of them is the reference of any test here.**
  - Their results chose the hypothesis (the positive camera direction), so the reference drop on those cells
    was selected for being large: its chance component is negative on average.
  - A quantised arm on the same seeds shares only part of that chance (two camera levels of one seed agree 13
    points more often than two seeds of one layout), so its drop regresses toward the true one.
  - Δ would therefore be biased upward: against H1, and toward "the quantised arm lost less", which is the claim
    a null study is tempted to make.
  - Reusing `camera2`'s cells would save 120 reference episodes (about 3.7 h), not worth a biased test.
  - These runs are used for the power simulation, the time model and the determinism evidence.
- **The fine-tune evaluation's runs are reused for block set A.**
  - They match exactly: layouts 20–39, seeds 20020–20039, camera levels −30…+30 including 0, +20 and +30, one
    repeat. They run from `scripts/finetune/overnight.sh` at `f29cea0`, whose outcome code differs from
    `220c220` only in the bookkeeping above, with the same venv and the same policy-path string.
  - Nobody has seen them: they run the night of 2026-12-07, after this commit.
  - Their `run.json` is checked before use (the waiter's environment cannot be read beforehand).
  - **The reuse holds only if the reuse check passes** (section 9, first in the queue). This commit,
    unquantised, must reproduce 12 of their cells byte-identically in `poses.npy`: 6 from `camft-stock-a`, and 2
    each from `camft-stock-b`, `camft-render-a` and `camft-render-b`. The check is per policy (stock, `render`):
    it fails for a policy if any shared cell of its two pairs differs. A pair with no shared cell (the `camft`
    run was not recorded) does not fail the check; it leaves cells missing.
  - **If the check fails for a policy**, that policy's `camft` runs leave every run list, and block set A's
    reference for it is run here, first in the next night's queue: create the flag file
    `~/vla-atlas-data/qr-flags/rerun-A-ref` (stock) or `rerun-A-render` (`render`). The runs are `qr-camA-ref`
    and `qr-camA-render-ref`: `QUANT=fp32`, layouts 20–39, seed base 20000, levels 0 20 30 (60 episodes each).
  - **If cells of block set A are missing** (a `camft` run unrecorded or cut short), the same flag fills them:
    the rerun records the whole of block set A for that policy, and the cells it shares with the `camft` runs
    must agree (section 11).
  - Both rerun IDs are always in the analysis run lists (sections 5 and 6); a run never started is left out.

## 5. Primary test, exactly

For a compared arm q against a control arm f, on the camera factor, with stock 0°, S = {+20°, +30°} and k = 2:

1. Keep every block (layout i, seed s) that **both** arms recorded at 0°, +20° and +30° (complete blocks).
   Y_a(b, l) is 1 if arm a's episode at block b and level l succeeded.
2. Per block, an integer contrast: **d_b = Σ_{l∈S} (Y_q(b,l) − Y_f(b,l)) − k · (Y_q(b,0°) − Y_f(b,0°))**.
3. Per layout, **T_i = Σ of d_b over the layout's blocks** (layouts are the clusters).
4. Estimate **Δ̂ = Σ_b d_b / (k · n_blocks)**, equal to drop_q − drop_f over the complete blocks.
5. **p**: a two-sided sign-flip permutation over layouts.
   - p = P(|Σ_i ε_i T_i| ≥ |Σ_i T_i|), with each ε_i = ±1 equally likely.
   - It is exact for any number of layouts (the distribution of the signed sum is computed by convolution).
   - It is conservative because the integer sums tie at the observed value. Layouts with T_i = 0 drop out.
6. **Interval**: a 95% percentile cluster bootstrap over layouts (10,000 resamples,
   `numpy.random.default_rng(0)`). It is approximate: it undercovers slightly at these sizes (about 93.5%).
7. **Holm** over the two co-primary tests at α = 0.05.

The size and coverage figures in this section and in "Logit scale" (93.5%, 0.057–0.063) come from a reviewer's
simulations, which are not archived in the repo.

**Logit scale.** A conditional logistic regression, stratified by block, with covariates quantised, shifted and
quantised × shifted. Reported:

- the interaction coefficient, a log ratio of odds ratios;
- its layout-clustered sandwich standard error, and its Wald p (raw, not Holm-adjusted; the measured size is
  0.057–0.063).

If the likelihood has no finite maximum because the interaction coefficient itself diverges (complete
separation), the sign of that divergence is the estimate's sign. A mixed model is not used: the project's
environment has no mixed-model library, and none is installed into it for this.

**Decision rule**, computed by `analyze_quant.py` (field `decision` of each test):

- **Supported** (the quantised arm loses more under the shift): the Holm-adjusted p is below 0.05, Δ̂ < 0,
  **and** the logit-scale estimate has the same sign.
- **No claim**: Holm p < 0.05, but the logit estimate disagrees in sign or cannot be estimated. The direction then
  depends on the scale.
- **"The quantised arm lost less"**: Holm p < 0.05, Δ̂ > 0, and the logit estimate agrees.
  - Exception, the floor flag: if the quantised arm's stock rate is at or below the control's shifted rate on the
    same blocks, the verdict is "floor, not read as robustness" instead.
- **Note on scale**: whenever a significant result's arms also differ at the stock view (the descriptive
  stock-difference sign-flip p is below 0.05), the result carries a note that its size in points depends on the
  scale.
- **Not significant**: everything else.
  - No equivalence ("no meaningful amplification") is claimed at any interval.
  - The report states which extra drops the interval excludes (section 13).

Command, in bash, from the run checkout. The run lists name every primary run; runs never started, or that
never wrote `run.json` (a crash while loading), are left out with `--allow-missing`, and the script lists them
in its output under `missing_runs`. `RUNSHA` is the commit recorded by amendment before night 1.

```sh
RUNSHA=<the SHA from the amendment>; : "${RUNSHA:?}"
PY=.venv/bin/python
G="B1 B2 B3 B4 C1 C2 C3 C4 D1 D2 D3 D4 E1 E2 E3 E4"
REF=camft-stock-a,camft-stock-b,qr-camA-ref$(for g in $G; do printf ',qr-cam%s-ref' $g; done)
INT8=qr-camA-w8a8$(for g in $G; do printf ',qr-cam%s-w8a8' $g; done)
INT4=qr-camA-w4g32a8$(for g in $G; do printf ',qr-cam%s-w4g32a8' $g; done)
M=$HOME/vla-atlas-data/models/smolvla_libero
"$PY" scripts/analyze_quant.py --arm ref=$REF --arm int8=$INT8 --arm int4=$INT4 \
  --quant ref=fp32 --quant int8=w8a8 --quant int4=w4g32a8 --policy ref=$M --policy int8=$M --policy int4=$M \
  --commit int8=$RUNSHA --commit int4=$RUNSHA --allow-missing \
  --test H1a=ref:int8:camera:20,30 --test H1b=ref:int4:camera:20,30 --out results/quant/primary.json
```

If the reuse check failed for the stock policy, `camft-stock-a,camft-stock-b` are removed from `REF`. If an arm
was stopped by the floor stop (section 10), `--floor-stop int8` (or `int4`) is added; its tests then carry
`floor_stop: true` next to the computed verdict.

The script checks every run's `run.json` first, and refuses to run unless all of these hold:

- each arm has one `quant` and one policy, as given, and the quantised arms ran at `RUNSHA` only;
- no session ran with uncommitted outcome code;
- every run has the same task settings, versions and machine record (model, chip, memory, macOS, Python).

The reference arm mixes `f29cea0` (the `camft` runs) and `RUNSHA`; its commits are checked by hand from the
output's `runs` summary. The reuse-check and determinism runs (`qr-repro-*`) are in no arm.

## 6. Secondary tests

These use the same statistic and decision rule, in one family: **Holm over H2a, H2b and H2c at α = 0.05**. A
secondary test with no data leaves the family (`--optional`), and the write-up names it.

```sh
LREF=$REF,qr-lightB1-ref,qr-lightB2-ref,qr-lightA-ref        # lighting stock cells come from the camera runs
LINT8=$INT8,qr-lightB1-w8a8,qr-lightB2-w8a8,qr-lightA-w8a8
LINT4=$INT4,qr-lightB1-w4g32a8,qr-lightB2-w4g32a8,qr-lightA-w4g32a8
"$PY" scripts/analyze_quant.py --arm ref=$LREF --arm int8=$LINT8 --arm int4=$LINT4 \
  --quant ref=fp32 --quant int8=w8a8 --quant int4=w4g32a8 --policy ref=$M --policy int8=$M --policy int4=$M \
  --commit int8=$RUNSHA --commit int4=$RUNSHA --allow-missing --test H2a=ref:int8:lighting:0.15,1.6 --test H2b=ref:int4:lighting:0.15,1.6 \
  --test H2c=int8:int4:camera:20,30 --optional H2a --optional H2b --optional H2c --out results/quant/secondary.json
```

The descriptive comparisons use this command; its `p_holm` and `decision` fields are ignored:

```sh
R=$HOME/vla-atlas-data/finetune/runs/render/policy
"$PY" scripts/analyze_quant.py --arm render-ref=camft-render-a,camft-render-b,qr-camA-render-ref \
  --arm render-int8=qr-camA-render-w8a8 --arm render-int4=qr-camA-render-w4g32a8 \
  --arm ref=camft-stock-a,camft-stock-b,qr-camA-ref --arm fp32lin=qr-camA-fp32lin --allow-missing \
  --quant render-ref=fp32 --quant render-int8=w8a8 --quant render-int4=w4g32a8 --quant ref=fp32 --quant fp32lin=fp32lin \
  --policy render-ref=$R --policy render-int8=$R --policy render-int4=$R --policy ref=$M --policy fp32lin=$M \
  --test D1=render-ref:render-int8:camera:20,30 --test D2=render-ref:render-int4:camera:20,30 \
  --test D3=ref:fp32lin:camera:20,30 --optional D1 --optional D2 --optional D3 --out results/quant/descriptive.json
```

Also descriptive:

- per-arm, per-level rates with Wilson intervals (in every output);
- Δ at +20° and at +30° separately, each on the blocks complete at 0° and that level, by a separate call (never
  added to the primary call, whose Holm family it would change): the primary command with its two `--test`
  replaced by `--test int8-20=ref:int8:camera:20 --test int8-30=ref:int8:camera:30 --test
  int4-20=ref:int4:camera:20 --test int4-30=ref:int4:camera:30 --out results/quant/per-level.json`, its
  `p_holm` and `decision` ignored;
- the stock-view difference.

## 7. Power

The simulation is `scripts/power_quant.py`, with 2,000 simulated experiments per row (`power.json`,
`power.txt`). The test in it is the exact sign-flip above, and a rejection counts only when Δ̂ < 0.

**Reference rates.** They come from the distinct reference cells on layouts 0–19 that the earlier runs recorded:

| level | cells | pooled success |
| --- | --: | --: |
| stock | 120 | 59% |
| +20° | 80 | 34% |
| +30° | 80 | 34% |
| ×0.15 | 80 | 69% |
| ×1.6 | 80 | 49% |

Each layout's rate is shrunk by a Beta prior fitted across the 20 layouts. A simulated layout is one of the 20,
drawn with replacement (layouts 20–39 have no reference data yet).

**Chance shared within an arm.** Within an arm, each level of a block shares the block's chance with probability
c. c is fitted so that the simulated between-seed variance of g = y(+20°) + y(+30°) − 2·y(0°) within a layout
matches the recorded reference blocks, with no model:

- camera: 0.99 over the 80 blocks of `camera1` and `camera2`, which gives c = 0.55;
- lighting: 0.73 in `lighting3`, which gives c = 0.70.

**Chance shared between arms.** Two parameters set how much the quantised arm shares its reference twin's chance:

- ρ: the probability that the quantised arm's block chance is the reference's (a shared seed effect);
- cq: the probability that a quantised episode copies its twin's chance at the same level.

The planning row is **ρ = 0, cq = 0**: no shared chance between arms, the pessimistic case, since quantised
rollouts may diverge from the reference's within a few steps.

**The effect.** It is a logit shift δ at the shifted levels; the table gives the Δ it implies. For scale: the
reference drops about 25 points under the camera shift (59% → 34%), so Δ = −17 means the quantised arm drops
about 42 (to about 17%), roughly halving its success under the shift.

Camera, S = {+20°, +30°}, ρ = 0, cq = 0. Power is shown at α = 0.05 / 0.025; 0.025 is Holm's threshold for
whichever of the two arms is tested first, so read that column.

| design | episodes per arm | Δ ≈ −9 pts | Δ ≈ −17 | Δ ≈ −22.5 | Δ ≈ −26.5 | SE of Δ̂ (pts, no effect) |
| --- | --: | --: | --: | --: | --: | --: |
| 40 layouts × 1 block (minimal, 1 night) | 120 | 0.09 / 0.05 | 0.27 / 0.19 | 0.47 / 0.34 | 0.64 / 0.52 | 11.0 |
| 40 × 2 | 240 | 0.19 / 0.12 | 0.53 / 0.41 | 0.78 / 0.68 | 0.91 / 0.85 | 7.8 |
| **40 × 3 (planned)** | 360 | 0.27 / 0.19 | **0.70 / 0.60** | **0.92 / 0.87** | 0.98 / 0.96 | 6.4 |
| 40 × 4 (extension) | 480 | 0.35 / 0.25 | 0.82 / 0.74 | 0.98 / 0.95 | 1.00 / 0.99 | 5.5 |

**Sensitivity.**

- **More shared chance between arms raises power.** At 40 × 3 and Δ ≈ −17: 0.74 / 0.64 with ρ = 0.5, and
  0.93 / 0.88 with ρ = 0.5, cq = 0.5.
- **A main effect lowers it.** With a concurrent main effect of quantisation (γ = −0.5 on the logit scale at
  every level), the same δ implies a smaller Δ in points, so power at a given δ falls: 0.35 at Δ ≈ −12.8 and
  0.60 at Δ ≈ −16.8 (40 × 3, α = 0.025).
- **Lighting**, 40 layouts × 1 block, S = {×0.15, ×1.6}: 0.36 / 0.25 at Δ ≈ −18 and 0.68 / 0.56 at Δ ≈ −26
  (SE 9.7). Its family has three tests, so its threshold is lower still.
- **The descriptive fine-tuned comparison** (20 × 1) has less power than the minimal design.

**Size.** In every no-effect row, rejections in the H1 direction stay at or below 0.025 at α = 0.05, and
two-sided rejections are 0.029–0.047.

**An independent check** (not archived in the repo). A reviewer built a separate model: a latent probit fitted to the same 80 blocks, with a
coupling for each pair of levels. It gives, at α = 0.05 / 0.025:

- 40 × 2: 0.52 / 0.41 at −17 and 0.79 / 0.69 at −22.5;
- 40 × 1: 0.27 / 0.19 and 0.46 / 0.35.

That is within 0.01 of the table.

**What this means.**

- **The planned design** (40 × 3) has about 60% power for an extra drop of 17 points and about 87% for 22.5
  points, at Holm's 0.025.
- **The extension** (40 × 4) reaches 74% at 17 points.
- **One night** (40 × 1) has even odds only near an extra drop of 26 points.
- **An extra drop below about 10 points is beyond this study.** A null result rules out only large
  amplification, and the write-up says so with the interval.
- **The rule's extra requirement** (the logit sign must agree) is not in the simulation. It removes a few
  rejections near the threshold.

## 8. Sample size and budget

**Time per episode.** It was measured on the two nights the machine ran nothing else (`camera1` and `lighting3`,
380 episodes):

- 44 s for a success and 155 s for a failure (failures run to the 280-step limit);
- under 2 s between episodes, and ~15 s per run to load the policy.

At the reference's rates, an episode at 0° takes ~89 s, at +20°/+30° ~117 s, at ×0.15 ~79 s and at ×1.6 ~101 s.
That is slower than the 60–90 s per episode the task brief assumed, because shifted views fail more often.

Quantising is assumed to add 30 s per run (unmeasured). W2 is measuring the quantised arms' speed, and a
quantised arm that fails more often also runs longer.

**Windows.** A window is 22:00–07:30, of which 9.43 h can start episodes (`run_sweep.py` keeps a 240 s reserve).
Windows are available Tue 2026-12-08, then Thu 2026-12-10 onwards. Mon Dec 7 belongs to the fine-tune
evaluation and Wed Dec 9 to motion-diffusion.

**The queue.** `scripts/qr_chain.sh` (section 9) holds 68 runs and 1,816 episodes, in priority order, plus two
runs of 60 episodes (about 1.8 h each) that run only if flagged (section 4: the reuse check failed, or cells of
block set A are missing). Filled
into the windows in order, the table gives the night after which each stage is complete (`power.json`,
"budget"); the slowdown applies to quantised episodes only:

| stage (cumulative) | 1.0× | 1.15× | 1.5× |
| --- | --- | --- | --- |
| camera 40 × 1 (block sets A + B) | 2 (Thu Dec 10; see below) | 2 | 2 |
| quantised determinism check | 2 | 2 | 2 |
| camera 40 × 2 (+ C) | 3 (Fri Dec 11) | 3 | 3 |
| camera 40 × 3 (+ D) | 4 (Sat Dec 12) | 4 | 5 |
| lighting | 4 | 5 | 6 |
| **planned queue** (+ descriptive arms) | **5 (Sun Dec 13)** | 6 | 7 |
| extension: camera 40 × 4 (+ E) | 6 (Mon Dec 14) | 7 | 8 |
| hours in all | 53.9 | 59.6 | 73.1 |

**Versions.**

- **Minimal version (1 night, Tue Dec 8):** the primary test on what block sets A and B complete that night.
  - The reuse check runs first (12 episodes, about 20 minutes), so block set A counts.
  - At the reference's speed the night then ends, in expectation, inside block set B's last group: 40 layouts
    for int4 and 39 for int8. At 1.15× it ends inside that group's reference run (35 layouts for both).
  - If the reuse check is run from the frozen checkout in the daytime of Tue Dec 8 (section 15; the chain then
    skips it as complete), night 1 completes block sets A and B in expectation at the reference's speed; at
    1.15× it ends with 35 layouts for int4 and 37 for int8.
    Outcome randomness alone makes that hold only about 3 nights in 4 (a plan reviewer's simulation, not
    archived).
  - Block set B runs in groups of five layouts: reference first, then the two quantised arms in alternating
    order. A cut therefore leaves both quantised arms with nearly the same blocks.
  - Power is low (section 7): a one-night result is a pilot-sized answer.
- **Planned version (5 nights: Dec 8, 10, 11, 12, 13):** camera 40 × 3, lighting, and the descriptive arms;
  6 nights if the quantised arms are ~1.15× slower.
- **Extended version (+1–2 nights):** block set E, giving camera 40 × 4.

**Who sets the number of nights.** The coordinator does. Because nobody looks at outcomes before the analysis
(section 10), nights can be added at any time before it without bias. Each addition is recorded as an amendment,
with its reason (machine time, never an outcome), before the night it adds.

## 9. Overnight invocations

One script, `scripts/qr_chain.sh START STOP`, holds the whole queue in priority order. It is launched once per
night, with that night's window.

- **Where it runs:** from the checkout it lives in. That must be a clean worktree at the quantisation commit,
  with `.venv` (a symlink to the project venv).
- **Refusals:** it does not start if the code is dirty, if the arms do not parse, or if the window is malformed.
- **Environment:** it waits for START, then sets `STOP_BY`, `REPEATS=1`, `PYTHONPATH` (this checkout's
  `atlas`) and `HF_HUB_OFFLINE=1`. It keeps summaries out of the repo (`RESULTS_DIR=~/vla-atlas-data/qr-results`,
  `VIEWER_DIR=~/vla-atlas-data/qr-viewer`).

For each run it calls

```sh
RUN_ID=$1 VIEWER_RUNS=$1 FACTOR=$2 LEVELS=$3 INITS=$4 SEED_BASE=$5 QUANT=$6 POLICY_PATH=${7:-} scripts/overnight.sh run now
```

It skips runs already complete and starts nothing within 10 minutes of STOP. A run cut short resumes the next
night (overnight.sh passes `--resume`). `QR_DRY=1` prints the queue.

This document schedules nothing; the coordinator launches each night:

```sh
PY=$HOME/orca/workspaces/vla-atlas/scope-and-slice/.venv/bin/python
nohup "$PY" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i /bin/bash \
  <checkout>/scripts/qr_chain.sh "2026-12-08 22:00" "2026-12-09 07:30" \
  >> $HOME/vla-atlas-data/qr-chain.log 2>&1 < /dev/null &
echo $! > $HOME/vla-atlas-data/qr-chain.pid      # stop: kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)
```

Run every command here in bash (`/bin/bash`), not zsh: zsh does not split `$G` and would build wrong run
lists. The next nights use the same command with `"2026-12-10 22:00" "2026-12-11 07:30"`, `"2026-12-11 22:00"
"2026-12-12 07:30"`, `"2026-12-12 22:00" "2026-12-13 07:30"` and `"2026-12-13 22:00" "2026-12-14 07:30"`
(planned), and the same pattern for any added night. Launch each before its START, on the same evening.

The queue, in order (run ID, factor, levels, layouts, seed base, `QUANT`):

0. **Reuse check:** `qr-repro-stockA` (layouts 20 21 22, levels 0 30), `qr-repro-stockB` (30),
   `qr-repro-renderA` (20, `render` policy) and `qr-repro-renderB` (30, `render`); all `QUANT=fp32`, base
   20000. Then, only if flagged (section 4), `qr-camA-ref` and `qr-camA-render-ref`. The check is read with
   `"$PY" scripts/analyze_quant.py --repro camft-stock-a qr-repro-stockA` (and the other three pairs), which
   prints `"pass": true` when every shared cell is byte-identical in `poses.npy`, and `"pass": false` (exit 1)
   when one differs. A pair with no shared cell, or whose `camft` run has no `episodes.jsonl`, prints
   `"pass": null`: it neither passes nor fails, and its cells are missing (section 4).
1. **Primary, block set A:** `qr-camA-w8a8` and `qr-camA-w4g32a8` (camera 0 20 30, layouts 20–39, base 20000).
2. **Primary, block set B:** layouts 0–19, base 40000, in four groups of five (0–4, 5–9, 10–14, 15–19), runs
   `qr-camB1-…` to `qr-camB4-…`. Each group runs `-ref` first, then the quantised arms in alternating order.
3. **Quantised determinism:** `qr-repro-camA-w8a8` and `qr-repro-camA-w4g32a8` (layout 20, levels 0 30). A
   fresh process must reproduce two cells of each quantised arm, read the same way against `qr-camA-…`. A
   failure is reported; the analysis is unchanged, because the sign-flip test does not assume determinism.
4. **Primary, block sets C and D:** bases 41000 and 42000, each in four groups of ten layouts (0–9, 10–19,
   20–29, 30–39), in the same pattern.
5. **Secondary, lighting (×0.15, ×1.6):** `qr-lightB1-…` and `qr-lightB2-…` (layouts 0–9 and 10–19, base 40000),
   then `qr-lightA-…` (layouts 20–39, base 20000). In each, `-ref` runs first, then the quantised arms.
6. **Descriptive:** `qr-camA-render-w8a8` and `qr-camA-render-w4g32a8` (the `render` policy, block set A), then
   `qr-camA-fp32lin`.
7. **Extension:** block set E, base 43000, like C and D.

While a night runs, no other command line on the machine may contain the text `scripts/run_sweep.py`,
`lerobot_eval`, `lerobot-eval` or `scripts/quant_fidelity.py`. `overnight.sh` waits while one does, and that
includes an agent's shell command that merely mentions it.

`run_sweep.py` starts no episode within 240 s of the stop time, the same reserve for every arm. A quantised
failure that runs slower than 240 s can end a few minutes after 07:30.

## 10. Stopping rules

**Fixed sample, one analysis.**

- **When:** the analysis runs once, after the last night granted to this queue (section 8), on the complete
  blocks that exist then. Any shortfall is reported with its reason.
- **No interim analysis:** before then, nobody computes Δ, compares arms under a shift, or reads any arm's
  per-level success.
- **Allowed looks:** episode counts, crashes, the reuse and determinism checks, and each quantised arm's
  stock-view success rate for the floor stop below.
- **How progress and crashes are checked:** only through `~/vla-atlas-data/qr-chain.log` (run starts and exit
  codes: exit 1 means the run is not complete, either cut by the stop time or crashed), `grep -c .
  ~/vla-atlas-data/runs/RUN/episodes.jsonl`, and the run's `sweep.err` (a crash shows there as a traceback). Never through
  `sweep.log` (one line per episode, with its outcome), `overnight.sh status` (which prints it),
  `~/vla-atlas-data/qr-results/` or `~/vla-atlas-data/qr-viewer/`.

**Floor stop.** After night 1, count each quantised arm's stock-view successes over its recorded night-1 stock
episodes (at least 20), reading nothing else:

```sh
"$PY" -c 'import sys; sys.path.insert(0, "scripts"); import analyze_quant as Q
e = [x for r in sys.argv[1:] for x in Q.read_episodes(Q.Path.home() / "vla-atlas-data/runs" / r) if Q.cell_level(x) == "stock"]
print(sum(bool(x["success"]) for x in e), len(e))' qr-camA-w8a8 qr-camB1-w8a8 qr-camB2-w8a8 qr-camB3-w8a8 qr-camB4-w8a8
```

(and the same with `w4g32a8`; a run not yet started is skipped by leaving it off the list). If the rate is at or
below 34% (the reference's shifted rate in the earlier runs, 54 of 160), the arm has little left to lose under
the shift:

- no further episodes are spent on it: every queue line with its `QUANT` not yet complete (the rest of block
  set B, block sets C, D and E, lighting, the `render` arm, the determinism check) goes into
  `~/vla-atlas-data/qr-skip.txt`, recorded by amendment with the counts;
- its tests run on what exists, with `--floor-stop` (section 5): the output carries `floor_stop: true` next to
  the computed verdict;
- it stays in its Holm families.

**Technical stops.**

- A crash or a dirty tree stops the run (`run_sweep.py` refuses uncommitted outcome code). Nothing is recorded
  for the episode, and the next night resumes it.
- Non-finite actions are not caught by the code. Episodes whose stored actions contain NaN or Inf are counted
  and reported, and stay in as recorded.
- If the same cell crashes twice, the run goes into `qr-skip.txt` (amendment) and the problem goes to the
  coordinator. The cell is missing, its block is incomplete, and the write-up lists it.

Nothing is stopped, extended or rerun because of an outcome, except as above.

## 11. Exclusions and data rules

- **No exclusions by outcome.** No episode is excluded for its outcome. Only complete blocks enter a comparison.
- **Duplicate cells must agree.** This covers a resume, the reuse and determinism checks, and the shared stock
  cell. Otherwise the analysis stops, and the determinism failure is reported before anything else.
- **`run.json` checks, enforced by the script:**
  - one `quant` and one policy per arm, as pre-registered;
  - no session with uncommitted outcome code;
  - the same task settings, versions and machine everywhere.

  A run that fails these is not analysed; it is rerun as `RUN_ID-r2` with the same settings by adding its ID
  to `~/vla-atlas-data/qr-rerun.txt` (amendment), and `RUN_ID-r2` replaces it in the run lists. The
  quantisation commit's SHA (`RUNSHA`) is recorded by amendment before night 1; every quantised run's sessions
  must be at it (`--commit`).
- **macOS:** automatic macOS updates stay off from night 1 until the analysis. If the version changes anyway,
  the runs are not rerun: the analysis adds `--allow-os-change` (the machine check then ignores the macOS
  version, and each run's version is listed), and the write-up reports which nights ran on which version.
- **Reuse check** (section 9, step 0; section 4): if it fails for a policy, that policy's block set A reference
  is rerun here through its flag file, and that policy's `camft` runs are not used.
- **Low-success arms:** the floor flag (section 5) and the floor stop (section 10) are the only special treatment
  of an arm that has lost much of its stock success.

## 12. Known confounds and how the design meets them

- **Selection (seen data in one arm):** avoided. No analysed run is in any test (section 4).
- **Direction chosen from data:** the positive camera direction was found in `camera1` and replicated in
  `camera2`, and it is fixed here, before any quantised data. Nothing is claimed about the negative direction,
  so nothing about quantisation creating fragility where the reference has none.
- **Scale:** a quantised arm that is uniformly worse on a latent or logit scale shows a different drop in
  points with no interaction on that scale.
  - The sign of that artefact depends on the base rates; it can mimic H1 where stock success is high.
  - The decision rule requires the logit-scale estimate to agree in sign, and flags any stock-view difference.
- **Floor:** at +20°/+30° the reference succeeds ~34% of the time. A quantised arm can lose at most that much
  more, and layouts that always fail under the shift contribute nothing.
- **Two changes in one arm:** quantised layers round, *and* the bfloat16 ones switch their matmul to float32
  (the few float32 layers already run in it). The `fp32lin` arm (descriptive, block set A) has the second change
  without the first.
- **What is and is not quantised:**
  - Quantised: the weights and inputs of every Linear and Conv2d of the five components, except `lm_head`.
  - Not quantised: `lm_head`, biases, the attention scores, softmax, the probability-value product, norms,
    embeddings and residuals.
  - The KV cache is not stored quantised, but in the action expert's cross-attention layers it passes through
    quantised key/value projections, so it is rounded to int8 (per token) as their input there.
  - Activation scales are dynamic per token with no calibration, unlike a static-scale FPGA pipeline, and they
    partly normalise away a global change of brightness.
  - The quantisation is simulated in floating point on MPS, not run as integer arithmetic on an FPGA. The result
    is about the precision loss of this scheme.
- **Time, heat and load:** outcomes are deterministic given the cell (84 of 84 shared-cell comparisons
  byte-identical), so
  arms recorded at different hours or nights cannot differ for that reason; only durations change.
- **Code, environment and checkpoint drift:**
  - Guards: the reuse check (12 cells of all four reused runs), the quantised determinism check, the `run.json`
    checks, the recorded checkpoint hashes, `HF_HUB_OFFLINE=1`, and `PYTHONPATH` set to the run checkout (the
    shared venv's editable install points `atlas` at another worktree).
  - The venv is shared by every worktree; nobody installs into it during the study.
  - A macOS update between nights shows in `run.json` ("machine", checked in full) for runs started after it;
    a resumed run keeps its first session's record. `qr_chain.sh` logs the macOS version every night.
- **Common random numbers:** arms share seeds, so their episodes may be correlated. The sign-flip over layout
  totals is valid either way; the correlation changes only power (section 7).
- **Layouts 0–19 informed the camera hypothesis.** They return only with fresh seeds (bases 40000–43000), and the
  interaction is a quantity no earlier run measured. Layouts 20–39 have never been in an analysed sweep.

## 13. What is reported if the result is null

Every test reports:

- Δ̂ with its 95% interval, both arms' per-level rates with Wilson intervals, and their drops;
- the per-layout T_i, the permutation p and the Holm p;
- the logit estimate, the decision and its flags;
- the power this design had (section 7) at the sample actually recorded.

The wording: "no evidence that int8 (int4) quantisation, as simulated here, increases the camera drop; an extra
drop larger than X points is excluded at 95%", X being the interval's lower end. No claim of robustness or
equivalence is made from a null. The null is written up as fully as a positive result.

## 14. What no outcome claims

No outcome supports a claim about:

- other LIBERO tasks or suites, or other models;
- other quantisation schemes than the two frozen here, in particular static, calibrated activation scales;
- integer FPGA execution;
- the negative camera direction, or other camera moves (height, distance, tilt);
- lighting levels other than ×0.15 and ×1.6;
- a real robot.

## 15. Open before night 1

- **W2: the commit the runs use.** It must contain `c2b58b6` and compute the four arms of section 2 as `bfcf55a`
  does; its SHA goes into an amendment. The runs need a clean worktree at that commit, with this branch's
  `scripts/qr_chain.sh` and `scripts/analyze_quant.py`, and a `.venv` symlink.
- **The fine-tune evaluation of 2026-12-07** must record `camft-stock-a/b` and `camft-render-a/b`. Anything left
  unrecorded in block set A is filled as in section 4.
- **A smoke test of the frozen checkout**, by W2 or W4, not W3: one episode per arm (`w8a8`, `w4g32a8`,
  `fp32lin`, and `fp32` on the `render` policy) with the chain's environment (`HF_HUB_OFFLINE=1`, `PYTHONPATH` set
  to the checkout), under `nice -n 15`, on a cell outside the study (layout 45, lighting 1.0, seed base 50000),
  reading only exit codes. W2's smoke runs do not cover `w4g32a8` or `fp32lin`.
- **Optional, recommended:** the reuse check (queue step 0, 12 episodes, about 22 minutes) from the frozen
  checkout in the daytime of Tue Dec 8, with no other policy process on the machine, not by W3. In bash, from
  the checkout:

  ```sh
  E="REPEATS=1 PYTHONPATH=$PWD HF_HUB_OFFLINE=1 VIEWER_DIR=$HOME/vla-atlas-data/qr-viewer RESULTS_DIR=$HOME/vla-atlas-data/qr-results FACTOR=camera LEVELS='0 30' SEED_BASE=20000 QUANT=fp32"
  R=$HOME/vla-atlas-data/finetune/runs/render/policy
  eval "$E RUN_ID=qr-repro-stockA VIEWER_RUNS=qr-repro-stockA INITS='20 21 22' nice -n 15 scripts/overnight.sh run now"
  eval "$E RUN_ID=qr-repro-stockB VIEWER_RUNS=qr-repro-stockB INITS=30 nice -n 15 scripts/overnight.sh run now"
  eval "$E RUN_ID=qr-repro-renderA VIEWER_RUNS=qr-repro-renderA INITS=20 POLICY_PATH=$R nice -n 15 scripts/overnight.sh run now"
  eval "$E RUN_ID=qr-repro-renderB VIEWER_RUNS=qr-repro-renderB INITS=30 POLICY_PATH=$R nice -n 15 scripts/overnight.sh run now"
  ```

  The chain then skips them as complete (section 8).
- **The coordinator** schedules the nights and fixes their number (section 8).

## Amendments

**A0 (2026-12-07, with the pre-registration).** Checkpoint hashes: every file of both policy directories is in
`checkpoints.sha256` here (`shasum -a 256 -c` from the home directory checks it). The weights
(`model.safetensors`):

- stock, `~/vla-atlas-data/models/smolvla_libero`:
  `71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f`;
- fine-tuned, `~/vla-atlas-data/finetune/runs/render/policy`:
  `f1a132f0c0f609445f88ca951fc12bcc63f5212de080cfea2f8b2d2446aefe0f`.
