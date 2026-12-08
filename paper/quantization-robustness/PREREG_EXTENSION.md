# Extension to the quantisation × shift pre-registration

**Status: ADOPTED (E1, E2 and E3) by Matías on 2026-12-07; see Approval at the end.** Originally proposed: Drafted 2026-12-07 (Monday evening) by W3 and revised the same evening after
an adversarial review (revision notes at the end). Nothing here is part of the study until Matías approves it.
The approval, with its date, is recorded at the end. Until then, nobody runs any of it on the study's data.

Relation to `PREREG.md`:

- This document does not change `PREREG.md`, its frozen files (`scripts/analyze_quant.py`, `scripts/qr_chain.sh`,
  `scripts/power_quant.py` and their outputs), its queue, its run lists, its families or its decisions.
- Every test here is in its own Holm family (F-E1, F-E2, F-E3), separate from the primary family (H1a, H1b), from
  the secondary family (H2a–H2c) and from each other.

**Deadline for approval: before the floor-stop count is run, which can happen from Wed 2026-12-09 07:30**, after
night 1.

- **Why a deadline.** Each item reads, or is compared against, arms of the frozen study. If the decision to
  adopt an item depended on anything already seen of those arms, the chance component of the shared arms would be
  selected along with it, and the item's test would be biased.
- **Why that date.** The floor stop (PREREG section 10) is the first look at study outcomes: each quantised arm's
  stock-view success, which enters every Δ here. The primary analysis comes much later.
- **Approval terms.** Approval must be of the design exactly as written here, or of a revision committed before
  the deadline.
- **What happens after the deadline.** An item approved after it is reported as exploratory (E1). Alternatively
  (E2, E3), it is run on fresh blocks with its own reference: new seed bases, about twice the cost.

| item | what it adds | cost | family |
| --- | --- | --- | --- |
| **E1** failure categories | whether any extra drop under the shift happens before or after the robot lifts the bowl | **cheap**: analysis only, no new logging, no nights | F-E1: 4 tests |
| **E2** FPGA number formats | fixed point Q*m*.*n* with saturation, and block floating point, as extra arms | **needs nights**: 1 (minimal) to 3 (full), plus W2's implementation | F-E2: 2 tests |
| **E3** "real" activation quantisation | (a) what `w8a8` is and is not; (b) static, calibrated activation scales as an extra arm | (a) **cheap**: done here; (b) **needs nights**: 1 to 2 | F-E3: 2 tests |

Files added with this proposal:

- `scripts/failure_modes.py`, the classifier and the category family:
  - version 1 in commit `e7cf2ab` (2026-12-07 20:44);
  - version 2 in commit `8525618` (21:05);
  - both were committed before any study episode was recorded. The first, `camft-stock-a` and `-b`, are due from
    22:00 that night.
- `scripts/extension_e1.py`: E1's fixed family, with the primary's run checks.
- `scripts/e1_validation_sample.py`: the blind validation sample.
- `tests/test_failure_modes.py` and `tests/test_extension_e1.py`: synthetic trajectories and runs only.
- `scripts/power_extension.py`, and `power_extension.json` in this folder: E1 power and the E3 integer check.

## E1. Failure categories (cheap: analysis only)

### What is recorded, and what is needed

Every run of the study records the following per episode, through `atlas/sweep.py`. The code is the same at
`f29cea0` (the fine-tune evaluation's commit, which records block set A's reference) and on W2's branch.

- `poses.npy`, float32 (T+1, 38, 7): every body's world position and quaternion, at reset and after every
  step.
  - The 38 bodies include the end effector (`gripper0_eef`), both fingertips (`gripper0_finger_joint1_tip`,
    `…joint2_tip`) and the target bowl (`akita_black_bowl_1_main`, the task's goal object per its BDDL).
  - They also include the other bowl, the plate, the ramekin and the cookies.
  - Names are in the run's `scene/scene.json`.
- `meta.json`: the success flag, the step of first success, the number of steps, and every action rounded to 4
  decimals, including the gripper command.
- `episodes.jsonl`: the same, without the actions.
- `agentview.mp4`: the frames the policy saw from the third-person camera.

Not recorded: joint angles, contacts, the success predicate per step, the wrist-camera frames, and the
proprioceptive state given to the policy.

The classifier needs three signals, and all three are in `poses.npy`:

- the end-effector trajectory;
- the gripper opening (the fingertip distance);
- the object poses.

**No logging change is proposed.** A contact log (finger geoms against object geoms) would make grasp detection
more direct. It could be written read-only after each step, without touching the RNG, so fp32 output would stay
byte-identical. Two reasons against it:

- Block set A's reference (`camft-*`, recorded at `f29cea0`) would not have it, so a test could not use it on
  every block.
- E1's family does not need grasp detection at all (see below).

### The classifier (deterministic, committed before any study episode exists)

`scripts/failure_modes.py`, version 2. A failed episode gets the first category whose rule applies:

| category | phase | rule |
| --- | --- | --- |
| `lift_no_place` | after the lift | the target bowl was **lifted**: its origin stayed ≥ 2 cm above its height at reset for ≥ 10 consecutive steps (0.5 s) |
| `wrong_object` | no lift | a non-target movable object (the other bowl, the ramekin, the cookies) was lifted, or the first gripper closure in reach of any movable object was nearest a non-target one |
| `grasp_miss` | no lift | some gripper closure was in reach of the target bowl |
| `freeze` | no lift | over the last 100 steps (5 s), the end effector stayed within 4 cm of its mean position |
| `drift` | no lift | everything else |

The terms in the rules mean:

- **Closure:** a step at which the fingertip distance falls below 6 cm. Open is about 9.7 cm; closed is 1.8–2.4
  cm.
- **In reach:** the end effector is within 14 cm horizontally of the object's origin, and between 3 cm below and
  10 cm above it.
- **End state** (descriptive) of a `lift_no_place` episode, from where the bowl is at the last step:
  - `held`: still ≥ 2 cm up;
  - `on_plate`: within 10 cm of the plate's origin, but not meeting LIBERO's `On`, which needs it within 3 cm of
    the plate's centre;
  - `elsewhere`: anything else.
- **`stalled`:** the freeze condition, also reported for every failure.

**Where the thresholds come from.** They come from the scene's geometry and from the stock policy's earlier
runs: `camera1-5x20x2`, `camera2-7x20x2-fresh`, `lighting2-5x4x8` and `lighting3-3x20x3`. Those runs were
already analysed and are in no test of the study. In them:

- successful grasps close 3.5–8.9 cm from the bowl's origin and 0.4–4.8 cm above it;
- successful episodes lift the bowl at least 3.7 cm;
- the closures of failed grasps fall up to 13.2 cm from the bowl's origin.

**Version 2.** The adversarial review inspected those old runs (poses and video frames) and found two systematic
errors in version 1, which version 2 fixes:

- Near-miss grasps 10–13 cm from the bowl had been labelled `drift` or `freeze`. Version 2 widens the reach from
  10 to 14 cm.
- Bowls that were only tipped or bumped for a few steps had been labelled `lift_no_place`. Version 2 adds the
  10-step requirement.

**What the family depends on, and what it does not.**

- The split between `lift_no_place` and the four no-lift categories depends only on the lift rule: no reach and
  no closure threshold.
- The split among the four no-lift categories does depend on reach. Near misses can fall between the target and
  a neighbouring object (the ramekin sits 9–17 cm from the bowl). That split is therefore descriptive only.

**Tests.** `tests/test_failure_modes.py` (15 tests) builds synthetic trajectories for every category. It covers:

- the priority order;
- the lift threshold and the 10-step rule (a tipped bowl);
- the reach requirement (a near miss at 12 cm, and no reach at 21 cm);
- the end states and the phase;
- determinism;
- the category family, including Σ_c Δ_c = −Δ.

`tests/test_extension_e1.py` (4 tests) covers:

- the family of four;
- the descriptive rows;
- the run checks;
- the error for a family test with no block;
- the validation sample: balanced, without labels, reproducible.

**Applied, thresholds fixed, to the stock policy's earlier runs** (layouts 0–19, seen data, descriptive only):

| level (`camera1` + `camera2`, 80 episodes each) | success | lift_no_place (held / on_plate / elsewhere) | no_lift | of which grasp_miss | wrong_object | freeze, drift |
| --- | --: | --: | --: | --: | --: | --: |
| stock | 49 | 2 (0 / 0 / 2) | 29 | 28 | 1 | 0 |
| +20° | 27 | 18 (7 / 8 / 3) | 35 | 35 | 0 | 0 |
| +30° | 27 | 19 (11 / 1 / 7) | 34 | 34 | 0 | 0 |

`lighting3` (60 episodes per level), stock / ×0.15 / ×1.6:

| | stock | ×0.15 | ×1.6 |
| --- | --: | --: | --: |
| success | 42 | 43 | 34 |
| lift_no_place | 2 | 9 | 2 |
| no_lift (all grasp_miss) | 16 | 8 | 24 |

`lighting2-5x4x8` has 6 `wrong_object` episodes. These are closures near the cookie box, and they may be near
misses at the bowl.

**Reading the stock policy's camera drop** (success 61% → 34%):

- About three quarters of the drop is failures after the lift: the bowl is carried, then held, set down off the
  plate's centre, or dropped. That is +20 points of `lift_no_place`.
- About a quarter is failures before any lift: +7 points of `no_lift`, all grasp misses.
- Lighting ×1.6 moves the drop the other way, into grasp misses.

**Validation before adoption** (about 30 minutes of a person's time, before the deadline):

1. **The sample.** 40 failed episodes from `camera1`, `camera2` and `lighting3` (seen data, not the study):
   20 that the classifier labels `lift_no_place` and 20 that it labels `no_lift`. Each half is drawn at random,
   seed 0.
   - `scripts/e1_validation_sample.py --key KEYFILE` prints the list, shuffled, without labels.
   - It writes the labels to `KEYFILE`, which the labeller opens only afterwards.
2. **Labelling.** A person who has not seen the labels watches each `agentview.mp4` and marks one of:
   - "the bowl was carried (lifted off the table and held)";
   - "never carried".
   They also mark, as a descriptive label, "closed the gripper at the bowl" or "other".
3. **Rule.** If Cohen's κ on the carried / never-carried split is below 0.8, the lift rule is revised on these
   old runs only, re-committed and re-validated, before the deadline.

### Hypotheses and family F-E1

**The effect measured.** For a category c, Δ_c is:

- the quantised arm's change in the rate of c, from stock to the shift ([rate_c(shift) − rate_c(stock)]),
- minus the same change for the reference,
- over the primary test's complete blocks.

Rates are over all episodes. So Δ_lift_no_place + Δ_no_lift = −Δ, where Δ is the primary's success interaction.
Δ_c > 0 means the quantised arm gains more of that failure under the shift.

**The tests:**

- **E1a / E1b:** for int8 / int4 against the reference, camera +20°/+30° pooled against 0°:
  Δ_lift_no_place ≠ 0.
- **E1c / E1d:** the same for Δ_no_lift.
- **Test:** the primary test's statistic on the phase indicator, two-sided: a sign flip over layout totals,
  exact, with a cluster-bootstrap interval.

**Family:**

- **F-E1 = {E1a, E1b, E1c, E1d}, Holm at α = 0.05.**
- Within an arm the two tests are dependent (they add up to −Δ). Holm is valid under any dependence.

**Reading:**

- "More c under the shift in the quantised arm" when the Holm-adjusted p < 0.05 and Δ_c > 0.
- "Less c" when the Holm-adjusted p < 0.05 and Δ_c < 0.
- A floor-stopped arm (PREREG section 10) carries `floor_stop: true` on its tests, as in the primary.

**Descriptive only** (reported, no test decision):

- the four no-lift categories (`grasp_miss`, `wrong_object`, `freeze`, `drift`), with the same Δ_c;
- the end states of `lift_no_place`, as counts per arm and level.

**Independence from the primary.** E1 has no bearing on H1 or H2 and is read whatever H1's result. Each of E1's
two components can be significant while their sum (H1) is not, and the reverse.

**The command.** Run it in bash from the analysis checkout, after the primary analysis. `RUNSHA`, `PY`, `REF`,
`INT8` and `INT4` must be set exactly as in PREREG section 5.

```sh
"$PY" scripts/extension_e1.py --ref $REF --int8 $INT8 --int4 $INT4 --commit $RUNSHA \
  --policy $HOME/vla-atlas-data/models/smolvla_libero --allow-missing --out results/quant/extension_e1.json
```

- If the primary had `--floor-stop int8` (or `int4`), add it here too.
- The script refuses to run when a run fails the primary's `run.json` checks. It reuses `check_runs` from
  `analyze_quant.py` (same quant, policy, commit, settings, versions and machine).
- It also refuses to run when any family test has no complete block.

**Sample size and power.** E1 uses the primary design's blocks and adds nothing. The power simulation is
`scripts/power_extension.py`, with 2,000 experiments per cell.

- **The model is conservative.** Episodes are independent draws over success, `lift_no_place` and `no_lift`,
  with the pooled fp32 rates above. Ignoring the shared chance within a block overstates the contrast's variance.
- **The effect:** the quantised arm's probability of success at each shifted level is lowered by δ (absolute)
  and that of one phase is raised by δ, so Δ_c = δ.
- **The table** gives power with Δ_c > 0, at α = 0.0125 (Holm's first step over four tests) / 0.05.

| design | lift_no_place, Δ_c = 17 pts | lift_no_place, 22.5 | no_lift, 17 | no_lift, 22.5 |
| --- | --: | --: | --: | --: |
| 40 × 1 | 0.28 / 0.48 | 0.49 / 0.73 | 0.08 / 0.20 | 0.16 / 0.34 |
| 40 × 2 | 0.61 / 0.80 | 0.87 / 0.96 | 0.20 / 0.39 | 0.40 / 0.64 |
| **40 × 3 (the planned primary design)** | **0.83 / 0.94** | **0.98 / > 0.99** | **0.34 / 0.57** | **0.61 / 0.80** |

- **Size with no effect:** at most 0.005 / 0.023 in the positive direction.
- **Why `lift_no_place` has more power.** Its stock rate is low (2 of 80), so its variance at stock is small.

**Compute.** Classifying about 1,800 episodes reads their `poses.npy` (100–300 KB each). It takes well under a
minute on a laptop, and needs no policy and no night.

**Rule during the nights:** nobody classifies any study episode before the primary analysis. Categories reveal
outcomes (PREREG section 10).

## E2. FPGA number formats as extra arms (needs nights)

### Arms

All arms quantise the same components and layers as `w8a8` (PREREG section 2). Each needs new code in
`atlas/quantize.py` (W2), with unit tests showing that the four frozen arms (`fp32`, `w8a8`, `w4g32a8`,
`fp32lin`) compute exactly as before.

**`fx8`: fixed point, 8 bits, symmetric saturation.** In HLS terms, Q*m*.*n* is
`ap_fixed<8, m+1, AP_RND_CONV, AP_SAT_SYM>`, because the integer width counts the sign bit.

- Every weight tensor and every layer input is signed 8-bit Q*m*.*n* (m + n = 7).
- There is one binary point per tensor, which is a power-of-two scale.
- For weights, m is the smallest that holds max |W|, so nothing clips.
- For inputs, m comes from the largest |x| seen per layer over the calibration set:
  - The set is stock-scene observations from cells outside the study: layouts 40–49, seed base 50000,
    the unquantised policy, 10 episodes.
  - Values beyond the range saturate at ±127 units. `AP_SAT_SYM` is chosen to match the study's clamp, not
    `AP_SAT`'s −128.
- Rounding is round-half-to-even and accumulation is exact (int32). Outputs are dequantised as in `w8a8`.

**`bfp8`: block floating point, 8-bit integer elements, blocks of 32 (the MXINT8-like case).**

- Each block of 32 consecutive values along the reduction axis shares one power-of-two scale (an 8-bit
  exponent). For the patch-embedding convolution, the reduction axis is the flattened (channel, kernel row,
  kernel column) axis.
- The shared exponent is rounded up: e = ⌈log2(max |block| / 127)⌉. The block maximum therefore never clips,
  as with W2's `p2`. OCP MX's rule, ⌊log2 max⌋ minus the element's maximum exponent, can clip the block
  maximum.
- Elements are rounded half-to-even and clamped at ±127.
- Weight blocks are fixed. Input blocks get their exponent from the block's own maximum at run time, as BFP
  hardware does.

**Optional, not in the default family: `bfp4`.** This is a 4-bit integer BFP: elements in [−7, 7], blocks of 32,
the same exponent rule, for the memory-bound case. It is not an OCP MX format: MXFP4's elements are FP4
(E2M1), not integers.

**How the formats relate to `w8a8`.**

- `fx8` differs from `w8a8` in three ways: it uses one scale per tensor (not per channel or per token), the scale
  is a power of two, and its input scales are static.
- `bfp8` is close to `w8a8` with power-of-two scales and groups of 32 on both operands.
- W2's grammar already has power-of-two scales (`p2`), per-tensor activation scales (`a8t`) and weight groups
  (`gN`). It does not have static activation scales or input groups.

**The floor gate stops an arm that cannot answer the question,** using outcomes that carry no shift information.

- **What it runs:** 20 stock-scene episodes per arm, on cells outside the study and outside the calibration and
  W2's smoke cells: layouts 40–49 × seed bases 51000 and 52000.
- **Its rule:** if at most 6 of 20 succeed (30%), the format is dropped and reported as broken. That is the
  floor rule of PREREG section 10: at or below 34%.
- **When it runs:** the calibration and the gates run at the start of the first extension night, and are
  included in the hours below. The extension chain skips a format's runs by itself when its gate fails. The
  coordinator may instead allow both as daytime pilots, under `nice -n 15`.

### Hypotheses and family F-E2

- **E2a:** `fx8` increases the camera drop (+20°/+30° pooled, against 0°) relative to the reference: Δ < 0.
- **E2b:** the same for `bfp8`.
- **Test and decision rule:** exactly as PREREG section 5. The analysis uses the frozen
  `scripts/analyze_quant.py` with new arm labels, `--quant fx8` / `bfp8`, and `--commit` for the extension commit.
- **Family:** **F-E2 = {E2a, E2b}, Holm at α = 0.05.** A format dropped by the gate leaves the family and is
  reported as such. `bfp4`, if run, is descriptive.
- **Descriptive:** each format against `w8a8` (does the FPGA format behave like the study's int8?).

### Cells, sample size, compute

**The cells.** The new arms run on the study's block sets that have a reference arm: A (layouts 20–39,
`camft-stock`), B, C and D. They use the same seeds and the camera levels 0, +20 and +30. Run IDs follow the
frozen pattern (`qr-camA-fx8`, `qr-camB1-fx8`, …).

**Time per item,** at the reference's speed (PREREG section 8: 89 s at 0°, 117 s at +20°/+30°):

| item | hours |
| --- | --: |
| 40 camera blocks for one arm: 40 × (89 + 117 + 117) s | 3.59 |
| 40 lighting blocks (×0.15, ×1.6) for one arm: 40 × (79 + 101) s | 2.00 |
| one gate: 20 × ~100 s | 0.56 |
| the calibration: 10 × 89 s | 0.25 |

A night has 9.43 h. The table includes both gates and the calibration.

| version | cells per format | hours, 2 formats (1.0× / 1.15×) | nights (1.0× / 1.15×) | power per test at Δ = −17 / −22.5 (α = 0.025, Holm's first step) |
| --- | --- | --: | --: | --: |
| minimal | camera 40 × 1 (A + B) | 8.5 / 9.8 | 1 / 2 | 0.19 / 0.34 |
| middle | camera 40 × 2 (+ C) | 15.7 / 18.1 | 2 / 2 | 0.41 / 0.68 |
| **full** | camera 40 × 3 (+ D) | 22.9 / 26.3 | 3 / 3 | **0.60 / 0.87** |

- **Power** is from `power.json`, the primary's model. The control arm's variability is the same here.
- **Lighting** adds 2.0 h per format.
- **At 1.15×,** the minimal version overruns one night by about 0.4 h. The runs are cut at the stop time, so the
  rest moves to a second night.
- **W2's daytime work:** the two formats, the calibration code and the tests.

### When: after the frozen plan

Nothing in the statistics requires E2 to wait:

- the extension's arms are new;
- each episode is a deterministic function of its cell, so it does not matter on which night it is recorded;
- its family is separate.

Even so, the recommendation is **nights after the frozen queue's: Mon Dec 14 onward**, after block set E if the
coordinator grants it. There are three reasons:

1. The frozen queue keeps priority. A night given to E2 within the frozen plan would delay the primary result by
   a night.
2. The arms need code and tests before any night, which takes days anyway.
3. The frozen queue cannot carry them. Its queue changes only through the skip and flag files (PREREG, header),
   so the extension needs its own queue script (`qr_chain_ext.sh`, with the same structure and its own run
   lists).

**Commits and the machine.**

- The extension runs from its own commit. The analysis checks its arms with `--commit` against that SHA, and the
  frozen arms against `RUNSHA`.
- The venv, versions and machine must stay as they are (PREREG section 11). No package may be updated before or
  during the extension nights.

## E3. "Real" activation quantisation

### (a) What `w8a8` already does, against an integer kernel (cheap: done here)

`w8a8` (W2's `atlas/quantize.py` at `bfcf55a`) is real W8A8 quantisation of every Linear and Conv2d:

- **Inputs:** every input is rounded to int8 per token, with a dynamic, symmetric scale of max |x| / 127 per
  row and round-half-to-even. The patch-embedding input gets one scale per image.
- **Weights:** int8, per output channel.
- **The product:** the matmul of the two rounded operands runs in float32, and the result is cast back to the
  layer's dtype (bf16).

**The numerical check** (`scripts/power_extension.py`, E3). On random tensors at the model's layer sizes
(inputs 768 to 12288 wide, with outlier channels), the float32 product was compared with the exact integer
accumulation times the two scales. The check uses numpy on the CPU. It tests the arithmetic claim, not W2's code
on MPS; W2's tests cover the code.

- **Realistic magnitudes** (accumulators up to 1.4 × 10⁵): the float32 result is within 0.03–0.46 units of the
  integer accumulator, a relative error ≤ 4.4 × 10⁻⁶.
- **The worst case** (k = 12288, every product 127 × 127 with the same sign): the accumulator is 1.98 × 10⁸,
  beyond 2²⁴, where float32 no longer holds every integer. The error is 7,181 units, a relative error of
  3.6 × 10⁻⁵.
- **Overflow:** an int32 accumulator cannot overflow here: |sum| ≤ 12288 × 127² ≈ 1.98 × 10⁸ < 2³¹.

So, per layer, `w8a8` computes what an int8 × int8 → int32 kernel with float dequantisation would. The
difference is float32 summation error, which in the worst case is about 50 times smaller than the bf16 rounding
the output gets next (relative 2⁻⁹ ≈ 2 × 10⁻³).

What it does not do, and an integer-only FPGA pipeline usually would:

| | `w8a8` here | typical integer FPGA pipeline |
| --- | --- | --- |
| activation scales | dynamic, per token, computed at run time | static, per tensor, calibrated in advance (no run-time max reduction) |
| scale arithmetic | float multiply | often power-of-two shifts (`p2` exists in W2's grammar) |
| rounding and overflow | round-half-to-even, clamp at ±127 | often truncation, and wrap-around unless saturation is configured (HLS defaults `AP_TRN`, `AP_WRAP`) |
| attention QKᵀ and PV, softmax | bf16/float | integer or fixed point, or a float side unit |
| norms, SiLU/GELU, residual stream, rotary | bf16/float | fixed point, or LUT approximations |
| KV cache storage | bf16 (the expert's k/v projections round their inputs to int8) | int8 or fixed point |
| layer outputs | dequantised, bf16 | requantised to int8 for the next layer |
| speed, memory, energy | not simulated | the point of the exercise |

The next quantised layer rounds its own input to int8 anyway, so requantising outputs would change little by
itself. The large departures are the static scales and the float operations in between.

### (b) Static activation scales as an extra arm (needs nights)

**Arm `w8a8s`.** This is `w8a8` with static, per-tensor input scales and saturation.

- Each scale is the largest |x| per layer over the same calibration set as `fx8`: stock scene, layouts 40–49,
  the unquantised policy.
- It isolates the single most FPGA-typical change from the study's int8. `fx8` (E2) then adds per-tensor,
  power-of-two weights.

**The mechanism.** A dynamic per-token scale adapts to each token's range; a static scale cannot.

- Under a shift, a static scale either saturates inputs that exceed the stock range, or wastes integer levels
  when inputs shrink.
- Where this can happen:
  - **Not at the image input.** The patch-embedding input is pixels in [−1, 1], so brighter images cannot exceed
    a stock-calibrated maximum by much.
  - **Not after the norms.** Most other inputs follow a LayerNorm or RMSNorm, which removes a global scale.
  - **The remaining candidates** are inputs that follow no norm: the MLP down-projections (after the activation
    function), the attention output projections, and the vision-to-language connector. There, outlier
    magnitudes can move with the scene.
- The direction is therefore uncertain, and the tests are two-sided, with a directional reading as in the
  primary.

**A cheap check before approval (for W2, if the coordinator allows a tiny daytime pilot).** Record the
unquantised policy's per-layer input maxima on layouts 40 and 41 (seed base 50000), at lighting ×1.0, ×0.15 and
×1.6 and camera +30°, for the first 50 steps (a few minutes under `nice -n 15`). The test is whether any input
leaves the stock range by more than 10%. If none does, E3 (b) is unlikely to show anything and need not be run.

**Hypotheses:**

- **E3a:** `w8a8s` changes the lighting drop (×0.15 and ×1.6 pooled, against ×1.0) relative to `w8a8`:
  Δ ≠ 0, with `w8a8` as the control and `w8a8s` as the compared arm.
- **E3b:** the same for the camera shift (+20°/+30°).
- **Family:** **F-E3 = {E3a, E3b}, Holm at α = 0.05.** The test and decision rule are as in PREREG section 5.
  The same floor gate as E2 applies.
- **Descriptive:** `w8a8s` against the reference.

| version | cells for `w8a8s` | hours (1.0× / 1.15×) | nights | power, E3a lighting / E3b camera (α = 0.025) |
| --- | --- | --: | --: | --: |
| minimal | lighting 40 × 1 (A + B) + camera 40 × 1 | 6.1 / 7.1 | 1 | 0.25 at −17.7, 0.56 at −26.4 / 0.19 at −17 |
| **full** | lighting 40 × 1 + camera 40 × 3 | 13.3 / 15.3 | 2 | 0.25, 0.56 / **0.60** at −17, 0.87 at −22.5 |

- **Why E3a stays at 40 × 1.** The `w8a8` lighting control exists only on block sets A and B (frozen queue,
  step 5). E3a can grow only if `w8a8` also gets more lighting blocks (2.0 h per 40 blocks).
- **What the hours include:** the 20-episode gate. Add 0.25 h for the calibration if E3 runs without E2.

**A fully integer arm** (quantised attention, softmax and norms) is not proposed. It needs much more code, and it
has no single-mechanism hypothesis.

## Summary of cost

| item | new code | nights at the reference's speed (1.15× in brackets) | can it run on nights the frozen queue already uses? |
| --- | --- | --- | --- |
| E1 | none: `failure_modes.py`, `extension_e1.py` (here) | 0 | yes, analysis only |
| E3 (a) | none | 0 | done |
| E2 minimal / full | W2: two formats, calibration, gate | 1 / 3 (2 / 3) | yes statistically, not recommended |
| E3 (b) minimal / full | W2: static scales (shares E2's calibration) | 1 / 2 (1 / 2) | as E2 |
| E2 + E3 (b), all minimal | | 2 (2): 14.7 h (16.9 h) | |
| E2 + E3 (b), all full | | 4 (5): 36.2 h (41.7 h) | |

## Decisions needed (Matías), all before the floor-stop count (from Wed 2026-12-09 07:30)

1. **E1** costs no nights. Adopt it: yes or no. If yes, do the 30-minute video validation first, before the
   deadline.
2. **E2 and E3 (b).** Decide two things:
   - which arms: `fx8`, `bfp8`, `w8a8s`;
   - which version: minimal or full.
   Then come W2's implementation, the calibration and the gates, and nights from Mon Dec 14. The optional
   daytime activation-range pilot for E3 (b) needs the coordinator's leave.
3. **A contact log** for future studies. It is not proposed for this one.

## Revision notes

**Adversarial review of the first draft (`07a1774`).** One Opus reviewer read the code and the old runs' poses
and frames. It found:

1. **Near misses as `drift` and `freeze`.** Near-miss grasps were labelled `drift` or `freeze`. That could
   reverse the sign of the grasp-miss tests.
   - Fix: the family is now the lift split, which has no reach threshold, and the reach is 14 cm.
2. **Tipped bowls as lifts.** Tipped bowls counted as lifts, so `lift_no_place` meant different things at stock
   and under the shift.
   - Fix: the 10-step rule and the end states.
3. **The approval deadline** ignored the floor-stop look.
   - Fix: a dated deadline.
4. **The E1 script lacked the primary's run checks.**
   - Fix: `check_runs`, `--commit`, `--floor-stop`, and an error for an empty test.
5. **Smaller points**, all fixed:
   - the gate threshold (now ≤ 6 of 20), and the gate cells (no longer reused);
   - the hours, now including the calibration and gates;
   - the effect wording in the power model;
   - the descriptive outputs promised, now matching the script;
   - the `bfp4` naming, `AP_SAT_SYM` and the `ap_fixed` integer width;
   - the `bfp8` exponent rule and blocking;
   - the E3 (b) mechanism, which was overstated;
   - the GEMM check's scope and its worst case.

The reviewer checked six old episodes against their video. Version 2's phase labels (carried / never carried)
agree on all five confident cases. Its descriptive labels differ on two:

- An episode whose first closure was nearer the cookie box is now `wrong_object`, where the reviewer read a grasp
  miss at the bowl.
- A carried bowl's end state is `on_plate`, where the reviewer saw it still held over the plate.

## Approval

Adopted by Matías on Monday 2026-12-07 (about 21:30 EST), before any study episode: E1, E2 and E3 as written above.
E2 and E3 run on nights from Dec 14 onward, after the five planned nights of `PREREG.md`. `PREREG.md` itself is unchanged.
The pre-registration (this file and `PREREG.md`) is timestamped by the annotated git tag `prereg-v1`, pushed to origin.
