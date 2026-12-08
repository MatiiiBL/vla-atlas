# Proposed extension to the quantisation × shift pre-registration

**Status: PROPOSED, not adopted.** Drafted 2026-12-07 (Monday evening) by W3. Nothing here is part of the
study until Matías approves it; the approval, with its date, is recorded at the end. Until then, nobody runs any
of it on the study's data.

Relation to `PREREG.md`:

- This document does not change `PREREG.md`, its frozen files (`scripts/analyze_quant.py`, `scripts/qr_chain.sh`,
  `scripts/power_quant.py` and their outputs), its queue, its run lists, its families or its decisions.
- Every test here is in its own Holm family (F-E1, F-E2, F-E3), separate from the primary family (H1a, H1b), from
  the secondary family (H2a–H2c) and from each other.
- **Deadline for approval.** Each item reads, or is compared against, arms of the frozen study. Each must
  therefore be approved or rejected, with its design exactly as written here, **before the primary analysis
  runs**. Approval must also come before anyone has seen per-level outcomes of any arm of the study.
  - The reason: if the decision to run an item depended on the primary result, the shared reference arm's chance
    component would be selected along with it, and the item's test would be biased.
  - An item approved later must be run on fresh blocks with its own reference (new seed bases, about twice the
    cost), or reported as exploratory.

| item | what it adds | cost | family |
| --- | --- | --- | --- |
| **E1** failure categories | which kind of failure carries any extra drop | **cheap**: analysis only, no new logging, no nights | F-E1: 4 tests |
| **E2** FPGA number formats | fixed point Q*m*.*n* with saturation, and block floating point, as extra arms | **needs nights**: 1 (minimal) to 3 (full), plus W2's implementation | F-E2: 2 tests |
| **E3** "real" activation quantisation | (a) what `w8a8` is and is not; (b) static, calibrated activation scales as an extra arm | (a) **cheap**: done here; (b) **needs nights**: 1 to 2 | F-E3: 2 tests |

Files added with this proposal:

- `scripts/failure_modes.py` (the classifier and the category family; commit `e7cf2ab`, 2026-12-07 20:44, before
  any study episode was recorded);
- `scripts/extension_e1.py` (E1's fixed family);
- `tests/test_failure_modes.py`, `tests/test_extension_e1.py` (synthetic trajectories only);
- `scripts/power_extension.py` and `power_extension.json` here (E1 power and the E3 integer check).

## E1. Failure categories (cheap: analysis only)

### What is recorded, and what is needed

Every run of the study records, per episode, through `atlas/sweep.py` (the same code at `f29cea0`, the fine-tune
evaluation's commit, and on W2's branch):

- `poses.npy`, float32 (T+1, 38, 7): every body's world position and quaternion at reset and after every step.
  The 38 bodies include the end effector (`gripper0_eef`), both fingertips (`gripper0_finger_joint1_tip`,
  `…joint2_tip`), the target bowl (`akita_black_bowl_1_main`, the task's goal object per its BDDL), the other bowl,
  the plate, the ramekin and the cookies. Names are in the run's `scene/scene.json`.
- `meta.json`: the success flag, the step of first success, the number of steps, and every action rounded to 4
  decimals, including the gripper command.
- `episodes.jsonl`: the same without the actions.
- `agentview.mp4`: the frames the policy saw from the third-person camera.

Not recorded: joint angles, contacts, the success predicate per step, the wrist-camera frames, and the
proprioceptive state given to the policy.

The classifier needs the end-effector trajectory, the gripper opening (the fingertip distance) and the object
poses. All three are in `poses.npy`.

**No logging change is proposed.** A contact log (finger geoms against object geoms) would make grasp detection
more direct. It could be written read-only after each step, without touching the RNG, so fp32 output would stay
byte-identical. But block set A's reference (`camft-*`, recorded at `f29cea0`) would not have it, so a test could
not use it on every block. It is therefore not worth a code change in the frozen run commit.

### The classifier (deterministic, committed before any study episode exists)

`scripts/failure_modes.py`, commit `e7cf2ab`. A failed episode gets the first category whose rule applies:

| category | rule |
| --- | --- |
| `lift_no_place` | the target bowl rose ≥ 2 cm above its initial height at some step (and the task did not succeed): a transport or placement failure |
| `wrong_object` | a non-target movable object (the other bowl, the ramekin, the cookies) rose ≥ 2 cm, or the first gripper closure in reach of any movable object was nearest a non-target one |
| `grasp_miss` | some gripper closure was in reach of the target bowl |
| `freeze` | over the last 100 steps (5 s) the end effector stayed within 4 cm of its mean position |
| `drift` | everything else: the arm kept moving and never closed in reach of the target |

The terms in the rules are defined as follows:

- **Closure:** a step at which the fingertip distance falls below 6 cm. Open is about 9.7 cm; closed is
  1.8–2.4 cm.
- **In reach:** the end effector is within 10 cm horizontally of the object's origin, and between 3 cm below and
  10 cm above it.
- **`stalled`:** the freeze condition, reported for every failure.

The thresholds come from the scene's geometry and from the stock policy's `camera1-5x20x2` episodes. Those
episodes were already analysed and are in no test of the study. In them, successful grasps close 3.5–8.9 cm from
the bowl's origin and 0.4–4.8 cm above it.

The tests (`tests/test_failure_modes.py`, 13 tests) build synthetic trajectories for every category, and cover:

- the priority order and the lift and reach thresholds;
- determinism;
- the category family, including the identity Σ_c Δ_c = −Δ.

**Applied, thresholds fixed, to the stock policy's earlier runs** (layouts 0–19, seen data, descriptive only):

| level (`camera1` + `camera2`, 80 episodes each) | success | lift_no_place | grasp_miss | wrong_object | freeze | drift |
| --- | --: | --: | --: | --: | --: | --: |
| stock | 49 | 6 | 22 | 0 | 0 | 3 |
| +20° | 27 | 21 | 28 | 0 | 0 | 4 |
| +30° | 27 | 24 | 25 | 0 | 2 | 2 |

For `lighting3` (60 episodes per level), stock / ×0.15 / ×1.6:

- success 42 / 43 / 34;
- lift_no_place 3 / 11 / 4;
- grasp_miss 14 / 6 / 20.

So the stock policy's camera drop is carried by `lift_no_place`: it lifts the bowl but does not place it on the
plate. Grasp misses barely change, and `wrong_object`, `freeze` and `drift` are rare (0–4 of 80).

**Validation before adoption** (cheap, about 30 minutes of a person's time):

1. A person labels 40 failed episodes from `agentview.mp4`, blind to the classifier's label. They are drawn at
   random, seed 0, from the stock, +20° and +30° failures of `camera1` and `camera2` (seen data, not the study).
   The labels are `lift_no_place`, `grasp_miss` and "other".
2. Agreement is reported (Cohen's κ). If κ < 0.8, the rules are revised on these old runs only, re-committed and
   re-validated, before any study episode is classified.

### Hypotheses and family F-E1

For category c, let **Δ_c = [rate_c(shift) − rate_c(stock)]** of the quantised arm, minus the same for the
reference, over the primary test's complete blocks. Rates are over all episodes, so the Δ_c of the five categories
sum to −Δ. Δ_c > 0 means the quantised arm gains more of that failure under the shift.

- **E1a / E1b:** for int8 / int4 against the reference, camera +20°/+30° pooled against 0°: Δ_lift_no_place ≠ 0.
- **E1c / E1d:** the same for Δ_grasp_miss.
- **Test:** the primary test's statistic (sign-flip over layout totals, exact; cluster-bootstrap interval) on
  the category indicator, two-sided.
- **Family:** **F-E1 = {E1a, E1b, E1c, E1d}, Holm at α = 0.05.**
- **Reading:** "more c under the shift in the quantised arm" when the Holm p < 0.05 and Δ_c > 0; "less c" when
  Δ_c < 0.
- **Descriptive only:** `wrong_object`, `freeze`, `drift` and `stalled`, the lighting factor, and the fine-tuned
  policy.
- **Independence from the primary:** E1 has no bearing on H1 or H2 and is read whatever H1's result. A category
  shift can be significant while H1 is not (the categories can trade off), and the reverse.

Command (bash, from the run checkout, with `REF`, `INT8`, `INT4` built exactly as in PREREG section 5):

```sh
"$PY" scripts/extension_e1.py --ref $REF --int8 $INT8 --int4 $INT4 --allow-missing --out results/quant/extension_e1.json
```

**Sample size and power.** E1 uses the primary design's blocks, nothing extra. The power simulation is
`scripts/power_extension.py`, with 2,000 experiments per cell.

- **The model is conservative.** Episodes are independent draws with the pooled fp32 category rates above.
  Ignoring the shared chance within a block overstates the contrast's variance.
- **The effect** is a share δ of the reference's shifted successes moved into one category, so Δ_c = δ.
- **The levels:** the table gives power with Δ_c > 0 at α = 0.0125 (Holm's first step over four tests) / 0.05.

| design | lift_no_place, Δ_c = 17 pts | lift_no_place, 22.5 | grasp_miss, 17 | grasp_miss, 22.5 |
| --- | --: | --: | --: | --: |
| 40 × 1 | 0.18 / 0.37 | 0.35 / 0.58 | 0.09 / 0.23 | 0.21 / 0.40 |
| 40 × 2 | 0.44 / 0.67 | 0.72 / 0.88 | 0.23 / 0.46 | 0.45 / 0.67 |
| **40 × 3 (the planned primary design)** | **0.65 / 0.84** | **0.91 / 0.97** | **0.38 / 0.61** | **0.65 / 0.83** |

Size with no effect: at most 0.006 / 0.02 in the positive direction.

**Compute.** Classifying about 1,800 episodes reads their `poses.npy` (100–300 KB each) and takes well under a
minute on a laptop. It needs no policy and no night. E1 runs after the primary analysis, whose `run.json` checks
cover the same run lists.

**Rule during the nights:** nobody classifies any study episode before the primary analysis (categories reveal
outcomes; PREREG section 10).

## E2. FPGA number formats as extra arms (needs nights)

### Arms

All arms use the same components and layers as `w8a8` (PREREG section 2). Each needs new code in
`atlas/quantize.py` (W2), with unit tests showing that the four frozen arms (`fp32`, `w8a8`, `w4g32a8`,
`fp32lin`) compute exactly as before.

- **`fx8`: fixed point, 8 bits, saturating (the HLS `ap_fixed<8, I, AP_RND_CONV, AP_SAT>` case).**
  - Every weight tensor and every layer input is signed 8-bit Q*m*.*n* (m + n = 7), with one binary point per
    tensor (a power-of-two scale).
  - For weights, m is the smallest that holds max |W| (no clipping).
  - For inputs, m comes from the largest |x| seen per layer over a calibration set. The set is stock-scene
    observations from cells outside the study: layouts 40–49, seed base 50000, the unquantised policy. Values
    beyond the range saturate.
  - Rounding is round-half-to-even, accumulation is exact (int32), and outputs are dequantised as in `w8a8`.
- **`bfp8`: block floating point, 8-bit elements, blocks of 32 (the MXINT8-like case).**
  - Each block of 32 consecutive inputs along the reduction axis shares one power-of-two scale (an 8-bit
    exponent); each element is a signed 8-bit integer.
  - Weight blocks are fixed. Input blocks get their exponent from the block's own maximum at run time, as BFP
    hardware does.
- **Optional, not in the default family: `bfp4`**, 4-bit elements (MXFP4-like), the memory-bound case.

`fx8` differs from `w8a8` in three ways: it has one scale per tensor (not per channel or per token), it uses a
power of two, and its input scales are static. `bfp8` is close to `w8a8` with power-of-two scales and groups of 32
on both operands. W2's grammar already has power-of-two scales (`p2`), per-tensor activation scales (`a8t`) and
weight groups (`gN`), but not static activation scales or input groups.

**Floor gate.** This stops an arm that cannot answer the question, using outcomes that carry no shift
information.

- **When:** before any night is spent on a format.
- **What runs:** 20 stock-scene episodes outside the study (layouts 40–49 × seed bases 50000 and 51000).
- **Rule:** if at most 7 of 20 succeed (≤ 35%, at the floor rate of PREREG section 10), the format is dropped
  and reported as broken.

### Hypotheses and family F-E2

- **E2a:** `fx8` increases the camera drop (+20°/+30° pooled, against 0°) relative to the reference: Δ < 0.
- **E2b:** the same for `bfp8`.
- **Test and decision rule:** exactly as PREREG section 5, run with the frozen `scripts/analyze_quant.py`: new
  arm labels, `--quant fx8` / `bfp8`, and `--commit` for the extension commit.
- **Family:** **F-E2 = {E2a, E2b}, Holm at α = 0.05.** A format dropped by the gate leaves the family, reported
  as such. `bfp4`, if run, is descriptive.
- **Descriptive:** each format against `w8a8` (does the FPGA format behave like the study's int8?), and lighting.

### Cells, sample size, compute

The new arms run on the study's block sets that have a reference arm: A (layouts 20–39, `camft-stock`), B, C and
D. They use the same seeds and camera levels 0, +20 and +30. Run IDs follow the frozen pattern
(`qr-camA-fx8`, `qr-camB1-fx8`, …).

Time per arm, at the reference's speed (PREREG section 8: 89 s at 0°, 117 s at +20°/+30°):

- 40 camera blocks: 40 × (89 + 117 + 117) s = 3.6 h;
- 40 lighting blocks (×0.15, ×1.6): 40 × (79 + 101) s = 2.0 h;
- the gate: 20 × ~100 s ≈ 0.55 h.

A night has 9.43 h.

| version | cells per format | hours, 2 formats (1.0× / 1.15×) | nights | power per test at Δ = −17 / −22.5 (α = 0.025, Holm's first step) |
| --- | --- | --: | --: | --: |
| minimal | camera 40 × 1 (A + B) | 8.3 / 9.5 | 1 (just over one night at 1.15×) | 0.19 / 0.34 |
| middle | camera 40 × 2 (+ C) | 15.5 / 17.8 | 2 | 0.41 / 0.68 |
| **full** | camera 40 × 3 (+ D) | 22.6 / 26.0 | 3 | **0.60 / 0.87** |

Power is from `power.json` (the primary's model; the control arm's variability is the same). Lighting adds 2.0 h
per format.

Code is W2's work, done in the daytime: the two formats, the calibration recording (stock scene, layouts 40–49),
tests, and the gate episodes.

### When: after the frozen plan

Nothing in the statistics requires E2 to wait. The extension's arms are new, and each episode is a deterministic
function of its cell, so it does not matter on which night it is recorded. Its family is separate. A night given
to E2 between the frozen nights would only delay the primary result.

Even so, the recommendation is **nights after the frozen queue's: Mon Dec 14 onward**, after block set E if the
coordinator grants it. There are three reasons:

1. The frozen queue keeps priority. Using one of its five planned nights would delay the primary result by a night.
2. The arms need code, tests and a gate before any night, which takes days anyway.
3. The frozen queue cannot carry them. Its queue changes only through the skip and flag files (PREREG, header),
   so the extension needs its own queue script (`qr_chain_ext.sh`, same structure, its own run lists).

The extension runs from its own commit. The analysis checks its arms with `--commit` against that SHA and the
frozen arms against `RUNSHA`. The venv, versions and machine must stay as they are (PREREG section 11), so no
package may be updated before or during the extension nights.

## E3. "Real" activation quantisation

### (a) What `w8a8` already does, against an integer kernel (cheap: done here)

`w8a8` (W2's `atlas/quantize.py` at `bfcf55a`) is real W8A8 quantisation of every Linear and Conv2d.

- **Inputs:** every input is rounded to int8 per token: a dynamic, symmetric scale of max |x| / 127 per row,
  round-half-to-even. The patch-embedding input gets one scale per image.
- **Weights:** int8 per output channel.
- **The product:** the matmul of the two rounded operands runs in float32 and is cast back to the layer's dtype.

**The numerical check (`scripts/power_extension.py`, E3).** On random tensors at the model's layer sizes (inputs
768 to 12288 wide, with outlier channels), the float32 result was compared with the exact integer accumulation
times the two scales.

- It matches within 0.03–0.46 units of the int32 accumulator (relative error ≤ 4.4 × 10⁻⁶).
- An int32 accumulator cannot overflow here: |sum| ≤ 12288 × 127² ≈ 1.98 × 10⁸ < 2³¹.

So, per layer, `w8a8` computes what an int8 × int8 → int32 kernel with float dequantisation would, to float32
precision.

What it does not do, and an integer-only FPGA pipeline usually would:

| | `w8a8` here | typical integer FPGA pipeline |
| --- | --- | --- |
| activation scales | dynamic, per token, computed at run time | static, per tensor, calibrated in advance (no run-time max reduction) |
| scale arithmetic | float multiply | often power-of-two shifts (`p2` exists in W2's grammar) |
| rounding and overflow | round-half-to-even, clamp at ±127 | often truncation, wrap-around unless saturation is configured (HLS defaults `AP_TRN`, `AP_WRAP`) |
| attention QKᵀ and PV, softmax | bf16/float | integer or fixed point, or a float side unit |
| norms, SiLU/GELU, residual stream, rotary | bf16/float | fixed point, or LUT approximations |
| KV cache storage | bf16 (the expert's k/v projections round their inputs to int8) | int8 or fixed point |
| layer outputs | dequantised, bf16 | requantised to int8 for the next layer |
| speed, memory, energy | not simulated | the point of the exercise |

Since the next quantised layer rounds its own input to int8 anyway, requantising outputs would change little by
itself. The large departures are the static scales and the float ops in between.

### (b) Static activation scales as an extra arm (needs nights)

**Arm `w8a8s`:** `w8a8` with static per-tensor input scales, saturating. Each scale is the largest |x| per layer
over the same calibration set as `fx8` (stock scene, layouts 40–49, unquantised policy). It isolates the single
most FPGA-typical change from the study's int8; `fx8` (E2) then adds per-tensor, power-of-two weights.

**The mechanism and the prediction.** A dynamic per-token scale re-normalises every input, so a global change in
brightness is partly divided out. A static scale cannot do this: at ×1.6 the vision encoder's early inputs
saturate, and at ×0.15 they use fewer integer levels. The prediction is that static scales hurt most under the
lighting shift.

- **E3a:** `w8a8s` increases the lighting drop (×0.15 and ×1.6 pooled, against ×1.0) relative to `w8a8`: Δ < 0,
  with `w8a8` as the control and `w8a8s` as the compared arm.
- **E3b:** the same for the camera shift (+20°/+30°).
- **Family:** **F-E3 = {E3a, E3b}, Holm at α = 0.05.** The test and decision rule are as in PREREG section 5. The
  same floor gate as E2 applies.
- **Descriptive:** `w8a8s` against the reference.

| version | cells for `w8a8s` | hours (1.0× / 1.15×) | nights | power, E3a lighting / E3b camera (α = 0.025) |
| --- | --- | --: | --: | --: |
| minimal | lighting 40 × 1 (A + B) + camera 40 × 1 | 6.1 / 7.1 | 1 | 0.25 at −17.7, 0.56 at −26.4 / 0.19 at −17 |
| **full** | lighting 40 × 1 + camera 40 × 3 | 13.3 / 15.3 | 2 | 0.25, 0.56 / **0.60** at −17, 0.87 at −22.5 |

The `w8a8` lighting control exists only on block sets A and B (frozen queue, step 5), so E3a is limited to 40 × 1
unless `w8a8` also gets more lighting blocks (2.0 h per 40 blocks). Hours include the 20-episode gate.

**A fully integer arm** (quantised attention, softmax and norms) is not proposed. It needs much more code, and it
has no single-mechanism hypothesis.

## Summary of cost

| item | new code | nights at the reference's speed (1.15× in brackets) | can run on nights the frozen queue already uses? |
| --- | --- | --- | --- |
| E1 | none: `failure_modes.py`, `extension_e1.py` (here) | 0 | yes, analysis only |
| E3 (a) | none | 0 | done |
| E2 minimal / full | W2: two formats, calibration, gate | 1 / 3 (1 / 3) | yes statistically, not recommended |
| E3 (b) minimal / full | W2: static scales (shares E2's calibration) | 1 / 2 (1 / 2) | as E2 |
| E2 + E3 (b), all minimal | | 2 (2) | |
| E2 + E3 (b), all full | | 4 (5) | |

## Decisions needed (Matías)

1. Adopt E1, which costs no nights: yes or no, before the primary analysis. If yes, do the 30-minute video
   validation first.
2. E2 and E3 (b): which arms (`fx8`, `bfp8`, `w8a8s`) and which version (minimal or full), before the primary
   analysis; then W2's implementation, the gates and nights from Mon Dec 14.
3. Whether a contact log is wanted for future studies. It is not proposed for this one.

## Approval

(empty: PROPOSED)
