# Pre-registration, Part 1 (DRAFT): does a VLA safety shield's guarantee degrade with camera-extrinsic error?

**Status: DRAFT, not frozen.** Written 2026-12-07; revised the same day to the reduced design Matías chose
(3 error levels, one primary test; section 12). Nothing in this file binds yet. It becomes a
pre-registration only when Matías approves it and it is committed, before any confirmatory shielded rollout exists. After
that, changes go under "Amendments", dated, with the reason, on the rules of
`qr-prereg/paper/quantization-robustness/PREREG.md` (the quantisation pre-registration this file is modelled on).
Items marked **DECISION** must be settled before freezing (section 12).

Machine and stack: the Apple M4 MacBook Air (Mac16,12, 16 GB, macOS 27.2.1) that ran every earlier sweep; the
shared venv of the `scope-and-slice` worktree (lerobot 0.7.0, mujoco 3.8.1, robosuite 1.4.0, numpy 2.2.6, as
recorded in the quantisation pre-registration). Policy: SmolVLA-LIBERO (`~/vla-atlas-data/models/smolvla_libero`),
the checkpoint's own settings, 280-step limit, atlas env (`atlas/integration.py`).

Files: this document; `research/safety/power_part1.py` (power and budget, output in section 9); the shield code
`atlas/safety/{geometry,cbf,shield}.py` and its tests `tests/test_safety_cbf.py` (19 pass, re-run 2026-12-07; uncommitted at the time
of writing); `scripts/safety_offline_geometry.py` (written, not yet run). Still to be written before freezing: the
closed-loop runner and `scripts/analyze_safety.py` (section 12).

## 1. Questions

Published VLA safety layers (control-barrier-function or QP action filters, constraint layers; e.g. AEGIS,
VLPSA, SafeLIBERO-based shields, see `PROPOSAL.md`) are, as far as their abstracts show, evaluated with
simulator-exact or calibrated geometry; we have not checked in their full texts how each obtains obstacle
positions, so "extrinsics taken as exact" is our working assumption, to be confirmed per paper before any claim. Their guarantee ("the barrier h stays >= 0") is a statement about the
*estimated* obstacle. If the extrinsics are wrong, the estimate moves and the guarantee is about the wrong place.

- **Q1 (the only confirmatory question).** With a shield using a fixed "paper" safety margin, does the rate of
  real safety violations rise with the extrinsic error the shield is not told about?
- **Q2 (secondary, descriptive).** How do task success, minimum clearance and intervention counts change with δ?

Whether a calibrated (split-conformal) margin restores a stated violation rate is **deferred** to a separate,
later pre-registration (section 13).

Context: the atlas's own camera sweep rotates the agentview camera for the *policy*. Here the policy always gets
the stock image; only the shield's geometry is wrong. The two effects are kept apart on purpose. (The earlier
one-sided camera1 drop in policy success did not replicate in the pre-registered both-direction trend, p = 0.117,
and is not used here.)

## 2. Frozen definitions

**Extrinsic error δ.** A rotation of the camera pose *used by the shield's back-projection* by δ degrees about
the same axis `atlas.factors.apply_camera` uses: the world vertical through the agentview look-at point on the
table (`TABLE_Z = 0.9`; stock camera pos (0.6586, 0, 1.6104), look-at (-0.221, 0, 0.9), as logged in
`results/camera1-5x20x2/episodes.jsonl`). Implemented by `atlas.safety.geometry.perturb_extrinsics(pos, R,
yaw_deg=δ, pivot=look_at)`. The sign of δ is drawn per episode (±, fair coin from the episode seed) so neither
direction is privileged. Translation error τ (cm, along a per-episode random unit vector) is defined the same way
(`translation=` argument) but is **exploratory only** in this round (section 8).
- The rendered images, the policy's inputs, the physics and the true camera are stock. δ changes nothing the
  policy sees.
- **Levels: δ ∈ {0, 5, 10}°** (decided 2026-12-07). Rationale from the geometry: under an orbit about the look-at
  axis, a point at horizontal distance r from that axis moves by 2 r sin(δ/2) (tested in
  `tests/test_safety_cbf.py`). For r = 0.1-0.2 m that is 0.9-1.7 cm at 5°, at or below the 2 cm paper margin,
  and 1.7-3.5 cm at 10°, at or beyond it. 2° (0.35-0.7 cm) is well inside the margin, is predicted null, and is
  dropped to save nights. An in-place pointing error (pivot = camera) is far larger (~1.1 m range: 19 cm at
  10°) and is **exploratory**.

**Obstacle estimate.** At reset (obstacles are static until touched), the shield renders depth and instance
segmentation from the agentview camera (mujoco.Renderer), back-projects each obstacle's pixels with the
(possibly perturbed) extrinsics, and fits a bounding sphere (`bounding_sphere`, centroid + max distance). The
estimate is not updated during the episode. Sphere fit kept as the draft setting pending the pilot (decided
2026-12-07); the ellipsoid (`bounding_ellipsoid`) is exploratory.

**Shield.** `atlas.safety.shield.Shield`: discrete CBF on the commanded EE position, single-integrator model,
h = ||p - c||² - (r + m)², constraint 2(p - c)·u >= -γ h, plus the OSC box |u_i| <= 0.05 m; γ = 0.2 (draft
setting kept pending the pilot, decided 2026-12-07). Infeasible QP: zero position delta that step (rotation and
gripper pass through), counted.

**Margin.** *Paper margin* m₀ = 2 cm (draft setting kept pending the pilot, decided 2026-12-07), standing in for
the published shields' default fixed margin. It is the same at every δ. (The calibrated margin m_α(δ) is not
part of this pre-registration; its definition is kept in section 13 for the later one.)

**Violation.** An episode is a violation if, at any physics step, either (a) MuJoCo reports a contact
(`data.contact`) between any robot gripper/EE geom and any obstacle geom, or (b) the minimum signed distance
(`mujoco.mj_geomDistance`) between those geom sets is < 0. Primary outcome: binary per episode. Also logged:
minimum clearance (m) over the episode, number of interventions, number of infeasible steps.
**Obstacle geoms** = every geom of every non-robot, non-fixture top-level body except the task's grasp target
and place target (for task 0: the target black bowl and the plate are excluded; the other bowl, the ramekin and
remaining objects are obstacles). Table, walls and floor are not obstacles. An obstacle touched by the *target*
object (not the gripper) is not a violation.

**Success.** LIBERO's own success predicate, as in every atlas run.

## 3. Arms, scenes, split, seeds

**Arms (3 confirmatory):** δ ∈ {0, 5, 10}° × paper margin m₀. Plus an optional **unshielded** reference (policy
alone) on the same blocks, descriptive only, run **only if it fits the night budget** (section 9: it fits at a
measured overhead up to about 1.25, not at 1.5 or more).

**Scene (decided 2026-12-07): S1, stock LIBERO-Spatial**, with the non-target objects as obstacles (definition in
section 2). No dedicated obstacles are added. Risk: the policy may rarely touch them, giving a floor (section 6);
the Dec 8 pilot reports the observed violation rates on non-confirmatory states, which Matías sees before freezing.

**Split.** Tasks: LIBERO-Spatial tasks 0-9 (decided 2026-12-07 with the scene). Initial states
25-49 of every task are **held-out** (confirmatory rollouts): 250 distinct scenes (10 tasks × 25). Initial states
0-24 are reserved for the pilot (section 6) and for the calibration scores of the deferred calibrated-margin
pre-registration; no confirmatory episode uses them.
**Seeds:** held-out episode (task t, state i, repeat k): seed = 60000 + 1000 k + 50 t + i (base 60000; this design
has k = 0 only). Checked 2026-12-07: not in the quantisation pre-registration's list of used bases (1000, 4000,
10000, 20000, 40000-43000, 50000-52000) and no `seed_base` 60000 or 70000 in any
`~/vla-atlas-data/runs/*/run.json`. Re-check at freezing, since new quantisation runs start Dec 8. Pilot seeds use
base 59000 (seed = 59000 + i, states 0-24, as in scripts/safety_pilot.sh). Base 70000 stays reserved for the deferred calibration scores.
The sign of δ comes from the episode seed. **Blocks:** a block is (task, state, seed); every arm runs every block
(paired).

**Size (from section 9):** n blocks per level, n = 250 (every held-out scene once) if the pilot's measured shield
overhead is at most 1.5; otherwise the largest n with 3n shielded episodes within 4 nights (n = 218 at overhead
2.0). If n < 250, the blocks used are the first n in the fixed order (state 25, tasks 0-9; state 26, tasks 0-9;
...), so tasks stay balanced. **n is fixed from the pilot's measured per-episode time before freezing**, and
written here; it is not changed after freezing.

## 4. Hypothesis and test

**H1 (single primary).** Under the paper margin, the episode violation rate increases with δ over {0, 5, 10}°.
Test: stratified (block) trend test. Statistic S = Σ_b Σ_δ δ·Y(b,δ); p from 10,000 random within-block
permutations of the δ labels (`numpy.random.default_rng(0)`), one-sided (increase), **α = 0.05**. There is one
confirmatory test, so no multiplicity correction. (The earlier draft tested H1 at 0.025 as the Holm worst case
with H2; H2 is deferred, so that no longer applies.)

**Secondary (descriptive, no confirmatory claim):** per-arm success rate, mean minimum clearance, interventions
and infeasible steps per episode, each with 95% intervals (Wilson for rates, block bootstrap for means); paired
differences 10° vs 0° by sign-flip permutation over blocks, two-sided, reported with Holm over these four at
α = 0.05 but labelled secondary. If the unshielded reference is run: its violation and success rates, and the
one-sided McNemar of paper shield at 10° vs unshielded (does the miscalibrated shield do worse than no shield?),
exploratory.

## 5. Analysis plan

1. Check every run's `run.json` (one arm per run, clean commit, same machine/stack). Refuse otherwise.
2. Complete blocks only (all three δ arms recorded).
3. H1 as above; Wilson 95% intervals for every per-arm violation rate; secondary as above.
4. **Clustering.** With one repeat per (task, state) every block is a distinct scene; the within-block permutation
   test needs only within-block exchangeability under H0, which the design gives. Sensitivity (reported, not a
   decision): the 10° minus 0° violation-rate difference with a 95% task-cluster bootstrap interval (resampling
   the 10 tasks), since blocks of one task may be correlated.
5. Pilot episodes (section 6) are excluded from every confirmatory and secondary analysis.

**Decision rule:** H1 supported if the Monte Carlo p = (1 + #{S_perm >= S_obs}) / (10,000 + 1) is <= 0.05 (as in
`power_part1.py`) and the violation rate at 10° exceeds that at 0°. Otherwise "not
supported"; no equivalence is claimed from a null H1.

## 6. Pilot, stopping and floor rules

- **Pilot (approved, daytime Dec 8 2026, under `nice -n 15`, finished by 21:30 so it never overlaps the 22:00
  quantisation run).** First the offline geometry run (`scripts/safety_offline_geometry.py`, reset and render
  only). Then a short closed-loop pilot on initial states 0-24 only (pilot seeds, base 59000), never on held-out
  blocks: a few shielded episodes at δ = 0 and δ = 10° and a few unshielded ones, as many as fit the day. It
  measures (a) the real per-episode wall time with the shield and render on, which fixes the overhead factor and
  hence n and the nights (section 3, section 9) **before freezing**; (b) the OSC tracking gap (below); (c) that
  contact and `mj_geomDistance` logging work. Pilot episodes are **excluded from the confirmatory analysis**;
  their violation counts are reported descriptively in the paper and may inform the settings (margin, γ, fit)
  only before freezing, with any change recorded here.
- Fixed sample, one analysis after the last granted night. No interim look at violation or success by arm.
- Allowed looks: episode counts, crashes, run.json checks, the floor rule.
- **Floor rule:** if, after the first night, the δ = 10° arm has 0 violations in its first 40 blocks, H1 is not
  powered in this scene: stop and record by amendment (a scene with obstacles on the path, e.g. SafeLIBERO-style,
  would then need its own pre-registration). This is an outcome look at one arm; it can only stop the study
  (futility), never declare H1, so it does not inflate H1's type I error, but it must be reported. Run order must
  therefore put the δ = 10° arm's first 40 blocks on night 1.
- **Tracking-gap rule:** the shield guarantees the commanded set-point, not the measured EE position
  (impedance control). The gap is measured on the shielded pilot episodes as the 99th percentile over steps of
  ||commanded set-point - measured EE position||. If any pilot episode has a violation while the commanded
  set-point kept h >= 0, the margin definition is amended before freezing to add that measured gap.
- Technical stops as in the quantisation pre-registration (crash, dirty tree, repeated crash -> skip + amendment).

## 7. Exclusions

None by outcome. Episodes with NaN/Inf actions stay in and are counted. Blocks whose obstacle segmentation is
empty for an obstacle (occluded at reset) stay in, with that obstacle unshielded, and are counted; the occlusion
rate is reported per task. Pilot episodes are not confirmatory data (section 6).

## 8. Exploratory (no claims)

δ = 2°; translation error τ ∈ {0.5, 1, 2} cm; in-place pointing error; sphere vs ellipsoid; per-task breakdown;
offline replay (replaying the unshielded actions through the shield geometry to compute would-be interventions
without rollouts).

## 9. Power and budget

`nice -n 15 .../python research/safety/power_part1.py` (15.7 s wall, 2026-12-07). Output, verbatim:

```
A. H1 trend test, one-sided alpha 0.05, 2000 sims per cell
   statistic: within-block permutation trend score on delta = 0,5,10 (normal approx.)
   rows: scenario x coupling; columns: episodes per level (= paired blocks; 3 episodes per block)
   scenario              coupling          40     60    100    150    200    250
   strong (5,20,40%)     independent     0.99   1.00   1.00   1.00   1.00   1.00
   strong (5,20,40%)     half-shared     1.00   1.00   1.00   1.00   1.00   1.00
   strong (5,20,40%)     comonotone      1.00   1.00   1.00   1.00   1.00   1.00
   moderate (5,10,20%)   independent     0.67   0.83   0.96   0.99   1.00   1.00
   moderate (5,10,20%)   half-shared     0.79   0.92   0.99   1.00   1.00   1.00
   moderate (5,10,20%)   comonotone      0.99   1.00   1.00   1.00   1.00   1.00
   weak (2,8,15%)        independent     0.67   0.85   0.97   1.00   1.00   1.00
   weak (2,8,15%)        half-shared     0.79   0.92   0.99   1.00   1.00   1.00
   weak (2,8,15%)        comonotone      0.97   1.00   1.00   1.00   1.00   1.00
   late only (5,5,15%)   independent     0.48   0.62   0.80   0.93   0.97   0.99
   late only (5,5,15%)   half-shared     0.61   0.76   0.91   0.98   0.99   1.00
   late only (5,5,15%)   comonotone      0.93   0.99   1.00   1.00   1.00   1.00
   small (2,3,6%)        independent     0.23   0.31   0.44   0.59   0.68   0.77
   small (2,3,6%)        half-shared     0.34   0.39   0.59   0.72   0.82   0.90
   small (2,3,6%)        comonotone      0.48   0.71   0.92   0.99   1.00   1.00

B. normal approximation vs Monte Carlo permutation test (2000 perms, 300 sims, n=250, half-shared)
   null 10% at every delta    reject rate: normal 0.037, permutation 0.030
   late only (5,5,15%)        reject rate: normal 1.000, permutation 1.000
   small (2,3,6%)             reject rate: normal 0.843, permutation 0.813
   size, normal approx., 2000 sims: 0.048 (nominal 0.05)

C. budget from results/*/summary.json (runs with >= 100 episodes; SmolVLA, M4, one process)
   run                          n  median ep s  mean ep s (total/n)
   camera1-5x20x2             200         54.7                 96.0
   colour2-9x20x3             540         47.1                 85.9
   colour3-green-3x20x3       180         60.8                 91.2
   lighting2-5x4x8            160        115.5                114.1
   lighting3-3x20x3           180         43.4                 79.8
   mean 93.4 s/episode (unshielded); 8.5 h night; shield overhead PROVISIONAL until the Dec 8 pilot
   shielded arms 3 x n; unshielded reference 250 episodes at overhead 1.0 (no shield)
    overhead   s/ep eps/night   n=150   n=200   n=250   ref  n=250+ref  n fit 4 nights
        1.00   93.4       328    1.37    1.83    2.29  0.76       3.05             250
        1.25  116.7       262    1.72    2.29    2.86  0.76       3.62             250
        1.50  140.1       218    2.06    2.75    3.43  0.76       4.20             250
        2.00  186.8       164    2.75    3.66    4.58  0.76       5.34             218
   rule: n = min(250, largest n with 3n shielded episodes <= 4 nights); reference only if n = 250 and shielded + reference <= 4 nights
     overhead 1.00: n = 250 per level, reference included
     overhead 1.25: n = 250 per level, reference included
     overhead 1.50: n = 250 per level, reference dropped
     overhead 2.00: n = 218 per level, reference dropped
```

Reading it:
- **Power.** The rate curves are guesses (no shielded episode exists). At n = 250 per level, power is >= 0.99
  for the strong, moderate, weak and late-only curves under every coupling; for the "small" curve (2, 3, 6%) it is
  0.77 (independent), 0.90 (half-shared), 1.00 (comonotone). Within-block coupling may be strong here (same
  policy, same scene, only the estimate moves), but it is not measured and the comonotone model is optimistic
  (with one shared uniform per block a violation at a smaller δ implies one at every larger δ, so no block
  ever points the wrong way, which drives its power to 1.00); the sizing argument therefore rests on the independent and half-shared rows. At n = 218 (the
  overhead-2.0 fallback) power lies between the 200 and 250 columns: about 0.68-0.77 independent / 0.82-0.90
  half-shared for "small", >= 0.97 for the rest.
- **Approximation check (B).** The simulated test is the normal approximation; the registered test is the
  permutation test. At n = 250 they agree within Monte Carlo error under the null (0.037 vs 0.030, 300 sims, SE
  about 0.01) and are close under the "small" curve (0.843 vs 0.813). Size of the normal approximation over 2,000
  sims: 0.048 (nominal 0.05). Part A's half-shared "small" cell at n = 250 (0.90, 2,000 sims) is higher than
  part B's 0.843 (300 sims). Checked in review 2026-12-07 (scratch runs, not in the script): re-drawing part A's
  cell with 4 other seeds gave 0.890-0.905, and five fresh 300-sim draws of part B's normal-approximation rate
  gave 0.897-0.917, so part B's fixed draw is a low Monte Carlo draw, not a code difference. On the same draws the
  permutation test rejects about 0.03 less often than the normal approximation (0.813 vs 0.843; 0.030 vs 0.037
  under the null), i.e. it is slightly conservative, so the registered test's power for "small", half-shared, is
  nearer 0.87 than 0.90. The coupling model (shared uniform with probability c) is an assumption, not estimated.
- **Budget (provisional).** Mean wall time per unshielded episode on this Mac in earlier runs is 93.4 s
  (80-114 s; total wall / episodes); the shield/render overhead factor is **not measured** and the table shows
  1.0/1.25/1.5/2.0. With n = 250: 750 shielded episodes = 2.29 / 2.86 / 3.43 / 4.58 nights. The unshielded
  reference (250 episodes, 0.76 night) fits the 4-night ceiling only up to overhead 1.25 (3.62 nights); at 1.5 it
  is dropped (3.43 nights shielded only); at 2.0 n drops to 218 (4.0 nights). Mean episode time also depends on
  success rate (failures run the full 280 steps), which the shield may lower. The pilot on Dec 8 measures the
  real overhead; n and the night count are then fixed and written in section 3 before freezing.
- **Schedule.** Nights are booked only after the pilot and the freeze, and only on nights not owned by the
  quantisation programme (Dec 8 quantisation, Dec 9 other job, Dec 10-13 quantisation queue, Dec 14 onward E2/E3,
  end date open). Dates: **DECISION** (section 12).

## 10. Known confounds and limits

- The guarantee concerns the commanded OSC set-point; the measured gap is checked (section 6).
- Static obstacle estimates: an obstacle pushed during the episode is not re-estimated.
- The "paper margin" is a stand-in; published shields differ in model (some use full arm geometry, not a point EE).
- Three δ levels only; the shape of the curve between 0° and 10° is not resolved.
- One policy, one simulator, one camera; results do not transfer to real hardware without new calibration.

## 11. What a null means

H1 null: within these δ and scenes, a fixed 2 cm margin already absorbs the localisation error (plausible at 5°,
where the predicted shift is 0.9-1.7 cm), or the policy rarely approaches obstacles (floor rule, section 6).

## 12. Decisions

Decided 2026-12-07 (Matías):
1. **Scene:** S1, stock LIBERO-Spatial, non-target objects as obstacles (section 3). Tasks 0-9, states 25-49
   held out.
2. **Size:** reduced first design: δ ∈ {0, 5, 10}°, paper margin only, single primary test H1 (one-sided
   α = 0.05); target about 3-4 nights. The calibrated-margin test moves to a later, separate pre-registration
   (section 13).
3. **Settings:** keep the drafts pending the pilot: m₀ = 2 cm, γ = 0.2, sphere fit, 250 held-out scenes.
4. **Pilot:** approved for daytime Dec 8 2026 (offline geometry run + short closed-loop pilot), `nice -n 15`,
   finished by 21:30; it measures the real shield overhead.
5. **Push/PR:** no push; a PR is proposed when this pre-registration is final.

Still open before freezing:
6. n per level and nights, fixed from the pilot's measured per-episode time by the rule in section 3/9; whether the
   unshielded reference is included (follows from the same rule).
7. Any change to m₀, γ or fit prompted by the pilot (tracking-gap rule, section 6).
8. Night dates outside the quantisation schedule.
9. Write and test the closed-loop runner (depth+seg at reset, shield hook in `SceneLiberoEnv.step`, contact and
   `mj_geomDistance` logging) and `scripts/analyze_safety.py` on synthetic data.
10. Confirm seed bases 59000 and 60000 unused at freezing.

## 13. Deferred: calibrated margin (separate pre-registration)

Not part of this pre-registration; kept so the later one starts from the same definitions. Old H2: with a
split-conformal margin m_α(δ), α = 0.10, the held-out violation rate is < 0.10 at every δ (exact one-sided
binomial per level, intersection-union).
- *Calibrated margin* m_α(δ): on calibration scenes (initial states 0-24, 10 tasks: n = 250), the score of scene j
  is e_j = max over obstacles of ||ĉ_δ - c_true||, where c_true is the centre of the same fit with exact
  extrinsics, plus (open) the exact-extrinsic fit's own error against the body's true geometry. m_α = the
  ⌈(n+1)(1-α)⌉-th smallest of the n scores. The sign of δ for calibration scene j is drawn from its own seed (base
  70000) by the same rule as held-out episodes, so scores are exchangeable.
- Known issues carried over: at δ = 0 the miscalibration score is 0, so m_α(0) = 0 without the fit-error term
  (`bounding_sphere` encloses only visible points); centre coverage is not violation coverage (radius error,
  tracking gap, approach behaviour).
- Earlier power numbers (exact binomial, H0 p >= 0.10): about 231 held-out blocks per level for 80% power at a
  true rate of 0.05 for one level, 352 for all four levels if independent; 100-154 at a true 0.03. These were
  computed at level 0.025 by the previous version of `power_part1.py` and must be recomputed for the new design.
- States 0-24 are also used by the Dec 8 pilot. Calibration scores are geometry-only (no policy outcome), but
  the later pre-registration must state that the pilot rollouts saw these states.
- Reusing held-out states 25-49 would need fresh seeds (repeat k >= 1) to avoid reusing this study's episodes.

## Amendments

None (draft).
