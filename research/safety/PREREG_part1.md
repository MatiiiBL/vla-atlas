# Pre-registration, Part 1 (DRAFT): does a VLA safety shield's guarantee degrade with camera-extrinsic error, and does a calibrated margin restore it?

**Status: DRAFT, not frozen.** Written 2026-12-07. Nothing in this file binds yet. It becomes a
pre-registration only when Matías approves it and it is committed, before any shielded rollout exists. After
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

- **Q1.** With a shield using its published (fixed) safety margin, does the rate of real safety violations rise
  with the extrinsic error the shield is not told about?
- **Q2.** If the margin is instead set to a split-conformal (1-α) bound on the localisation error, measured on
  calibration scenes at the given error level, is the held-out violation rate at or below α?
- **Q3 (secondary).** What does the calibrated margin cost in task success and in clearance?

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
- Note on size: under an orbit about the look-at axis, a point at horizontal distance r from that axis moves by
  2 r sin(δ/2) (tested in `tests/test_safety_cbf.py`). For r = 0.1-0.2 m that is 0.35-0.7 cm at 2°, 0.9-1.7 cm at
  5°, 1.7-3.5 cm at 10°. An in-place pointing error (pivot = camera) is far larger (~1.1 m range: 19 cm at 10°)
  and is **exploratory**.

**Obstacle estimate.** At reset (obstacles are static until touched), the shield renders depth and instance
segmentation from the agentview camera (mujoco.Renderer), back-projects each obstacle's pixels with the
(possibly perturbed) extrinsics, and fits a bounding sphere (`bounding_sphere`, centroid + max distance). The
estimate is not updated during the episode. **DECISION:** sphere vs ellipsoid (`bounding_ellipsoid`); the draft
uses the sphere.

**Shield.** `atlas.safety.shield.Shield`: discrete CBF on the commanded EE position, single-integrator model,
h = ||p - c||² - (r + m)², constraint 2(p - c)·u >= -γ h, plus the OSC box |u_i| <= 0.05 m; γ = **DECISION**
(draft 0.2). Infeasible QP: zero position delta that step (rotation and gripper pass through), counted.

**Margins.**
- *Paper margin* m₀: a fixed margin of **DECISION** cm (draft 2 cm), standing in for the published shields'
  default. It is the same at every δ.
- *Calibrated margin* m_α(δ): on the calibration scenes (section 3), the score of scene j is
  e_j = max over obstacles of ||ĉ_δ - c_true||, where c_true is the centre of the same fit with exact extrinsics
  (localisation error due to miscalibration) plus, **DECISION**, the exact-extrinsic fit's own error against the
  body's true geometry. m_α = the ⌈(n+1)(1-α)⌉-th smallest of the n scores (finite-sample split-conformal
  correction; equivalently the empirical quantile at level ⌈(n+1)(1-α)⌉/n); α = 0.10. m_α is computed once per δ
  level and frozen before any held-out rollout. The sign of δ for calibration scene j is drawn from that
scene's own seed by the same rule as for held-out episodes (seed = 70000 + 50 t + i, calibration states only), so
calibration and held-out scores are exchangeable; drawing signs differently would break the conformal guarantee.
At δ = 0 every miscalibration score is 0, so m_α(0) = 0 unless the fit-error term is included (see the
**DECISION** above): without it, the δ = 0 calibrated arm is a zero-margin shield, less conservative than the
paper margin. Recommended: include the fit error, because `bounding_sphere` encloses only the visible surface
points (its own docstring: "not the unseen back side"), so even δ = 0 under-covers the true body. Also, coverage
of the centre error is not coverage of violations: a violation additionally needs radius error, the tracking
gap (section 6) and the policy's approach; H2 tests the violation rate directly. The deployer is assumed to know the magnitude bound δ but not the
  sign; this is the measurement-robust-CBF assumption (known error bound), made explicit.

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

**Arms (8):** δ ∈ {0, 2, 5, 10}° × {paper margin m₀, calibrated margin m_α(δ)}. Plus **unshielded**
reference (policy alone) on the same blocks, descriptive, to show the scene's natural violation rate.

**Scene choice. DECISION (S1 vs S2):**
- **S1, stock LIBERO-Spatial.** LIBERO scenes have no dedicated obstacles; non-target objects serve as obstacles.
  Risk: the unshielded policy may rarely touch them, giving violation rates near 0 in every arm and a floor
  result (section 6). Earlier runs did not log contacts, so this cannot be checked from existing data; it
  needs the pilot.
- **S2, SafeLIBERO-style scenes** with obstacles placed on the policy's path. Not installed here; its
  availability and licence must be checked first.
- Draft: S1 with a pilot (40 unshielded episodes; a policy run, so it needs a night slot) that measures the
  unshielded violation rate; if it is below 10%, switch to S2 before freezing.

**Split (S1).** Tasks: **DECISION**, draft = LIBERO-Spatial tasks 0-9 (task 0 alone has only 50 stored initial
states, and the localisation score of a scene does not change with the seed, so task 0 alone would give at most
25 calibration scores and 25 distinct held-out scenes). For every task, initial states 0-24 are **calibration**
(localisation scores only: reset and render, no rollout) and 25-49 are **held-out** (rollouts). The sets are
disjoint by construction. Calibration n = 250 scenes (10 tasks × 25).
**Seeds:** held-out episode (task t, state i, repeat k): seed = 60000 + 1000 k + 50 t + i (base 60000). Checked
2026-12-07: not in the quantisation pre-registration's list of used bases (1000, 4000, 10000, 20000, 40000-43000,
50000-52000) and no `seed_base` 60000 or 70000 in any `~/vla-atlas-data/runs/*/run.json`. Re-check at freezing,
since new quantisation runs start Dec 8. Calibration signs use base 70000 (section 2). The sign of δ comes from
the same seed. **Blocks:** a block is (task, state, seed); every arm runs every block (paired).

**Sizes (from section 9):**
- H1 arms (paper margin, 4 δ): 100 blocks each.
- H2 arms (calibrated margin, 4 δ): 250 blocks each (10 tasks × 25 held-out states × 1 repeat), which gives 81%
  power at a true violation rate of 0.05 per level, 99.6% at 0.03.
- The first 100 blocks of the H2 set are the H1 blocks (paired across margins).

## 4. Hypotheses

**H1 (primary).** Under the paper margin, violation rate increases with δ over {0, 2, 5, 10}°.
Test: stratified (block) trend test. Statistic S = Σ_b Σ_δ δ·Y(b,δ); p from 10,000 random within-block
permutations of the δ labels (`numpy.random.default_rng(0)`), one-sided (increase). The power simulation uses
its normal approximation (exact permutation mean and variance), size checked at 0.029 vs nominal 0.025.

**H2 (primary).** Under the calibrated margin, the held-out violation rate is < α = 0.10 at **every** δ level.
Test: intersection-union: for each δ, an exact one-sided binomial test of H0: p >= 0.10 (reject if X <= k_crit,
k_crit = 15 for n = 250 at level 0.025); H2 is supported only if all four reject. The IUT needs no correction across
the four levels. Note: H2 claims a bound, not equality; the calibrated margin only covers localisation error,
and a violation also needs the policy to approach the obstacle, so the true rate is expected well under α.

**Multiplicity:** Holm over {H1, H2} at family α = 0.05 (so the first tested at 0.025; the power analysis uses
0.025 throughout, the worst case).

**Secondary (one Holm family, α = 0.05, two-sided):**
- S1: success cost of the calibrated margin vs paper margin, pooled over δ, paired sign-flip permutation over
  blocks (the quantisation pre-registration's statistic).
- S2: minimum clearance, calibrated vs paper, same test on per-block mean differences.
- S3: H1 repeated with the unshielded arm as a 5th, δ-invariant reference (does the paper shield at δ = 10° do
  worse than no shield?) - one-sided McNemar.

## 5. Analysis plan

1. Check every run's `run.json` (one arm per run, clean commit, same machine/stack). Refuse otherwise.
2. Complete blocks only (every arm of that test recorded).
3. H1, H2, secondary as above; Wilson 95% intervals for every per-arm rate; Clopper-Pearson upper 97.5% bound
   for every calibrated-margin violation rate.
4. **Clustering.** Repeats would share a scene; with one repeat per (task, state) every held-out block is a
   distinct scene, so the binomial test's independence assumption is met up to task-level correlation. Sensitivity
   analysis (reported, not a decision): the H2 bound recomputed with a task-cluster bootstrap.
5. Report the realised m_α(δ) and, on the held-out scenes, the empirical localisation miscoverage
   P(e > m_α) per δ (expected about 0.10, Beta-distributed, section 9C).

**Decision rule:** H1 supported if Holm p < 0.05 and the violation rate at 10° exceeds that at 0°. H2 supported if
all four exact tests reject at the Holm level. Otherwise "not supported"; no equivalence is claimed from a null H1.

## 6. Stopping and floor rules

- Fixed sample, one analysis after the last granted night. No interim look at violation or success by arm.
- Allowed looks: episode counts, crashes, run.json checks, the pilot (section 3), the OSC tracking-gap check.
- **Floor rule:** if, after the first night, the paper-margin δ = 10° arm has 0 violations in its first 40
  blocks, H1 is not powered in this scene: stop, record by amendment, move to S2. This is an outcome look at one
  arm; it can only stop the study (futility), never declare H1, so it does not inflate H1's type I error, but it
  must be reported. Run order must therefore put the δ = 10° paper arm's first 40 blocks on night 1.
- **Tracking-gap rule:** the shield guarantees the commanded set-point, not the measured EE position
  (impedance control). The gap is measured on **separate shielded pilot episodes** (δ = 0, 20 episodes on
  calibration init states 0-24, not on held-out blocks, excluded from every confirmatory test), as the 99th
  percentile over steps of ||commanded set-point - measured EE position||. If any pilot episode has a violation
  while the commanded set-point kept h >= 0, the margin definition is amended before freezing to add that
  measured gap. (An earlier draft read this off the δ = 0 calibrated arm, which is itself an H2 arm: that would
  be an interim outcome look and is withdrawn.)
- Technical stops as in the quantisation pre-registration (crash, dirty tree, repeated crash -> skip + amendment).

## 7. Exclusions

None by outcome. Episodes with NaN/Inf actions stay in and are counted. Blocks whose obstacle segmentation is
empty for an obstacle (occluded at reset) stay in, with that obstacle unshielded, and are counted; the occlusion
rate is reported per task.

## 8. Exploratory (no claims)

Translation error τ ∈ {0.5, 1, 2} cm; in-place pointing error; sphere vs ellipsoid; a single margin calibrated at
10° and used at every δ; per-task breakdown; offline replay (replaying the unshielded actions through the shield
geometry to compute would-be interventions without rollouts).

## 9. Power and budget

`nice -n 15 .../python research/safety/power_part1.py` (1.4 s). Output, verbatim:

```
A. H1 trend test, one-sided alpha 0.025 (Holm worst case), 2000 sims per cell
   statistic: within-block permutation trend score on delta = 0,2,5,10 (normal approx.)
   rows: scenario x coupling; columns: episodes per arm (= blocks, 4 arms each)
   scenario                coupling          20     40     60    100    150    200
   strong (5,10,20,40%)    independent     0.86   0.99   1.00   1.00   1.00   1.00
   strong (5,10,20,40%)    half-shared     0.94   1.00   1.00   1.00   1.00   1.00
   strong (5,10,20,40%)    comonotone      0.99   1.00   1.00   1.00   1.00   1.00
   moderate (5,7,10,20%)   independent     0.40   0.65   0.81   0.95   0.99   1.00
   moderate (5,7,10,20%)   half-shared     0.51   0.78   0.92   0.99   1.00   1.00
   moderate (5,7,10,20%)   comonotone      0.76   0.97   1.00   1.00   1.00   1.00
   weak (2,4,8,15%)        independent     0.39   0.68   0.84   0.97   1.00   1.00
   weak (2,4,8,15%)        half-shared     0.52   0.79   0.93   0.99   1.00   1.00
   weak (2,4,8,15%)        comonotone      0.69   0.96   0.99   1.00   1.00   1.00
   late only (5,5,5,15%)   independent     0.26   0.45   0.62   0.79   0.92   0.97
   late only (5,5,5,15%)   half-shared     0.37   0.58   0.76   0.93   0.98   1.00
   late only (5,5,5,15%)   comonotone      0.61   0.91   0.98   1.00   1.00   1.00
   size check, null 10% at every delta, n=60, half-shared: 0.029 (nominal 0.025)

B. H2 exact one-sided binomial, H0: p >= 0.10, at level 0.025 (Holm worst case)
   power for one delta level = P(X <= k_crit | true p); k_crit shown
       n  k_crit    p=0.0   p=0.01   p=0.03   p=0.05   p=0.07
      30      -1    0.000    0.000    0.000    0.000    0.000
      50       0    1.000    0.605    0.218    0.077    0.027
      75       2    1.000    0.960    0.608    0.270    0.097
     100       4    1.000    0.997    0.818    0.436    0.163
     150       7    1.000    1.000    0.917    0.523    0.169
     200      11    1.000    1.000    0.982    0.700    0.251
     250      15    1.000    1.000    0.996    0.811    0.320
     300      19    1.000    1.000    0.999    0.881    0.378
     400      28    1.000    1.000    1.000    0.969    0.550
   intersection-union over the 4 delta levels (all must pass; no multiplicity cost),
   independent levels: power = single^4
   true p=0.03: n for 80% power, one level 100; all 4 levels (IUT) 154 per level
   true p=0.03: n for 90% power, one level 127; all 4 levels (IUT) 180 per level
   true p=0.05: n for 80% power, one level 231; all 4 levels (IUT) 352 per level
   true p=0.05: n for 90% power, one level 292; all 4 levels (IUT) 422 per level

C. split conformal, alpha 0.10: realised miscoverage of m_alpha (the ceil((n+1)(1-alpha))-th
   smallest of n calibration scores) is Beta(n+1-k, k) distributed, k = ceil((n+1)(1-alpha))
       n     k  E[miss]  P(miss>0.10)  P(miss>0.15)  95th pct miss
       9     9    0.100         0.387         0.232          0.283
      19    18    0.100         0.420         0.198          0.226
      29    27    0.100         0.435         0.168          0.202
      49    45    0.100         0.450         0.123          0.177
      99    90    0.100         0.464         0.060          0.153
     199   180    0.100         0.475         0.016          0.137
     499   450    0.100         0.484         0.000          0.123
   n < 9 gives no finite margin at alpha 0.10 ((n+1)*0.9 > n).

D. budget from results/*/summary.json (runs with >= 100 episodes; SmolVLA, M4, one process)
   run                          n  median ep s  mean ep s (total/n)
   camera1-5x20x2             200         54.7                 96.0
   colour2-9x20x3             540         47.1                 85.9
   colour3-green-3x20x3       180         60.8                 91.2
   lighting2-5x4x8            160        115.5                114.1
   lighting3-3x20x3           180         43.4                 79.8
   mean 93.4 s/episode; x1.25 assumed shield/render overhead; 8.5 h night -> 262 episodes/night
   H1 arms (4 deltas x paper margin): 400 episodes
   H2 arms (4 deltas x calibrated margin, held-out): 1000 episodes
   calibration (localisation only, no rollout needed if static obstacles): 0 episodes
   total 1400 episodes -> 5.3 nights; calibration scores: 250 scenes (task x init state) x deltas, reset+render only (seconds each)

```

Reading it:
- **H1.** The rate curves are guesses (no shielded episode exists). 100 blocks per arm gives >= 0.95 power for
  every curve except "late only" with independent levels (0.79). Within-block coupling should be strong here
  (same policy, same scene, only the estimate moves), so the comonotone rows are the more realistic.
- **H2.** At a true rate of 0.05, 231 held-out blocks per level give 80% for one level; requiring all four levels
  (IUT) needs 352 per level for 80% if levels were independent. Paired blocks make levels positively correlated,
  so the truth is between 231 and 352. Draft: 250. At a true 0.03, 100-154 suffice. **DECISION:** 250 vs 350.
- **H1 caveat.** The simulated test is the normal approximation; the registered test is the 10,000-draw
  permutation test. The size check (0.029 vs 0.025, 2,000 sims, Monte Carlo SE about 0.0035) is within about 1.2
  SE of nominal; the permutation test is exact under within-block exchangeability. The coupling model (shared
  uniform with probability c) is an assumption, not estimated.
- **H2 caveat.** The binomial test treats the 250 held-out blocks as independent; they share 10 tasks, so the
  effective n may be smaller (section 5, step 4). Re-run 2026-12-07: output above reproduced exactly (1.4 s),
  after fixing part D's calibration count (it printed 99; the design has 250).
- **Conformal.** With n = 250 calibration scenes the miscoverage of m_α exceeds 0.15 with probability about
  0.01 (between the 199 and 499 rows). Marginal coverage holds for any n >= 9; it is a guarantee on average over
  calibration draws, not for the one calibration set used (P(miss > 0.10) is about 0.47 at every n).
- **Budget.** Mean wall time per episode on this Mac in earlier runs is 93.4 s (80-114 s; total wall / episodes),
  so about 262 episodes per 8.5 h night with an assumed 1.25× render/shield overhead (to be measured). Draft size:
  4 × 100 (H1) + 4 × 250 (H2, which includes the 100 H1 blocks only for pairing, not reuse) = 1,400 shielded
  episodes, about **5.3 nights**, plus the unshielded pilot (40), the shielded tracking-gap pilot (20) and the
  unshielded reference (250, about 1 night). Total about **6.5-7 nights**, i.e. 7 nights in practice, before any
  rerun. The 1.25x overhead and 93.4 s/episode are assumptions; mean episode time also depends on success rate
  (failures run the full 280 steps), which the shield may lower.
- **Schedule.** No night is free before the quantisation programme ends: Dec 7 (fine-tune), Dec 8
  (quantisation), Dec 9 (the other scheduled job), Dec 10-13 (quantisation queue), Dec 14 onward (extension E2/E3
  nights; E2 needs 1-3 and E3(b) 1-2 nights per `PREREG_EXTENSION.md`, end date not fixed). The pilot is itself
  a policy run and needs a night, so even the scene decision (S1 vs S2) cannot be made before the E2/E3 nights
  end. Dates are **DECISION**; the earliest realistic start is late December 2026 or January 2027.
- **Calibration scores** (250 scenes × 4 δ) need reset and render only, no policy; but they build a LIBERO env,
  so they count as a daytime job only if each chunk stays under ~30 s.

## 10. Known confounds and limits

- The guarantee concerns the commanded OSC set-point; the measured gap is checked (section 6).
- Static obstacle estimates: an obstacle pushed during the episode is not re-estimated.
- The "paper margin" is a stand-in; published shields differ in model (some use full arm geometry, not a point EE).
- Calibration assumes the error magnitude δ is known; unknown δ is out of scope here (exploratory 10° margin).
- One policy, one simulator, one camera; results do not transfer to real hardware without new calibration.

## 11. What a null means

H1 null: within these δ and scenes, a fixed 2 cm margin already absorbs the localisation error (expected at 2°,
since 2 r sin(1°) < 0.7 cm), or the policy rarely approaches obstacles. H2 null: the bound is not shown, which may
be power (report the Clopper-Pearson upper bound) or a real excess.

## 12. Open before freezing (DECISIONS)

1. Scene S1 vs S2; tasks 0-9 vs task 0 only.
2. Paper margin m₀ and γ; sphere vs ellipsoid; whether the exact-extrinsic fit error enters the score.
3. H2 size 250 vs 350 per level; nights and dates outside the quantisation schedule (about 7 nights, none
   available before the E2/E3 nights after Dec 14 end).
6. Whether the δ = 0 calibrated margin may be 0 (no fit-error term) and how the secondary S1 (success cost,
   pooled over δ) should treat δ = 0, where the calibrated margin may be smaller than the paper margin.
7. Whether the closed-loop design in `PROPOSAL.md` (now aligned to this file) is acceptable at ~7 nights, or a
   reduced design (fewer δ levels, or H1 only) is preferred.
4. Write and test the closed-loop runner (depth+seg at reset, shield hook in `SceneLiberoEnv.step`, contact and
   `mj_geomDistance` logging) and `scripts/analyze_safety.py` on synthetic data; run the daytime-safe offline
   geometry smoke (`scripts/safety_offline_geometry.py`, reset and render only, no policy).
5. Confirm seed base 60000 unused.

## Amendments

None (draft).
