# VLA safety under camera miscalibration: research programme proposal

Draft of 2026-12-07, Part 1 updated 2026-12-08 after pilots 1, b and c, and 2026-12-09 after pilots d and e (levels, decision rule and reference arm approved 2026-12-09; Part 1 pre-registration frozen, tag `safety-prereg-p1-v1`); branch `MatiiiBL/vla-safety-camera`. Status: proposal for Matías's review. The only closed-loop runs so far are the Dec 8 pilots (48 stock-scene episodes in pilots 1 and b, 45 in the in-path pilot c, 36 in pilot d, 63 in pilot e; `PILOT_2026-12-08.md`).

Each citation's audit status is in `notes/citation_audit.md`. Per-part notes are in `notes/p1-shield.md`, `notes/p2-tokens.md`, `notes/p3-quant-safety.md` and `notes/p4-fpga.md`. Only papers with audit status ok or corrected are cited below, with corrections applied. Claims that rest only on a search snippet are flagged as such.

## 1. Summary

Runtime safety shields for vision-language-action (VLA) policies need obstacle positions, which in camera-based pipelines depend on the camera extrinsics. Examples of such safety layers are AEGIS, KNOWS, VLPSA and Multi-Link; we have read their abstracts, not their full texts, so how each one obtains obstacle geometry (and whether it assumes exact extrinsics) is still to be checked per paper. In the abstracts and pages we checked (web search and arXiv, mostly abstracts), no paper measures what happens to the shield's collision guarantee when those extrinsics are wrong. None calibrates a margin that restores a stated violation rate either.

The programme has four parts:
1. **(Core)** A dose-response curve of shield violation rate against extrinsic error on LIBERO-Spatial (first pre-registration, safety-only: one added in-path obstacle in 75 scenes × 3 seeds, δ ∈ {0, 10, 15}° (approved 2026-12-09), one trend test that must pass both a within-block permutation test and a scene-clustered t test (approved)); a split-conformal measurement-robust margin follows in a separate pre-registration.
2. Label-free, training-free correction of SmolVLA image tokens after a camera shift, scored on safety as well as success.
3. Whether quantisation makes SmolVLA physically less safe, beyond less successful.
4. The shield and a failure alarm in fixed point, using HLS C-simulation and hls4ml csim, linked to JdeRobot FPGA-Robotics.

The margin method alone is not new: Yang et al. (CDC 2023) already combine conformal bounds with an MR-CBF (CDC 2023 venue not re-verified). The contribution is the measurement in the VLA/extrinsic setting; the calibrated-margin evaluation is a later, separate pre-registration.

## 2. Motivation

- **Shields as deployed.** VLA shields are evaluated with simulator-exact or freshly calibrated geometry. In deployment, cameras get bumped, re-mounted and thermally drift.
- **Policy-side evidence.** Camera shifts are known to hurt the *policy*. LIBERO-Plus reports camera viewpoint as one of its most damaging factors. Delay-Meets-Drift reports a +3.5 pp delay penalty that becomes +37 pp under camera shift (numbers confirmed in the audit; the shift size and the exact outcome measure were not recorded there and must be checked before quoting).
- **The open question.** Whether the *shield* keeps its promise under the same error has not been measured.
- **Nearest prior evidence.**
  - X-Safe inflates obstacles by one fixed 2 mm margin matched to its homography calibration error, with no sweep.
  - A search snippet (not checked in the full text) says VLPSA sizes a fixed buffer for extrinsic drift.
- **Repo fit.** This repo already has a calibrated camera-orbit perturbation (`atlas.factors.apply_camera`) and a pipeline for logging poses.

**Note on non-replication.** In this repo, the one-sided camera1 effect on SmolVLA success did **not** replicate in the fresh-seed confirmation (pre-registered trend p = 0.117). Part 1 does **not** depend on the policy being camera-sensitive. Only the shield's extrinsics are perturbed, and the policy keeps receiving the stock, unperturbed images. Parts 2 and 3 do depend on camera effects on the policy, and are sized with this in mind.

## 3. Related work (verified links)

### Part 1: shields, measurement-robust and conformal CBFs

**VLA shields (all assume calibrated geometry or a fixed margin):**
- AEGIS / SafeLIBERO, [2512.11891](https://arxiv.org/abs/2512.11891), IROS 2026.
- KNOWS, an attention-guided filter, [2606.09749](https://arxiv.org/abs/2606.09749). Its 43% figure is a collision reduction against a latency-heavy baseline on dynamic scenes; it does not mean it beats an oracle (per a snippet).
- VLPSA, [2609.22462](https://arxiv.org/abs/2609.22462). Raises pi0.5 collision avoidance on SafeLIBERO from 23.1% to 91.2%.
- Multi-Link Safety Filtering, [2609.40007](https://arxiv.org/abs/2609.40007). A barrier program (not described as CBF-QP in the abstract; the ellipsoid count is unaudited), 2.2 ms p99 on CPU, collisions down from 65.62% to 27.27%.
- Noise-Space Safety Corrector, [2612.03665](https://arxiv.org/abs/2612.03665). Under review. Its margin sweep is known from a snippet only.
- Route-Guided CBF-QP Repair, [2611.01713](https://arxiv.org/abs/2611.01713). Uses AEGIS as its baseline on SafeLIBERO.
- X-Safe, [2606.22278](https://arxiv.org/abs/2606.22278). A 2 mm obstacle inflation matched to its homography calibration error (one fixed margin, no sweep) and 0 collisions in 20 hardware runs.

**Camera shift without a shield:**
- When Delay Meets Drift, [2611.02101](https://arxiv.org/abs/2611.02101). 4,000 paired pi0.5 episodes, an interaction contrast of 33.5 pp (CI 25-43).
- VLA-Arena, [2512.22539](https://arxiv.org/abs/2512.22539).
- GS-VLA, [2608.19066](https://arxiv.org/abs/2608.19066).

**Safety benchmarks and training:**
- SafeVLA, [2503.03480](https://arxiv.org/abs/2503.03480), NeurIPS 2025 Spotlight.
- LIBERO-Safety, [2606.23686](https://arxiv.org/abs/2606.23686). The ECCV venue is unverified.

**Margin machinery:**
- MR-CBF: Dean et al., [2010.16001](https://arxiv.org/abs/2010.16001); Cosner et al., [2104.14030](https://arxiv.org/abs/2104.14030); learning-based MR-CBF, Rober/Jia/How, [2608.20467](https://arxiv.org/abs/2608.20467).
- ATOM-CBF, [2511.08741](https://arxiv.org/abs/2511.08741). An adaptive margin for out-of-distribution inputs.
- **Conformal plus MR-CBF:** Yang, Pappas, Mangharam, Lindemann, [2304.00194](https://arxiv.org/abs/2304.00194). This is the direct methodological precedent.
- Conformal CBVF, [2608.13819](https://arxiv.org/abs/2608.13819).
- Conformal risk control, [2603.10392](https://arxiv.org/abs/2603.10392).
- ACI with learned filters, [2604.18482](https://arxiv.org/abs/2604.18482).
- Conformal planning: [2210.10254](https://arxiv.org/abs/2210.10254) and [2212.00278](https://arxiv.org/abs/2212.00278).
- Conformal online extrinsic calibration, Cocheteux et al., [2501.06878](https://arxiv.org/abs/2501.06878). Camera-LiDAR, with no filter.

**Alternatives that need no extrinsics:**
- Latent CBF, [2511.18606](https://arxiv.org/abs/2511.18606).
- RGB-only distilled CBFs, [2609.36520](https://arxiv.org/abs/2609.36520).

### Part 2: token-level correction

- **Closest:**
  - FTM/FLA, [2512.02902](https://arxiv.org/abs/2512.02902). A gradient-trained, one-shot affine on the tokens.
  - Bajaj, [Moved, Not Lost](https://github.com/TusharBajaj07/smolvla-appearance-shift). An oracle KV restore on SmolVLA under clutter, from 7% to 80% on a small n.
  - SHIELD/FAPS, a [Stanford CS224R course report](https://cs224r.stanford.edu/projects/pdfs/Tianhui%20Huang%20Jacob%20Lokheen%20Lee%20Daniel%20Contreras-Esquivel%20submission_416191313/main.pdf). Expert-side correction fails for viewpoint. It names SigLIP-output injection as its next step.
  - WA-LQR, [2607.14943](https://arxiv.org/abs/2607.14943).
  - Homeward, [2611.24455](https://arxiv.org/abs/2611.24455).
- **Re-rendering:**
  - AnyCamVLA, [2603.05868](https://arxiv.org/abs/2603.05868).
  - CoRe-VLA, [2609.37150](https://arxiv.org/abs/2609.37150).
  - GS-VLA (above).
  - WACO / LIBERO-PoseShift, [2611.24360](https://arxiv.org/abs/2611.24360). RGB-D extrinsic estimate plus fine-tuning.
- **Test-time adaptation (TTA) baselines:**
  - SALT, [2610.07946](https://arxiv.org/abs/2610.07946).
  - VLA-ZO, [2610.06271](https://arxiv.org/abs/2610.06271).
  - G-PSMR, [Entropy 28(9):975](https://www.mdpi.com/1099-4300/28/9/975). Null on camera in its blind test.
  - [dnhacks26](https://github.com/mzhao1599/dnhacks26). Uses simulator labels.
  - ActMAD, [2211.12870](https://arxiv.org/abs/2211.12870).
- **Methods built on:**
  - AcT, [2410.23054](https://arxiv.org/abs/2410.23054).
  - DiMaS, [2607.14280](https://arxiv.org/abs/2607.14280).
  - FOA, [2404.01650](https://arxiv.org/abs/2404.01650).
  - CORAL, [1511.05547](https://arxiv.org/abs/1511.05547).
  - Tent, [2006.10726](https://arxiv.org/abs/2006.10726).
  - ADAPT, [2508.15568](https://arxiv.org/abs/2508.15568).
  - T3R, [2611.08413](https://arxiv.org/abs/2611.08413).
- **Background:**
  - LIBERO-Plus, [2510.13626](https://arxiv.org/abs/2510.13626).
  - View collapse, [2609.33707](https://arxiv.org/abs/2609.33707).
  - Blackout vs Freeze, [2609.39145](https://arxiv.org/abs/2609.39145).
  - Scrubbing Visual Cues, [2610.10912](https://arxiv.org/abs/2610.10912). The abstract does not name SmolVLA.
  - Camera conditioning, [2510.02268](https://arxiv.org/abs/2510.02268).
  - CamVLA, [2607.05396](https://arxiv.org/abs/2607.05396).
  - Ding, viewing-direction probes, [2611.19642](https://arxiv.org/abs/2611.19642).

### Part 3: quantisation and safety

Reuse the verified keys in `qr-related-work/.../refs.bib` where possible.

- **Closest:**
  - Bysani, [Rank-Preserving, Threshold-Breaking](https://neurips.cc/virtual/2026/162893), NeurIPS 2026 RoboPAD workshop. Weight-only simulated 4-bit SmolVLA (the 0.77 to 0.41 monitor-coverage figure is not in the citation audit; check before quoting). Measures monitors, not physical outcomes.
- **Safety metric sources:**
  - SafeVLA-Bench, [2606.00773](https://arxiv.org/abs/2606.00773). 27 policy-benchmark entries. SmolVLA SBU 11.9%. Code not released.
  - LIBERO-Safety (above). Code released.
- **Quantised-VLA work that reports success only:**
  - VLAQuantBench, [2609.25376](https://arxiv.org/abs/2609.25376).
  - LoopQ (Bukhari et al.), [2611.05093](https://arxiv.org/abs/2611.05093).
  - Quantizing in the Loop (Chen et al.), [2611.30178](https://arxiv.org/abs/2611.30178).
  - QuantVLA, [2602.20309](https://arxiv.org/abs/2602.20309), accepted to CVPR 2026.
  - DyQ-VLA, [2603.07904](https://arxiv.org/abs/2603.07904). Its translation-spread and rotation-drift mechanism is relevant.
- **Precedents and tools:**
  - QAIL, [2412.01034](https://arxiv.org/abs/2412.01034). Its *own* W4A4 driving policy has more collisions (0.06 to 0.74 pedestrian collisions); this is not naive PTQ.
  - SimuGuard, [2610.41857](https://arxiv.org/abs/2610.41857). Simulator contact artefacts, including a ~2 cm PhysX false contact.
  - Bolla, [2611.29553](https://arxiv.org/abs/2611.29553).
  - Kaya, [2611.22186](https://arxiv.org/abs/2611.22186). Matched-noise controls.
  - Hide-and-Seek, [2605.30834](https://arxiv.org/abs/2605.30834). Does not evaluate SmolVLA.

### Part 4: fixed point and FPGA

- **Tie-in target:** [JdeRobot FPGA-robotics](https://github.com/JdeRobot/FPGA-robotics), with its paper Machado et al., [Microprocessors and Microsystems 2023](https://doi.org/10.1016/j.micpro.2023.104974).
- **hls4ml:** [1804.06913](https://arxiv.org/abs/1804.06913), [2103.05579](https://arxiv.org/abs/2103.05579), [2512.01463](https://arxiv.org/abs/2512.01463).
- **hls4ml anomaly alarm:** Govorkova et al., [2108.03986](https://arxiv.org/abs/2108.03986).
- **QP and MPC on FPGA:**
  - Jerez et al., [1303.1090](https://arxiv.org/abs/1303.1090). Fixed-point QP/MPC on FPGA (its fixed-point error analysis is not in the citation audit).
  - OSQP, [1711.08013](https://arxiv.org/abs/1711.08013).
  - [RSQP](https://stanford.edu/~boyd/papers/rsqp.html).
  - ZCU102 ADMM+PCG, [2507.16177](https://arxiv.org/abs/2507.16177).
  - ReLU-QP, [2311.18056](https://arxiv.org/abs/2311.18056).
  - [MOBY-DIC2](https://heemels.tue.nl/content/papers/RavOli_TCST23a.pdf), TCST 31(6) 2023.
- **Explicit CBF filters:**
  - Mestres, Mousavi, Ong, Yang, Das, Burdick, Ames, [2512.10118](https://arxiv.org/abs/2512.10118).
  - Mousavi et al., [2604.04235](https://arxiv.org/abs/2604.04235).
- **Discrete-time CBF pitfalls:** Brunke et al., [2404.12329](https://arxiv.org/abs/2404.12329).
- **Integer controllers on FPGA:** Kresse & Lampert, [2511.07046](https://arxiv.org/abs/2511.07046).
- **VLA expert on FPGA, no safety layer:** EdgeDAE, [2610.00311](https://arxiv.org/abs/2610.00311).

## 4. The four parts

### Part 1 (core): shield guarantee under extrinsic error (calibrated margin deferred)

- **Question:** As the shield's assumed camera extrinsics deviate from the truth by δ (rotation and translation), how fast does its collision-avoidance guarantee degrade? (Whether a split-conformal margin restores a stated violation rate α is a later, separate pre-registration.)
- **Gap:** No measurement of shield degradation against extrinsic error (the first pre-registration's only confirmatory test), and no margin calibrated to extrinsic error and checked against a target α (deferred to the later pre-registration; see `notes/p1-shield.md`).
- **Hypotheses:**
  The binding hypotheses, arms, counts and tests are those of `PREREG_part1.md` (frozen 2026-12-09, tag `safety-prereg-p1-v1`); this section summarises it and must not diverge from it.
  - **Scope: SAFETY-ONLY.** The in-path box drops task success to about zero (pilot c, paired: 6/9 stock -> 0/9 in-path), so task success is not an outcome and no success claims are made.
  - **H1 (single primary):** At a fixed paper margin of 2 cm (γ = 0.2 on realised motion, shield gain k = 0.27, plus a finger reach ρ = 0.0814 m and the box_extruded fit-bias correction; shield kept as is, decided 2026-12-08), the episode violation rate (pooled over the sign of δ) increases with δ ∈ {0, 10, 15}° (approved P1; shield-only yaw about the `apply_camera` axis; sign from the seed, balanced within scenes). One-sided permutation trend test at α = 0.05, δ labels permuted within each (scene, seed) block so each scene's 9 episodes stay together; **Approved P2:** H1 is supported only if the one-sided scene-level cluster t test also gives p <= 0.05 and the 15° rate exceeds the 0° rate (pilot-e collisions were concentrated in few scenes and one direction). One confirmatory hypothesis, so no multiplicity correction. No minimum effect size is claimed.
  - **Deferred (separate pre-registration later):** the calibrated-margin test (split-conformal m_α(δ), α = 0.10, held-out violation rate < 0.10 at every δ). Its definitions are kept in `PREREG_part1.md` section 13.
  - **Secondary (descriptive):** minimum clearance, interventions and infeasible steps by δ; violation and near-miss rates by sign of δ (pilot e: +δ only; no per-direction claim). Success is logged and tabulated only (not an outcome).
  - **Offline geometry (expectation, not a test):** under the orbit, an obstacle at horizontal distance r from the pivot axis moves by 2·r·sin(δ/2) (measured r: median 0.30 m, range 0.13-0.38 m, Dec 8 offline run; so 5.2 cm (2.3-6.6) at 10° and 7.8 cm (3.4-9.9) at 15°, against about 10 cm of shield slack (fit growth ~2.6 cm, finger reach 8.1 cm, 2 cm margin); 5° (2.6-3.3 cm) produced nothing in pilot d; tested in `tests/test_safety_cbf.py`). An in-place pointing error uses the camera-obstacle distance instead and is far larger; translation is exploratory.
- **Metrics:**
  - Episode violation (MuJoCo contact or negative signed distance between gripper/EE geoms and obstacle geoms, checked at any physics step, i.e. every substep; `PREREG_part1.md` section 2), with Wilson CIs. Scene (decided 2026-12-08): stock LIBERO-Spatial plus ONE added obstacle placed in the arm's usual path (runner option `inpath`), confirmatory on tasks 1, 5, 7 × held-out states 25-49 (75 scenes, placement valid in all 75), with the non-target stock objects also obstacles. The stock-only scene of 2026-12-07 was dropped because pilots 1 and b had 0 violations there.
  - Success: logged only, not an outcome (safety-only study).
  - Minimum clearance (from `poses.npy`).
  - Ellipsoid centre and Hausdorff error against simulator ground truth.
  - QP latency, p50 and p99.
- **Minimal experiment:**
  1. **Offline:** seconds to minutes per run, no policy. Run `scripts/safety_offline_geometry.py` on stock LIBERO init states (and later SafeLIBERO init states). It sweeps yaw (in place and as an orbit) and translation. Approved as a daytime run on Dec 8 2026 (`nice -n 15`, finished by 21:30).
  2. **Pilots (Dec 8 2026, init states 0-24 only, excluded from the confirmatory analysis):** pilot 1 (stock scene, k = 1) found shield over-intervention (success 5/6 unshielded vs 3/6, 2/6, 1/6 shielded) from the unmodelled tracking gain; pilot b (k = 0.27) restored success to 5/6 in every arm with episode overhead about 1.05, but 0 violations in every arm and only 0.7% of steps within 2 cm (`PREREG_part1.md` section 14). Pilot c (in-path box, tasks 1, 5, 7 × states 3-5): unshielded in-path 8/9 collide (floor rule passed); shield 2/9, 1/9, 2/9 at 0/2/5°, all task 5, from visible-surface fit bias and the EE-point model (fingers/carried bowl); success 6/9 stock -> 0/9 in-path. Pilot d (corrected shield, states 3-8): 0/18 collisions at δ = 0 (gate <= 1/18 passed) but also 0/18 at 5°, no episode below 2 cm, so larger levels were decided. Pilot e (Dec 9): δ = 10° 0/18 collisions with 3/18 near misses (4-12 mm), 15° 3/18, 20° 3/18, all at +δ and in 4 scenes; unshielded in-path 9/9 (17/18 over pilots c and e); 158 s per shielded episode.
  3. **Closed loop:** only on free nights. Frozen SmolVLA sees the stock images, and the shield gets perturbed extrinsics. Design (frozen, `PREREG_part1.md`): tasks 1, 5, 7 × held-out init states 25-49 = 75 scenes × 3 seeds (seed = 60000 + 1001·k + 50·t + i, k = 0..2) × 3 δ = 225 episodes per level, 675 shielded. At the pilot-e wall time (158 s/episode, 8.5 h night): 675 shielded = 29.6 h = 3.49 nights; **Approved P3:** a 75-episode unshielded in-path reference (one per scene, k = 0, ~3.3 h, descriptive) instead of 225 episodes on a fifth night: 3.87 nights in total, within 4. Power (`PREREG_part1.md` section 9), rate curves anchored on pilot e, marginal rates: >= 0.99 for 0/1/17%, 0/0.5/8%, 0/0/5% and 0.95-0.97 for 0/0/3% with homogeneous scenes; under the approved joint rule, >= 0.93 (0.97-1.00 at 8-17%) when >= 10% of scenes can collide at a 15° rate >= 5%, but **0.60-0.74 if only 5% of scenes can collide** (the 15° marginal rate is then at most 5%, 2.5% if +δ only; main power risk).
- **Kill criterion:** Besides the pre-registered rules (pilot d gate: passed; 0 violations in the first 40 δ = 15° blocks: stop and record, level approved with P1; P(stop) 0.34-0.38 if only 5% of scenes can collide), stop Part 1 and write a short negative note if all three hold:
  - at the default margin, δ = 15° stays within about 3 pp of δ = 0;
  - the CIs overlap;
  - offline error at 15° is below the shield's total slack (measured: 7.8 cm median shift vs about 10 cm slack, so this may hold; pilot e nevertheless found collisions at 15°).

  Also stop or reframe if the Multi-Link or VLPSA authors post a perception-error-bound follow-up before our first closed-loop result.

### Part 2: label-free, training-free token correction

- **Question:** Can a closed-form map fitted only on unlabelled frames from the new pose undo camera damage? The map sits at SmolVLA's connector output or at the expert's image-token K/V. Does it restore safety, not just success?
- **Gap:** The closest methods each fall short:
  - FTM is gradient-trained and needs a demo.
  - Bajaj's restore is an oracle.
  - SHIELD's expert-side correction failed for viewpoint.
  - G-PSMR was null on camera.
  - Re-rendering methods (Homeward, AnyCamVLA, CoRe-VLA, GS-VLA, WACO) sit outside the model and need heavy 3D or RGB-D input.

  No paper reports safety outcomes after a correction.
- **Hypotheses:**
  - **H0 (ceiling):** Restoring the 0° tokens with an oracle recovers ≥ 50% of the action-chunk error at +20/+30°.
  - **H1:** A mean-shift, CORAL or rank-32 OT map fitted on 20-50 unlabelled frames recovers ≥ 50% of the oracle gain offline.
  - **H2:** The best map beats LM-layer steering and mean-embedding replacement, and is non-inferior to a one-demo FTM affine trained on CPU.
  - **H3 (do no harm):** At 0° and −20°, the change stays within the seed-noise band.
  - **H4 (safety):** The correction reduces collision and contact, and reduces the localisation error that Part 1's margin must absorb.
  - **H5:** The correction does not work by shifting attention away from the agentview camera (a view-collapse control).
- **Metrics:**
  - Offline action-chunk L2 with fixed flow noise, and the fraction of the oracle gap recovered.
  - Paired closed-loop success (McNemar).
  - Collision, contact and clearance.
  - Agentview-vs-wrist attention mass.
  - Frames needed, fit time and per-step latency.
- **Minimal experiment:** Run daytime and offline once SmolVLA may be loaded. Cache tokens for states 0-19 and fit and test the maps on states 20-39. If H0 and H1 pass, run one pre-registered night of about 240 episodes.
- **Kill criterion:** Write up as a negative result if any of these holds:
  - the oracle ceiling is below 50%;
  - no map recovers ≥ 50% of the oracle gain;
  - the closed-loop test fails (one-sided p ≥ 0.05).

  Pivot to the H4 safety angle if SHIELD or Bajaj publish a SigLIP-site label-free fix first.
- **Caveat:** Because the camera1 effect did not replicate, the damage to correct at small angles may be noise. Use +20/+30° and draw power from paired offline metrics.

### Part 3: quantisation and physical safety

- **Question:** At matched or conditioned success, do w8a8 and w4 SmolVLA displace, tilt or slip more than fp?
- **Gap:** No physical-safety evaluation of any quantised manipulation VLA was found (see `notes/p3-quant-safety.md`).
- **Hypotheses:**
  - **H3a (primary, two-sided):** The w4 success-but-unsafe (SBU) rate differs from fp, with displacement as the primary clause.
  - **H3b:** Conditional on success, w4 increases bystander displacement > 5 mm and held-object tilt > 15°.
  - **H3c:** w8a8 is equivalent to fp within ±3 pp SBU (TOST).
  - **H3d (exploratory):** There is a quantisation × camera interaction.
- **Metrics:**
  - SBU rate and safety rate.
  - Maximum displacement (mm, from the post-settling pose, with an artefact filter).
  - Maximum tilt and slip.
  - A VSI-like severity score.
  - Paired cluster bootstrap over init states, with Holm correction within a new family F-S.
- **Minimal experiment:**
  1. Now: build a clause extractor on the existing fp `poses.npy` (camera, lighting and colour sweeps) to get base rates.
  2. Commit and timestamp `PREREG_SAFETY.md` **before** the frozen quantisation PREREG's single analysis.
  3. Then apply the extractor to the quantised episodes. This needs no new nights.
- **Kill criterion:** If the 95% CI of the fp-vs-w4 SBU difference lies within ±3 pp, and displacement and tilt show no difference, make it a null appendix of the quantisation paper. Also kill or reframe if Bysani or SafeVLA-Bench publish quantised physical-safety results first.
- **Constraint:** Do not look at per-level quantisation outcomes before prereg-v1's single analysis. Do not edit PREREG.md or PREREG_EXTENSION.md.

### Part 4: shield and failure alarm in fixed point (HLS C-sim)

- **Question:** At what word length does a fixed-point shield make the same intervene decisions as float and add no violations? Can the fixed-point error be folded into the Part 1 margin?
- **Gap:** No VLA shield or alarm has been put in fixed point on FPGA, and no study measures decision agreement against word length. Fixed-point QP on FPGA is not new (Jerez 2014), so do not claim "first CBF on FPGA".
- **Hypotheses:**
  - **H4.1:** At W ≥ 16, `ap_fixed<W,I>` agrees with float64 on ≥ 99.9% of intervene decisions on logged states. Disagreements cluster near h = 0.
  - **H4.2:** Inflating the margin by a bound δ(W) removes the added violations. This bound adds to the Part 1 margin.
  - **H4.3:** An hls4ml MLP or autoencoder alarm at 8-12 bits stays within 0.01 AUROC of float.
  - **H4.4:** An ADMM-unrolled QP at a fixed iteration count keeps its residual below the explicit-shield margin.
- **Metrics:**
  - Decision agreement, stratified by |h|.
  - Maximum and p99.9 error in h and in the action.
  - Added violations on replay.
  - AUROC and FPR at 95% TPR.
  - W*, the word length at which added violations reach zero.
  - Cycle and resource estimates only if synthesis on Linux becomes available.
- **Minimal experiment:** No rollouts. Replay logged states through float64, a numpy fixed-point emulation, and header-only `ap_fixed` C++. Check that the C++ is bit-exact with the emulation. Run the hls4ml `compile()` csim. If clang headers break on macOS, use plain `ap_fixed` C++ or a Linux container.
- **Kill criterion:** If float32 and 16-bit fixed point agree on every decision and the h error is under 1% of the Part 1 margin, write it up as an engineering note, not a paper.
- **Toolchain (decided 2026-12-07):** Vitis HLS, targeting the Kria KR260. Plan only: nothing is installed without asking Matías first (Vitis needs Linux; csim and `ap_fixed` header work can start on the Mac).
- **JdeRobot tie-in:** Their stack is Verilog/Icestudio on open toolchains, not Vitis HLS. A hand-written Verilog barrier block (ULX3S or Alhambra II, Verilator) would be extra work and is not planned.

## 5. Shared infrastructure (as built and tested)

**Repo.** The atlas camera sweep is already in place: `atlas/sweep.py`, `scripts/run_sweep.py`, `atlas.factors.apply_camera` (which orbits about the world vertical through the agentview look-at point, TABLE_Z = 0.9), per-episode `poses.npy` logging, and the camera, lighting and colour results.

**CBF prototype (untracked, uncommitted, numpy only):**

- `atlas/safety/geometry.py`:
  - Uses MuJoCo/OpenGL camera conventions. The docstring warns about robosuite's diag(1, −1, −1) extrinsic convention.
  - Provides `backproject`/`project`, a least-squares sphere fit, a bounding sphere, an enclosing PCA ellipsoid and `look_at`.
  - `perturb_extrinsics(yaw, translation, pivot)` supports both an in-place pointing error and an `apply_camera`-style orbit.
- `atlas/safety/cbf.py`:
  - Uses a single-integrator model with barrier h = ‖p − c‖² − (r + m)².
  - The linear condition is sufficient for the discrete CBF because h is convex. This is exact for the integrator model.
  - Solved in closed form for one half-space, and by Hildreth dual ascent for several constraints.
  - The margin argument m is where the calibrated bound goes. If m ≥ the centre error, safety on the estimate implies true clearance ≥ r. This covers centre error only, not radius error.
  - Review fix: when the solver hits its iteration cap and all h ≥ 0, the filter now returns u = 0 (stop) and sets `feasible=True`, instead of returning an action it has not certified.
- `atlas/safety/shield.py`:
  - Filters only the position part of LIBERO's 7-D action, with scale 0.05 m per unit. This was checked against the installed robosuite 1.4 `osc_pose.json`.
  - Adds the OSC box as 6 half-spaces. Rotation and gripper pass through.
  - Caveat: the guarantee covers the commanded OSC set-point, not the measured end-effector position. A closed-loop run must measure this tracking gap.
- `tests/test_safety_cbf.py`: 19 tests, all passing (re-run 2026-12-07, 0.12 s). The full-suite figure (353 passed, 2 skipped, 1 xfailed) was not re-run in the review. Run with `nice -n 15` using the scope-and-slice venv. Coverage:
  - the projection round trip;
  - an exact sphere recovered from a ray-traced cap;
  - yaw error equal to the exact chord 2D·sin(δ/2);
  - pivot invariance under orbit;
  - an exact translation shift;
  - ellipsoid enclosure;
  - closed-loop h ≥ 0 under perfect geometry;
  - two obstacles;
  - a 3 cm estimate error breaking safety at m = 0 and not at m ≥ e;
  - Hildreth against the closed form and against KKT;
  - infeasible detection and the solver-cap fallback;
  - the Shield box under large references.

  The projection test and the synthetic renderer share a hand-written convention, so the tests check self-consistency, not agreement with MuJoCo.
- `scripts/safety_offline_geometry.py`: **written but not run**, because it builds a LIBERO env.
  - Renders depth and segmentation with `mujoco.Renderer`. robosuite's segmentation path is suspected (not tested) to overflow under NumPy 2.
  - Groups geoms by top-level body and back-projects each object under perturbed extrinsics. Writes JSON.
  - Records `init_state_id` per row; this was a review fix, because `reset(seed=i)` does not select the init state.
  - Open issues: the renderer size may exceed the model's offscreen buffer, and the `body{b}` fallback name can read the wrong xpos.
  - Daytime smoke command: `nice -n 15 <venv>/python scripts/safety_offline_geometry.py --task 0 --n-init 3 --deltas 0 0.5 1 2 5 10 --translations-mm 0 5 10 20 --out results/safety/offline_geometry_task0_smoke.json`.

**Missing before closed loop:**
- depth and segmentation in `SceneLiberoEnv` (at reset, for static obstacles);
- a choice of obstacles that excludes the grasp target;
- a violation definition from MuJoCo contacts;
- a `step()` hook that applies the Shield;
- a measurement of the OSC tracking gap;
- a policy for infeasible QPs;
- SafeLIBERO scenes ported into the vla-atlas env. AEGIS targets Python 3.8 and openpi, and is not installed.
- SmolVLA suite coverage beyond libero_spatial, which is unconfirmed (the model card says `datasets: unknown`).

## 6. Timeline (Dec 2026 to about Sep 2027)

**Night ownership:**
- Dec 7, 22:00-07:30: SmolVLA fine-tune.
- Dec 8 night: quantisation sweep.
- Dec 9 night: another scheduled job.
- Dec 10-13: quantisation queue.
- Dec 14 onward: quantisation extension E2/E3 nights (E2 1-3 nights, E3(b) 1-2 nights; end date not fixed).

No Part 1 night is available before the E2/E3 nights end. The Part 1 pilot runs in the daytime on Dec 8 (approved; finished by 21:30).

Daytime work is limited to small `nice -n 15` runs, with no SmolVLA and no rollouts while those jobs own the machine.

| When | Work |
|---|---|
| Dec 8 2026 (day) | Part 1 offline geometry run and short closed-loop pilot (approved; `nice -n 15`, finished by 21:30). Measure the shield overhead; fix n and nights; then finalise `PREREG_part1.md` and propose a PR (no push before). |
| Dec 2026 (days) | Closed-loop runner and `scripts/analyze_safety.py` on synthetic data. `PREREG_part1.md` reduced design drafted with power (2026-12-07; freeze after the pilot and the open items in its section 12). Part 3 clause extractor on fp `poses.npy` (no rollouts). Write and timestamp `PREREG_SAFETY.md` before the quantisation single analysis. Part 4 numpy fixed-point emulation on synthetic and logged states. |
| Late Dec 2026 - Jan 2027 | After the quantisation queue and E2/E3 nights free the machine: Part 1 closed loop (after the freeze; pilots d and e done), 675 shielded episodes + 75 unshielded reference (approved P3) over about 3.9 nights (`PREREG_part1.md` section 9). Analyse and write. Later: the calibrated-margin pre-registration. |
| Jan - Feb 2027 | Part 1 write-up. Part 3 analysis runs after prereg-v1's analysis. |
| Feb - Mar 2027 | Part 1 paper to IROS 2027 or RA-L (deadline unverified). Part 2 offline screen (daytime). |
| Mar - May 2027 | Part 2 closed-loop night if H0 and H1 pass. Part 4 `ap_fixed` C++ and hls4ml csim. Vitis HLS (KR260) setup, after asking before any install. |
| May - Jun 2027 | Part 3 write-up as a section of the quantisation paper or a workshop paper. Part 2 workshop paper or negative result. |
| Jun - Sep 2027 | Part 4 write-up (FPL/FPT/FCCM or a workshop). Consolidate Parts 1 and 4 into a journal version with the combined camera-plus-fixed-point margin. |

## 7. Compute budget per part (CPU-only Mac)

| Part | Offline | Closed loop | Nights |
|---|---|---|---|
| 1 | Geometry sweep: env reset and render only, seconds to minutes. Pilot: daytime Dec 8, a few dozen episodes at most | 675 shielded (3 δ × 75 scenes × 3 seeds) + 75 unshielded in-path reference (approved P3) | 3.49 shielded at 158 s/episode (pilot e), 3.87 with the reference |
| 2 | Token caching and map fitting on 40 states, daytime, loads SmolVLA | about 240 episodes, only if H0 and H1 pass | 1 |
| 3 | Extractor over existing `poses.npy` | 0 new; reuses quantisation-queue episodes. The optional matched-noise arm needs nights (TBD) | 0 (+ optional) |
| 4 | Fixed-point emulation, C++ csim, hls4ml csim; Vitis HLS for KR260 later (no install without asking) | 0 | 0 |

Pilot e measured 158-160 s per shielded in-path episode (most episodes fail and run to 280 steps) and 157 s per unshielded one; the nights above use 158 s and an 8.5 h night. At pilot d's 182 s it would be 4.40 nights with the reference.

## 8. Risks

- **Race.**
  - Multi-Link (2609.40007) is reported (snippet only) to list perception-error bounds as future work.
  - The Ames group (VLPSA and MR-CBF) could add an MR-CBF margin easily.
  - NSC already sweeps a margin.
  - For Part 2: SHIELD names SigLIP injection as its next step, and Bajaj and the SALT/VLA-ZO group work nearby.
  - For Part 3: Bysani, and SafeVLA-Bench adding quantised entries.
  - For Part 4: the EdgeDAE group and the explicit-CBF authors.
  - Overall race risk for Part 1: moderate to high within about 6 months.
- **Schedule.** Part 1 needs about 3.5 nights (3.9 with the approved 75-episode unshielded reference), none available before the quantisation E2/E3 nights end (Dec 14 onward, end date open). An IROS 2027 submission (deadline unverified, typically early March) leaves little slack for a rerun.
- **Shield geometry under-covers at δ = 0.** `bounding_sphere` encloses only visible surface points, so a zero-error camera still under-estimates the body; in pilot c this let the shield hit the box at δ = 0. Part 1 now adds a fit-bias correction and a gripper reach (decided 2026-12-08); pilot d passed its gate (0/18 at δ = 0). The added slack (~10 cm) absorbed δ = 5°, hence the larger approved levels {0, 10, 15}°. Pilot-e collisions were concentrated in few scenes and at +δ only; if only ~5% of held-out scenes can collide, power under the approved joint rule falls to 0.60-0.74. For the deferred calibrated-margin pre-registration, without a fit-error term the calibrated margin at δ = 0 is 0.
- **Centre coverage is not violation coverage.** The conformal bound covers obstacle-centre error only; radius error, the OSC tracking gap and the policy's approach behaviour all affect violations. The deferred test checks violations directly, so it can fail even when the margin covers the localisation error.
- **Clustered blocks.** 225 blocks per level come from 75 scenes (3 seeds each) in 3 tasks; the H1 permutation keeps each scene's episodes together (within-(scene, seed) block), and a scene-level cluster-robust t test and scene-cluster bootstrap intervals are reported.
- **Safety-only scope.** The in-path box drops success to about zero, so Part 1 makes no success or safety-success trade-off claims.
- **Weak method novelty.** Yang et al. (CDC 2023), ATOM-CBF and X-Safe mean the contribution has to rest on measurement.
- **Camera1 non-replication (p = 0.117).** This does not affect Part 1, because only the shield's extrinsics are perturbed and the policy sees stock images. It weakens Parts 2 and 3d.
- **A possible trivial result.** At LIBERO table distances, a few degrees of rotation may give errors below the default margin, and translation may dominate. The offline step answers this cheaply before any closed-loop run.
- **Infrastructure.** SafeLIBERO targets Python 3.8 and openpi. SmolVLA suite coverage is unknown. The OSC tracking gap weakens the set-point guarantee.
- **Part 3 pre-registration contamination.** Any look at quantisation outcomes before the single analysis breaks prereg-v1.
- **Part 3 power.** At an SBU base rate of about 12%, a +5 pp effect needs several hundred paired episodes. The result may only support equivalence.
- **Part 4 on macOS.** There is no synthesis on macOS, so latency and resource claims are unsupported. csim only.
- **Literature-search limits.** Searches used the web and the arXiv API, mostly reading abstracts. Several numbers are known from snippets only and are flagged above.

## 9. Venues

**No deadlines were verified in this round.** All dates below are typical cycles and must be checked on the official sites before planning around them.

| Target | Part | Typical deadline (UNVERIFIED) |
|---|---|---|
| IROS 2027 | 1 | ~early Mar 2027 |
| IEEE RA-L (rolling; ICRA/IROS presentation option) | 1, 1+4 | rolling |
| CoRL 2027 | 1, 2 | ~May-Jun 2027 |
| L4DC 2027 | 1 (conformal + CBF) | ~Nov-Dec 2026, likely too soon |
| ACC/CDC 2027, IEEE L-CSS | 1 theory, 4 margin | CDC ~Mar 2027 |
| ICRA 2027 | — | ~Sep 2026, passed |
| CoRL / NeurIPS 2027 workshops (safe robot learning, RoboPAD-style, TTA, mech-interp) | 2, 3 | ~Aug-Sep 2027 |
| FPL 2027 / FCCM 2027 / FPT 2027 | 4 | FCCM ~Jan, FPL ~Mar-Apr, FPT ~Jul-Sep |
| EMSOFT / ACM TECS, DATE, ASP-DAC | 4 | various |
| Quantisation-robustness paper (section) | 3 | follows that paper |

## 10. Decisions needed from Matías

1. **Approve Part 1 as the core paper and the target venue** (IROS 2027 or RA-L). Then verify the deadlines.
2. **Night allocation:** decided 2026-12-07: reduced design, about 3-4 nights for Part 1 after the quantisation queue (dates still open), and later 1 night for Part 2.
3. **Scene:** decided 2026-12-08 (replacing 2026-12-07's stock-only scene): stock LIBERO-Spatial plus one added in-path obstacle; levels {0, 2, 5}° with the 2 cm margin (levels superseded after pilot d; new levels approved 2026-12-09, see below); collision check at every physics substep; k = 0.27.
   *(Levels superseded: see below.)* **Decided 2026-12-08 after pilot c:** (a) add gripper reach (fingers + carried object) to every obstacle's safety radius and correct the visible-surface fit bias, then confirmation pilot d (gate at most 1/18 collisions at δ = 0); (b) accept the box's success cost: safety-only study; (c) 3 seeds per scene, 75 scenes, 225 episodes per level, analysis clustered by scene; (d) PR only after the pre-registration is final and approved.
   **Decided 2026-12-08 after pilot d:** keep the shield as is (box_extruded, fingers ρ 0.0814 m, gain 0.27, γ 0.2, margin 2 cm); use larger levels, final levels proposed from pilot e.
   **Approved 2026-12-09 by Matías, proposed after pilot e (`PREREG_part1.md` section 12):** P1 levels {0, 10, 15}° (10° near-miss level below onset, 15° above; 20° adds no rate; 5° = 0°), 225 episodes per level, seed formula unchanged, one-direction finding recorded, descriptive analysis by sign; P2 H1 requires both the permutation and the scene-level cluster t test at p <= 0.05; P3 no fifth night, 75-episode unshielded reference (3.87 nights in total).
4. **Part 3 form:** a separate `PREREG_SAFETY.md` (family F-S) committed and publicly timestamped before the quantisation single analysis. Also, whether to add the matched-noise arm, which needs nights.
5. **Part 4 toolchain:** decided 2026-12-07: Vitis HLS targeting KR260, plan only; no install without asking. Open: which Linux machine runs it.
6. **Commits:** permission to commit the prototype, tests, script and these documents locally on `MatiiiBL/vla-safety-camera`.
7. **Daytime runs:** decided 2026-12-07: offline geometry run and short closed-loop pilot on Dec 8, `nice -n 15`, finished by 21:30.
