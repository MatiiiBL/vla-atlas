# Wildcard scouting: under-explored VLA directions

Scope: VLA research areas outside the four already covered elsewhere (interpretability, failure prediction,
hardware co-design, robustness benchmarks). Date: 2026-12-07. Branch: `MatiiiBL/scout-wildcards`.

The ranking assumes this setup: one M4 MacBook Air (16 GB, MPS, no GPU cluster) running SmolVLA-LIBERO
(`HuggingFaceVLA/smolvla_libero`). A policy call takes a median 530 ms. A failing LIBERO-Spatial episode takes
about 2.5 min (280-step cap) and a failing LIBERO-Long episode about 4.6 min (520 steps). Existing vla-atlas
work:

- Lighting, colour and camera sweeps.
- A camera-robust fine-tune pipeline.
- A pre-registered quantisation study (w8a8, w4g32a8; PREREG frozen at `4c839a5`).

Night slots are booked through Dec 13.

---

## 0. Method

- **Six area scouts.**
  1. Memory and long-horizon execution.
  2. Test-time and in-context adaptation.
  3. Data attribution and curation.
  4. Tactile, force and audio input.
  5. Safety constraints, shielding and runtime monitoring. Failure prediction was excluded.
  6. Sim-to-real and real-to-sim, plus four smaller wildcards: action tokenisation, action
     uncertainty and calibration, language ambiguity and clarification, and evaluation statistics.
- **Sources.** arXiv, Semantic Scholar (including citation lists of SafeLIBERO, SafeVLA-Bench and
  VLAQuantBench), OpenReview (CoRL/RSS/ICRA/NeurIPS/ICLR 2024-2026), GitHub and lab pages.
- **Verification.** Each listed paper was checked on its arXiv abs page for title, authors and ID. Key
  numbers were checked in the full text (HTML or PDF). Each candidate gap was attacked adversarially:
  refutation searches, plus full-text greps of the nearest competitors (for example "safety", "collision"
  and "violation" in every VLA post-training-quantisation paper found).
- **Spot-check in this synthesis.** I re-fetched 7 arXiv pages that the top three directions rely on
  (2610.36420, 2611.02101, 2609.40007, 2512.11891, 2611.30099, 2611.24076, 2610.41609). All matched.
- **Scoring.** Novelty, impact and feasibility on his hardware, each 1-5. Product maximum 125. Scores come
  from the adversarial pass. The one change I made is flagged in Section 3.
- **Where refutation is weaker.** The web-search budget ran out late in several scouts:
  - the memory scout's LIBERO-Long audit and subtask-chaining gaps;
  - the latency-matched TTA comparison;
  - backdoor-defence prior art;
  - the conformal-CBF keyword search;
  - the final "underspecified instruction + action entropy" query.

  The relevant sections say where this applies.
- **Not cited, because unverified or withdrawn:**
  - arXiv 2608.04765 (withdrawn).
  - "TTS-Memory" (not located).
  - "RoboGauntlet" (not found).
  - MMPF, VLA-Forget, SCRIM, TabVLA, "When Attention Betrays", RoboCurate-Bench.
  - These venue claims: SafeDec at ICML 2026, Feasible-Future Decoding at NeurIPS 2026, 2607.01378 at
    NeuS 2026, LIBERO-Safety at ECCV 2026, SCIZOR at ICRA 2026, CronusVLA at AAAI 2026, and MEM in pi0.7.

---

## 1. Annotated list of the most relevant verified works (38)

### 1.1 Evaluation statistics and sim-to-real

1. **SIMPLER: Evaluating Real-World Robot Manipulation Policies in Simulation.** Xuanlin Li, ..., Ted Xiao.
   CoRL 2024. https://arxiv.org/abs/2405.05941
   The original real-to-sim suite. It introduced MMRV and reports sim-real agreement as point estimates
   (about 1,500 real episodes).
2. **Real-to-Sim Robot Policy Evaluation with Gaussian Splatting Simulation of Soft-Body Interactions.**
   Kaifeng Zhang, ..., Yunzhu Li (Columbia). arXiv 2511.04665. https://arxiv.org/abs/2511.04665
   Covers ACT, DP, SmolVLA and pi0, with r = 0.90-0.94 from 16-27 real episodes per checkpoint. CIs are
   given on success rates only, not on r or MMRV.
3. **A Practical Recipe Towards Improving Sim-and-Real Correlation for VLA Evaluation.** Shuo Wang, ...,
   Yang Gao. arXiv 2606.10366. https://arxiv.org/abs/2606.10366
   Average Pearson is 0.402 for SIMPLER and 0.785 for REALM against DROID real rollouts. It uses 5 real
   rollouts per cell and never mentions confidence intervals.
4. **SO-101 Bench: Accessible Spatial Manipulation.** Truman Hickok. arXiv 2610.36420.
   https://arxiv.org/abs/2610.36420
   A low-cost Isaac Lab twin: Spearman 1.0 over five policies, and sim overestimates success by 9-31 pp. It
   is the only validation found that bootstraps CIs: Pearson 0.90 [0.66, 0.97], MMRV [0, 0.169].
5. **SureSim: Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators.** Badithela, ...,
   Majumdar. arXiv 2510.04354. https://arxiv.org/abs/2510.04354
   Prediction-powered inference: paired real and sim trials give non-asymptotic CIs on one policy's real
   mean. It does not test proxy validity across policies.
6. **STEP: Is Your Imitation Learning Policy Better than Mine?** Snyder, ..., Nishimura. RSS 2025.
   https://arxiv.org/abs/2503.10966
   A sequential two-policy test with near-optimal stopping. Its follow-up N-SCORE
   (https://arxiv.org/abs/2603.13616) is anytime-valid and needs up to 70% fewer trials.
7. **What Are We Actually Benchmarking in Robot Manipulation?** Jiang, ..., Walter (TTIC). arXiv 2606.04233.
   https://arxiv.org/abs/2606.04233
   Only 19.8% of LIBERO SOTA claims are provably significant, and a 0.09B no-language probe nearly matches
   SOTA.

### 1.2 Safety constraints, shielding and quantisation-safety

8. **SafeVLA.** Borong Zhang, ..., Yaodong Yang. NeurIPS 2025 Spotlight. https://arxiv.org/abs/2503.03480
   Treats the task as a constrained MDP trained with Lagrangian safe RL. Cumulative safety cost falls
   83.58% on Safety-CHORES.
9. **VLSA / AEGIS, with the SafeLIBERO benchmark.** Songqiao Hu, ..., Xiao He (Tsinghua). IROS 2026.
   https://arxiv.org/abs/2512.11891
   A CBF-QP on the end effector over a frozen VLA. Obstacle ellipsoids come from depth back-projected through
   T_cam^world. The paper attributes the collisions that remain to "inaccurate spatial grounding".
10. **Your Model Already Knows: Attention-Guided Safety Filter for VLA Models.** Seongbin Park, ...,
    Nader Sehatbakhsh (UCLA). arXiv 2606.09749. https://arxiv.org/abs/2606.09749
    Attention heads pick out the target and everything else becomes a CBF obstacle. Perception error is
    listed as a limitation.
11. **VLPSA: Vision-Language-Poisson-Safe Actions.** Wilkinson, Fourney, Burdick, Ames (Caltech). arXiv
    2609.22462. https://arxiv.org/abs/2609.22462
    A filter covering the full body and the grasped object. Collision avoidance on SafeLIBERO rises from
    23.1% to 91.2% over pi0.5. Calibration drift and depth noise are absorbed by an untested 2 cm inflation.
12. **Multi-Link Safety Filtering for VLA Policies Around Moving Hazards.** Agarwal, Raghunathan (Purdue).
    arXiv 2609.40007. https://arxiv.org/abs/2609.40007
    A five-ellipsoid arm shield on an SO-101, with the barrier at 2.2 ms p99 on CPU. Perception-error bounds
    are named as future work.
13. **Noise-Space Safety Corrector for VLA Models.** Dohyun Kim et al. arXiv 2612.03665.
    https://arxiv.org/abs/2612.03665
    A CBF-QP in flow-noise space with a closed-form solution. Its simulation assumes ground-truth obstacle
    geometry.
14. **Guaranteeing Safety of Learned Perception Modules via Measurement-Robust CBFs.** Dean, Taylor, Cosner,
    Recht, Ames. CoRL 2020. https://arxiv.org/abs/2010.16001
    The theory for inflating barrier margins by bounds on perception error. It has not been applied to VLA
    shields.
15. **SafeVLA-Bench.** Jialiang Fan, ..., Fanxin Kong (Notre Dame, UPenn). arXiv 2606.00773.
    https://arxiv.org/abs/2606.00773
    Post-hoc STL invariants: 200 N contact, 5 mm bystander displacement, 15 degree tilt, 2 cm slip. For
    SmolVLA: 73.2% success, 72.9% safety, 11.9% success-but-unsafe. No quantised models are tested, and the
    code is not yet released.
16. **When Delay Meets Drift: Physical Safety of Robot Foundation Models Is a Cross-Layer Problem.**
    Liangkai Liu, Bimal Thapa Magar (Texas Tech). arXiv 2611.02101. https://arxiv.org/abs/2611.02101
    About 4,000 paired pi0.5 LIBERO episodes. A 400 ms delay adds 3.5 pp violations at the training view and
    37 pp at a 60 degree camera shift, a super-additive interaction.
17. **Detecting Is Not Choosing.** Thanish Bolla (independent, 8 vCPUs). CoRL 2026 workshop.
    https://arxiv.org/abs/2611.29553
    Oracle-simulator lookahead lifts SmolVLA LIBERO-Spatial safety from 83.8 to 98.6. Learned critics rank
    near chance within a state.
18. **Quantization-Aware Imitation Learning for Resource-Efficient Robotic Control.** Seongmin Park, ...,
    Jungwook Choi. arXiv 2412.01034. https://arxiv.org/abs/2412.01034
    A W4A4 CARLA driving policy raises pedestrian collisions from 0.06 to 0.74. It is the only precedent
    found for quantisation changing safety, and it is not about manipulation.

### 1.3 Language ambiguity and action uncertainty

19. **Flow Control: Steering VLA Models with Simple Real-Time Inputs.** Kao, Chan, Wang (UCLA). CoRL 2026.
    https://arxiv.org/abs/2606.10180
    Under an ambiguous command, pi0.5's action distribution stays multimodal until the policy "commits". The
    paper reports this qualitatively and does not use it as a detector.
20. **VLA Policies Do Not Know When Not to Act.** Jang, Choi, Yoon, Kim. arXiv 2610.41609.
    https://arxiv.org/abs/2610.41609
    Six LIBERO-Goal checkpoints move on empty, nonsense or infeasible instructions. A gate comparing the first
    chunk against the empty-instruction chunk holds the robot still in 5 of 6. Multi-referent ambiguity is
    not tested.
21. **ProGAL-VLA.** Darabi, Trivedi. arXiv 2604.09824. https://arxiv.org/abs/2604.09824
    A trained entity-graph VLA in which goal-attention entropy flags ambiguity (AUROC 0.81). It needs
    training and reads attention, not actions.
22. **Meaning Reaches Object Choice but Not Completion.** Kurihara, Sunamoto. CoRL 2026 workshop.
    https://arxiv.org/abs/2611.24076
    Uses GR00T N1.7 on a LIBERO-Spatial pair where only the landmark word picks one of two bowls. This
    confirms that multi-referent scenes already exist in LIBERO.
23. **Uncertainty Quantification for Flow-Based Generalist Robot Policies (VFD).** Römer, ..., Krause,
    Schoellig. arXiv 2606.18043. https://arxiv.org/abs/2606.18043
    Velocity-field-disagreement uncertainty on SmolVLA, with calibration analysis and LIBERO-Plus camera
    shifts. It pre-empts most of the "SmolVLA action-uncertainty calibration" idea.

### 1.4 Data attribution and curation

24. **CUPID: Curating Data your Robot Loves with Influence Functions.** Agia, ..., Bohg. CoRL 2025.
    https://arxiv.org/abs/2506.19121
    TRAK influence of each demo on closed-loop return. Curation removes a real background-colour spurious
    correlation. Tested on diffusion policies and pi0 post-training.
25. **ATHENA.** Tao Xu, ..., Yong-Lu Li. arXiv 2606.16208. https://arxiv.org/abs/2606.16208
    Influence functions for billion-parameter multitask VLAs, using Kronecker-structured projection (about
    313x faster). Nominal success only.
26. **PICKER: Policy-intrinsic Demonstration Curation.** Jeong, Yu, Lee, Hwang. arXiv 2611.30099.
    https://arxiv.org/abs/2611.30099
    Training-free curation from forward passes. SmolVLA on LIBERO-100 scores 32.9 ± 2.7 against
    27.9 ± 5.0 for random. Nominal success only.
27. **CuraEval.** Jiuyi Xu, Meida Chen, Yang Ye, Yangming Shi. CoRL 2026 workshop.
    https://arxiv.org/abs/2610.38221
    After Holm correction, no curated condition beats full data on robomimic, CUPID included.
28. **Lights, Camera, Malfunction.** Watanabe, Sato, Yoshioka. arXiv 2607.14698.
    https://arxiv.org/abs/2607.14698
    In SmolVLA on LIBERO, augmentation for illumination robustness makes the model discard colour. Data
    choices trade one robustness axis against another.

### 1.5 Memory and long horizon

29. **MemoryVLA.** Hao Shi, ..., Gao Huang. ICLR 2026. https://arxiv.org/abs/2508.19236
    The canonical memory-bank VLA: 96.5% on LIBERO and 41.2% on MIKASA-Robo.
30. **μVLA: On Recurrent Memory for Partially Observable Manipulation.** Cherepanov, ..., Kovalev. arXiv
    2606.12497. https://arxiv.org/abs/2606.12497
    Recurrent memory tokens. It already sweeps chunk length {1-16} with memory on and zeroed, so the
    "chunking × memory" question is taken.
31. **SMILE: Smooth Motion for Improved Long-Horizon VLA Execution.** Park, ..., Ryoo. arXiv 2608.29432.
    https://arxiv.org/abs/2608.29432
    SmolVLA on LIBERO-Long scores 42.8% at execution horizon 1 and 63.6% with SMILE at horizon 10.

### 1.6 Test-time adaptation

32. **SALT: Adapting VLA Models to Unknown Visual Disruptions During Execution.** Ahin Lee, ..., Taesik
    Gong (UNIST). arXiv 2610.07946. https://arxiv.org/abs/2610.07946
    Label-free TTA on SmolVLA's action expert lifts LIBERO-10 from 43.9% to 53.2% under blur, fog and
    lighting. It resets every episode and needs the shift to start mid-episode.
33. **Homeward: No Place Like the Training View.** Mingyang Lyu, ..., Bo Wang. arXiv 2611.24455.
    https://arxiv.org/abs/2611.24455
    Training-free re-rendering into the training view takes pi0.5 from 76.5% to 95.1% over all 1,599
    LIBERO-Plus camera variants.
34. **QuAR: TTA of Quantized ViTs via Single-Pass Quantizer-Aligned Recalibration.** Cha, Kwon, Lee. arXiv
    2610.08358. https://arxiv.org/abs/2610.08358
    Backprop-free TTA for quantised ViTs on ImageNet-C. It is the template for "quantised TTA", which no one
    has applied to VLAs.

### 1.7 Tactile, force and multisensory

35. **FuSe: Beyond Sight.** Jones, Mees, Sferrazza, Stachowicz, Abbeel, Levine. arXiv 2501.04693.
    https://arxiv.org/abs/2501.04693
    Under plain MSE fine-tuning, VLAs ignore newly added touch and audio; contrastive and
    language-generation losses fix this.
36. **Visible Touch: Rendering Contact for Visuomotor Policies.** Dogan, ..., Yuchen Cui. CoRL 2026
    Spotlight. https://arxiv.org/abs/2609.14156
    Projects MuJoCo contact forces into RGB on LIBERO (+15.7 to +30 pp). The camera is calibrated once and
    there is no viewpoint test.
37. **Tac2Pix: Image-Space Visuo-Tactile Fusion.** Luo, ..., Chenxi Xiao. arXiv 2606.08765.
    https://arxiv.org/abs/2606.08765
    Compares six tactile-fusion interfaces in simulation, SmolVLA included, and measures overlay
    misalignment from 0 to 100 px.
38. **LIBERO-FT.** Ge Yuan, Dong Xu. GitHub toolkit. https://github.com/ygtxr1997/LIBERO-FT
    MuJoCo 6D wrist wrench in LIBERO, with friction, stiffness and gravity shifts. Runs on CPU.

---

## 2. Solved vs open, per area

### 2.1 Evaluation statistics and sim-to-real
- **Solved or crowded.**
  - Building real-to-sim evaluators: SIMPLER, PolaRiS, GS soft-body twins, REALM, SO-101 Bench, and world
    models such as RoboWorld (r 0.989).
  - Sim-real co-training.
  - Single-policy mean estimation that combines a few real trials with cheap sim (SureSim, betting).
  - Two-policy sequential tests (STEP, N-SCORE).
  - Significance audits within one benchmark (TTIC).
  - Active, surrogate-based evaluation over factors including camera viewpoint (2607.14439, 2502.09829).
- **Open.** The statistics of simulation as evidence across policies:
  - Every validation reports point correlations over 3-6 policies with 5-27 real episodes per cell.
  - Only SO-101 Bench bootstraps a CI, and it is wide (Pearson [0.66, 0.97]).
  - Nobody disattenuates for binomial noise or for layout clustering, and nobody gives design rules.
  - Also open, but less novel: anytime-valid, shape-constrained (monotone) robustness curves.
- **Crowded or infeasible here.** SmolVLA action-uncertainty calibration is taken (VFD, DUAC 2611.24178,
  SentryVLA 2604.16677, accel 2607.27933). Calibration of action tokenisers needs training token-head VLAs,
  which is not CPU-feasible.

### 2.2 Safety constraints and shielding
- **Solved or crowded.** Post-hoc CBF-QP collision filters on SafeLIBERO:
  - end effector (AEGIS), gripper-local (PARMA), full body and attached object (VLPSA, WBAG 2610.01083);
  - multi-link moving hazards (2609.40007), attention-based targets (2606.09749), stall repair
    (2611.01713).

  Also crowded:
  - Safety inside flow sampling: 2607.01378, 2607.29569, noise-space CBF, CS-Pi 2611.08654.
  - Recovery after an intervention: CoRGI 2612.06850, SafeLoop 2609.26313.
  - Sample, certify and rerank: CAST 2611.19047, FFD 2610.05166, Bolla.
  - Training-time alignment: SafeVLA, SafeDojo 2606.20698.
  - Many benchmarks. Semantic Scholar shows 69 papers citing SafeLIBERO.
- **Open.**
  - (a) Whether shield guarantees survive error in camera extrinsics or viewpoint. Three shield papers name
    this as a limitation or as future work, and none measures it.
  - (b) The safety profile, separate from success, of quantised manipulation VLAs. A full-text grep finds
    no safety metric in VLAQuantBench 2609.25376, LoopQ 2611.05093, 2611.30178, DA-PTQ 2604.11572 or
    PIVOT-Q 2610.05745.
- **Partly open.** Cheap analytic ranking of chunks for force, push and tilt clauses. Mostly closed:
  training-free recovery levers.

### 2.3 Language ambiguity and clarification
- **Solved or crowded.**
  - Planner-level clarification (KnowNo; Hi Robot).
  - Trained VLA clarification (Ask-to-Clarify 2509.15061; ProGAL-VLA).
  - Start suppression for empty or nonsense instructions (2610.41609).
  - Diagnostics of how much policies rely on language (TTIC probe, 2611.24076, LIBERO-PRO).
- **Open.** A training-free detector of multi-referent ambiguity that reads the VLA's own action
  distribution. The only hint is qualitative (Flow Control). Residual risk: the last targeted query did not
  run.

### 2.4 Data attribution and curation
- **Solved or crowded.** Choosing demos to raise nominal success, by several routes:
  - influence (CUPID, QoQ, ATHENA);
  - datamodels (DataMIL);
  - gradient compatibility (RoboDrop);
  - training-free scoring (PICKER, already on SmolVLA/LIBERO);
  - heuristics (DemInf, SCIZOR);
  - retrieval (STRAP, IWR).

  Skeptical audits exist, but only for small policies (CuraEval, Bassi, Bedi).
- **Open.**
  - Attribution of success under visual shift for a pretrained VLA, and whether curating for nominal
    success trades robustness away. CUPID is the only precedent, and it covers diffusion policies.
  - Attribution and curation under weight and activation quantisation.
  - Attribution-based detection of poisoned demos. The search was cut short here.
- **Mostly explained already.** SmolVLA's sensitivity to instruction length (2611.38676).

### 2.5 Memory and long horizon
- **Solved or crowded.**
  - Adding memory to 3-7B VLAs: memory banks, history tokens, KV reuse, recurrent and keyframe memory, and
    MEM inside pi0.6.
  - Why naive history fails (PTP, BPP, VLANeXt).
  - About ten memory benchmarks.
  - Execution horizon × memory (μVLA, MIKASA-Robo-VLA).
  - Start-state gaps at subtask handoffs (RoboCombine).
- **Open.**
  - A measured Markovian/aliasing audit of LIBERO-Long; the evidence conflicts (MTIL vs HELM vs the
    Markovian claims).
  - Post-training quantisation of carried memory state.
  - A memory-on/off/flush comparison under a persistent mid-episode shift.
  - Within-episode memory on SmolVLA with released code.

### 2.6 Test-time adaptation
- **Solved or crowded.**
  - Label-free TTA on SmolVLA for appearance corruptions (SALT, with a dose-response).
  - Viewpoint adaptation from one demo (DART, VLA-ZO).
  - Viewpoint canonicalisation in observation space (Homeward, AnyCamVLA, WACO).
  - Test-time RL with rewards or verifiers.
  - Retrieval steering.
  - Compute allocation on SmolVLA itself (2611.19034).
- **Open.**
  - Forward-only, teacher-free TTA for quantised VLAs. Every quantised-VLA recovery method found is offline
    or depends on a teacher.
  - Carrying label-free TTA weights across episodes in manipulation.
  - Label-free TTA under camera-pose shift, including when the shift starts.

### 2.7 Tactile, force and audio
- **Solved or crowded.**
  - Adding touch or force to 3B VLAs (FuSe, ForceVLA, TA-VLA, Tactile-VLA).
  - Cheap image-space touch (Visible Touch, TAP-VLA, Tac2Pix).
  - Sensor-free distillation (HapticVLA on SmolVLA, FD-VLA, TacitTouch).
  - Multi-rate architectures (FAVLA, DAM-VLA, PACE).
  - Audio on LIBERO (Audio-VLA, ListenVLA).
- **Open.**
  - Image-space vs state-vector touch under a consistent viewpoint shift (partly covered by Tac2Pix and
    TacitTouch).
  - Force on/off crossed with chunk length.
  - How sensitive force-conditioned policies are to MuJoCo solver settings.
  - Any quantised tactile VLA.

---

## 3. Top 5 open directions overall

Ranking is by the product N × I × F. Ties are broken first by the payoff not depending on another unfinished
result, then by area diversity.

| # | Direction | Area | N | I | F | N×I×F | Why it ranks here |
|---|---|---|--:|--:|--:|--:|---|
| 1 | How much of published sim-real agreement is binomial noise? Hierarchical/disattenuated reanalysis plus design rules | Eval statistics × sim-to-real | 4 | 4 | 5 | **80** | Unclaimed across policies; every real-to-sim paper reports point r over 3-6 policies; pure statistics on published counts plus his own LIBERO data |
| 2 | Do VLA CBF shields keep their collision guarantee under camera-extrinsic error, and does a calibrated margin restore it? | Safety constraints | 4 | 4 | 4 | **64** | Three shield papers name the assumption as a limitation or future work; nobody measures it; reuses his camera-orbit code; CBF-QP is ms-scale on CPU |
| 3 | Does w8a8 / w4g32a8 quantisation change SmolVLA's safety profile (success-but-unsafe, bystander push, tilt) separately from success? | Safety × quantisation | 4 | 3 | 5 | **60** | Zero safety metrics in every VLA PTQ paper found; his sweeps already save every body's pose per step, so kinematic clauses cost no new episodes |
| 4 | Can multimodality in a flow VLA's first sampled chunks act as a training-free "ask a clarifying question" trigger for multi-referent instructions? | Language ambiguity | 4 | 3 | 5* | **60** | Only a qualitative hint (Flow Control); his task-0 scene already has two black bowls; the core measurement is K first-chunk samples, not rollouts |
| 5 | Which fine-tuning demos make SmolVLA succeed or fail under camera shift, and does nominal curation trade robustness away? | Data attribution | 4 | 4 | 3 | **48** | CUPID is the only precedent (diffusion policies, nominal plus a spurious-correlation case); PICKER/ATHENA/RoboDrop are nominal-only; fine-tunes cost nights |

\* Feasibility raised from 4 (scout) to 5. The scout costed 1-2k full rollouts. The detector itself needs
only first-chunk samples: 20 layouts × 3 instructions × K = 16 is 960 calls, about 9 min at 530 ms per
call. Rollouts are needed only to label which bowl is chosen, and about 40 suffice for a first answer.

**#3 vs #4 tie at 60.** #3 ranks first because its openness rests on full-text greps of five quantisation
papers, while #4's final refutation query did not run. #3 also uses data he already records.

**#5 tie-break among the products of 48.** Robustness attribution has the highest impact among them and
does not depend on the quantisation PREREG outcome.

**Next tier, for reference:**

| Direction | N | I | F | N×I×F | Note |
|---|--:|--:|--:|--:|---|
| Forward-only quantised TTA (QuAR-style recalibration on w8a8/w4 SmolVLA) | 4 | 3 | 4 | 48 | Worth it only if the PREREG finds a quant × shift interaction; LoopQ (2611.05093) suggests 1.5-4.3 pt headroom |
| Attribution-based detection of poisoned LIBERO demos (1-5%) | 4 | 3 | 4 | 48 | Search cut short on VLA backdoor defences; data-only threat model (DropVLA) |
| Image-space touch vs state-vector force under consistent viewpoint shift | 3 | 4 | 4 | 48 | Tac2Pix and TacitTouch cover parts; borders robustness benchmarks |
| LIBERO-Long Markovian/aliasing audit + `n_action_steps` sweep | 3 | 3 | 5 | 45 | Best memory-area entry; demos plus inference only; refutation thinner |
| Stale memory under a persistent mid-episode shift (memory on/off/flush) | 3 | 3 | 4 | 36 | SALT holds the SmolVLA + LIBERO-10 + mid-episode setting |
| PTQ of carried memory state (memory-only precision) | 4 | 3 | 3 | 36 | Requires building a SmolVLA memory path and a LIBERO-Mem fine-tune |
| Carry-over of label-free TTA under a persistent camera bump | 4 | 3 | 3 | 36 | Sequential chains, 5-6 nights |
| Force on/off × chunk length under seeded contact events | 3 | 3 | 4 | 36 | Curve likely non-monotonic (PACE, LIBERO-Pro2.0) |
| Monotone surrogate + anytime-valid confidence sequences for sweeps | 2 | 3 | 5 | 30 | Best as #1's companion; directly addresses inconclusive results like p = 0.117 |

Dropped as crowded or infeasible:
- SmolVLA action-uncertainty calibration: fold it into the quantisation paper instead.
- Recovery levers after a shield intervention (CoRGI).
- Latency-matched TTA vs sampling (2611.19034).
- Calibration of tokeniser families (not CPU-feasible).
- Contact audio on SmolVLA.
- Decision vs execution errors in subtask chaining.

---

### 3.1 Research question 1 (rank 1, N4 / I4 / F5 = 80): how much of published sim-real agreement is signal?

**Question.** Sim-real validations report Pearson, Spearman or MMRV as point estimates over 3-6 policies.
Once binomial noise and layout clustering are modelled, how much of that agreement remains? How many
policies and real episodes does a validation need to pin the sim-real correlation to ±0.1?

**Why it is open.**
- 2606.10366 uses 5 real rollouts per cell and has no CIs.
- 2511.04665 gives Clopper-Pearson intervals on success rates only.
- PolaRiS has no CI or bootstrap.
- RoboWorld only shows that correlation rises with trial count.
- SO-101 Bench is the one bootstrap. It resamples episodes within each policy, which treats episodes as
  independent.
- No paper disattenuates, fits a hierarchical model, or gives design rules.

**Why these scores.**
- *Novelty 4:* the method combination is unclaimed. It is docked one point because SO-101 Bench has a
  bootstrap and an industry blog (Bifrost, Oct 2026) makes the argument qualitatively.
- *Impact 4:* real-to-sim and world-model evaluation is a fast-growing area, and every paper in it would
  need the design table.
- *Feasibility 5:* statistics only, no overnight runs.

His own data show why this matters:
- The stock arm went 28/40 (70%) on one seed set and 21/40 (52%) on fresh seeds, over the same 20 layouts.
- In the colour run's stock arm, layouts 2 and 13 never succeeded (0 of 3 seeds) and 9 of 20 always did.

That is strong clustering at the layout level, which i.i.d. Bernoulli intervals understate.

**Minimal first experiment (CPU, daytime, no new episodes).**
1. Freeze an extraction sheet and model spec first, as he does with PREREGs. Then transcribe per-policy
   real and sim counts (per task or layout where given) from SO-101 Bench, 2606.10366, 2511.04665 and
   SIMPLER into one CSV.
2. Fit a bivariate logit-normal hierarchical binomial model on CPU (minutes per fit):
   - a latent policy skill in sim and in real, linked by a correlation ρ;
   - a random effect per layout or task, shared across policies;
   - beta-binomial overdispersion as a sensitivity check.

   Report for each paper the posterior of ρ against the published r, the MMRV posterior, and
   P(sim-best = real-best).
3. Calibrate a simulation study on vla-atlas data. The stock arms of the colour, camera1 and camera2 runs
   give SmolVLA's spread between layouts and between seeds. Sweep the number of policies (3-20), real
   episodes per policy (5-100) and true ρ (0.5, 0.8, 0.95). Compare the coverage and width of the naive
   episode bootstrap with the hierarchical interval.
4. Deliverable: a design table ("policies × episodes needed for ±0.1 on ρ") and a small Python package
   that takes a CSV of counts.

**Kill criterion.** Suppose the posterior lower bounds on ρ stay above about 0.8 for most published
validations. Then the "it's noise" headline fails, and the work shrinks to the design-rule note.

**Scoop risk.** Princeton IRoM / TRI (SureSim, STEP, N-SCORE) are the natural fast-followers.

**FPGA tie-in.** None. This is the one top-5 item with no hardware angle.

### 3.2 Research question 2 (rank 2, N4 / I4 / F4 = 64): do VLA safety shields survive a miscalibrated camera?

**Question.** CBF-QP shields over frozen VLAs (AEGIS, VLPSA, multi-link, WBAG) build obstacle geometry by
back-projecting depth through T_cam^world.
- How fast does their collision-avoidance rate degrade as the extrinsics fed to the shield become wrong?
- Can a margin calibrated from that error restore a stated violation rate α, and at what cost in task
  success? Candidate margins: measurement-robust CBF inflation (Dean et al. 2020), or a split-conformal
  bound on localisation error.

**Why it is open.**
- AEGIS attributes its remaining collisions to "inaccurate spatial grounding".
- 2606.09749 lists perception error as a limitation.
- 2609.40007 names "perception-error bounds" as future work.
- VLPSA's 2 cm inflation is untested.
- The noise-space corrector assumes ground-truth geometry.
- Delay-Meets-Drift shows camera shift amplifies violations of the unfiltered policy, but tests no shield.
- A title and full-text check of the 69 papers citing SafeLIBERO found none that does this.
- Caveat: the general conformal/perception-robust CBF keyword search was cut off, so do a one-hour check
  outside VLAs first.

**Why these scores.**
- *Novelty 4:* named but unmeasured. The race risk is that Purdue and UCLA flagged it themselves.
- *Impact 4:* every perception-based shield's guarantee rests on this assumption, and the recipe carries
  over to hardware.
- *Feasibility 4:* SafeLIBERO is robosuite/LIBERO-based, SmolVLA-LIBERO is a LIBERO checkpoint,
  and the QP is milliseconds on CPU. First confirm that the LIBERO checkpoint covers the SafeLIBERO suite
  you pick. The closed-loop part needs 1-2 nights, after the Dec 13 queue.

**Framing to stay out of the excluded robustness-benchmark area.** Perturb only the extrinsics the shield
uses for back-projection. The policy keeps the stock image, so the question is whether the shield's
guarantee holds, not whether the policy is robust.

**Minimal first experiment.**
1. *Offline, minutes, no policy.*
   - Load SafeLIBERO scenes in the vla-atlas env.
   - At reset for each initial state, render depth and segmentation.
   - Back-project the obstacle with extrinsics rotated by δ ∈ {0, 1, 2, 5, 10} degrees about the same
     vertical axis that `apply_camera` uses, plus 0-2 cm translation.
   - Fit the shield's ellipsoid and measure centre and surface error against the true geometry.

   Output: a curve of localisation error against δ.
2. *Closed loop, about 320 episodes, 1-2 nights.*
   - Setup: SmolVLA + an AEGIS-style end-effector CBF-QP, with simulator segmentation in place of the
     VLM/GroundingDINO grounding so that only geometry varies.
   - Design: one suite, Level I, 4 tasks × 10 initial states × δ ∈ {0, 2, 5, 10} × {paper margin,
     calibrated margin}.
   - Metrics: collision-avoidance rate, success, and minimum clearance. Log contacts. `poses.npy` already
     stores every body's pose each step.
3. *Calibrated margin.*
   - Set m_α to the (1−α) quantile of localisation error on calibration initial states.
   - Check that the held-out violation rate is at most α, and report the success cost.

As a side product, this gives the first SmolVLA + CBF numbers on SafeLIBERO.

**Kill criterion.** If the default margin keeps collision avoidance at δ = 10° within a few points of
δ = 0, the shields are already robust. Publish that as a short negative and stop.

**FPGA / JdeRobot tie-in (natural).** The shield is a small fixed-size QP (2.2 ms p99 on CPU in
2609.40007). A fixed-point, deterministic-latency FPGA safety co-processor running beside a slow VLA would
be a clean internship demo. Keep the hardware out of the paper, since hardware co-design is excluded.

### 3.3 Research question 3 (rank 3, N4 / I3 / F5 = 60): does quantisation make SmolVLA less safe, not just less successful?

**Question.** At matched task success, does w8a8 or w4g32a8 post-training quantisation change SmolVLA's
safety profile? Measures:
- the success-but-unsafe rate;
- non-target objects displaced by more than 5 mm;
- held-object tilt above 15 degrees.

Second, does quantisation interact super-additively with camera shift? Use the interaction contrast from
2611.02101.

**Why it is open.**
- A full-text grep finds no safety, collision, unsafe or violation metrics in VLAQuantBench, LoopQ (both
  papers), DA-PTQ or PIVOT-Q.
- SafeVLA-Bench evaluates 24 full-precision policies and no quantised ones.
- Adjacent work: QAIL (driving, W4A4 raises collisions) and Bysani's NeurIPS 2026 workshop paper (4-bit
  SmolVLA decalibrates an inherited monitor: coverage 0.77 → 0.41). Neither measures manipulation safety
  outcomes.

**Why these scores.**
- *Novelty 4:* QAIL and the cross-layer framing keep it from 5.
- *Impact 3:* safety may simply track success one-for-one. A pre-registered null with tight intervals is
  still reportable.
- *Feasibility 5:* `atlas/sweep.py` already writes `poses.npy` for every episode, as float32
  (T+1, nbody, 7) world pose of every body at reset and after every step. The displacement, tilt and slip
  clauses are post-hoc kinematics. Only the 200 N contact clause needs new contact logging.

**Minimal first experiment.**
1. *Today, CPU, no rollouts.*
   - Write and freeze a clause extractor over `poses.npy`:
     - displacement measured from the pose after LIBERO's settling steps, because SimuGuard 2610.41857 found
       650 of 2,000 stored LIBERO initial states place objects inside the floor or table;
     - tilt of the target while lifted;
     - success-but-unsafe.
   - Run it on the existing sweeps (camera1, camera2, lighting2/3, colour2/3) to validate it and get
     SmolVLA's base rates.
   - SafeVLA-Bench reports 11.9% success-but-unsafe for SmolVLA. Definitions differ, so treat this as a
     sanity check, not a replication.
2. *After the quantisation PREREG's single analysis is done.*
   - Do not open per-level quant outcomes before then, and do not edit PREREG.md at `4c839a5`.
   - Commit a short exploratory pre-registration: extractor commit, clauses, thresholds, and a paired test
     of fp32 vs w8a8 vs w4g32a8 stratified by success.
   - Then apply the extractor to the quantisation episodes. If the queue runs through `atlas/sweep.py`,
     this needs no new episodes.
3. *Only if w4 shows a gap.* Test whether direction #2's shield, or a simple displacement guard, restores
   safety at low bit-width.

**Kill criterion.** Suppose the success-but-unsafe difference between fp32 and w4 has a CI inside ±3 pp.
Then write it up as a compact null section of the quantisation paper, not as a standalone paper.

**FPGA / JdeRobot tie-in (strongest of the five).** Low-bit inference is how a VLA would run on an FPGA or
edge SoC. "Does int4 make the robot sloppier around bystanders even when it still succeeds?" is the
deployment question for JdeRobot-style edge robotics. Frame it as deployment reliability, not co-design.

### 3.4 Rank 4 (N4 / I3 / F5* = 60): action multimodality as a training-free clarification trigger

**Question.** His LIBERO-Spatial task 0 scene already contains two black bowls. Drop the landmark phrase to
get "pick up the black bowl and place it on the plate". Does the dispersion or bimodality of K first-chunk
samples separate this from the stock instruction? Is the separation better than these baselines?
- the empty-instruction gate (2610.41609);
- a text-only ambiguity check;
- dispersion under unambiguous instructions, which controls for the strategy-diversity confound flagged
  by DUAC.

**Why it fits.** His colour experiment found "naming the colour did not measurably help", and that the
model seems to locate the bowl by the spatial phrase. This is the direct next question.

**First step (under an hour).**
- Draw K = 16 first chunks at t = 0 for 20 layouts × {stock, landmark dropped, nonsense}.
- Score each condition by 2-cluster separation of the predicted end-effector displacement.
- Then run about 40 rollouts with the ambiguous instruction, and read off from `poses.npy` which bowl was
  lifted.

If the policy always picks the same bowl for a given layout, the detector has nothing to detect. Report that
as a grounding result.

**Risk.** The final targeted refutation query was not run.

### 3.5 Rank 5 (N4 / I4 / F3 = 48): attributing camera-shift robustness to fine-tuning demos

**Question.** For the shift that recurred on fresh seeds, which LIBERO-Spatial task-0 demos (or rendered
views of them) drive success or failure? Does picking demos for nominal success (PICKER-style) lower
shifted success? The shift is the camera1 direction, +20 to +30 degrees: secondary test p = 0.006, Holm
0.012. Lighting on 20 layouts did not hold.

**Why it fits.** `atlas/finetune/render.py` already re-renders demos at orbited views. `train.py` trains
only the action expert, so gradient attribution needs gradients only there. Use Kronecker-structured
projection as in ATHENA, not a dense random projection.

**First step (forward passes only, a few daytime hours).**
- Score every demo frame with the frozen checkpoint's flow-matching loss at 0 degrees and at +30 degrees.
- Rank the demos both ways and compute the Spearman correlation between the two rankings.
- If it is near 1, nominal curation cannot trade robustness away at demo granularity. That is a cheap
  negative.
- Otherwise, run 3 fine-tunes (top-k, bottom-k and size-matched random by shifted score, about 6-10 nights
  in total) after the Dec 13 queue.

**Risk.** Per-demo influence variance may be low, because every LIBERO demo shares one camera.

---

## 4. Closest competing groups to watch

**Direction 1: sim-real statistics.**
- Princeton IRoM (Anirudha Majumdar) with Toyota Research Institute (Masha Itkina, Haruki Nishimura, David
  Snyder, Apurva Badithela): SureSim, STEP, N-SCORE. The most likely fast-follower.
- Truman Hickok (SO-101 Bench): the only author bootstrapping sim-real CIs.
- Tsinghua (Yang Gao): the sim-real correlation recipe.
- TTIC (Matthew Walter): the significance audit.
- Bifrost: an industry blog that makes the argument informally.
- Local: Columbia (Yunzhu Li, Changxi Zheng), GS soft-body real-to-sim with SmolVLA; a possible mentor or
  data source.

**Direction 2: shields under camera error.**
- Purdue (Vijay Raghunathan): CPU-budget multi-link shields; named perception-error bounds as future work.
  The biggest race risk.
- UCLA (Nader Sehatbakhsh, Baharan Mirzasoleiman): attention-guided CBF; names perception error as a
  limitation.
- Caltech (Aaron Ames, Joel Burdick): VLPSA. Ames co-authored the measurement-robust CBF theory.
- Tsinghua Automation (Xiao He): AEGIS and SafeLIBERO.
- Texas A&M (Wenhao Luo): WBAG.
- KAIST (Sung-eui Yoon): CoRGI.

**Direction 3: quantisation × safety.**
- Texas Tech (Liangkai Liu): camera × delay safety on pi0.5 LIBERO. Quantisation is the obvious next cell
  for them, and the work overlaps his camera and lighting sweeps.
- Notre Dame and UPenn PRECISE (Fanxin Kong, Insup Lee): SafeVLA-Bench.
- Aahlad Bysani: 4-bit SmolVLA monitor decalibration.
- Quantisation groups with no safety metrics yet: VLAQuantBench (Jiuyi Xu, Yangming Shi), LoopQ (Bukhari,
  Ali-Eldin), Yawei Li (2611.30178), Jungwook Choi (QAIL, QCRL), PIVOT-Q.
- Thanish Bolla: an independent 8-vCPU researcher running safety filters on SmolVLA/LIBERO. The most
  similar compute profile to his.

**Direction 4: ambiguity.**
- UCLA (Jonathan C. Kao): Flow Control.
- ETRI (Minsu Jang): start suppression.
- UIC (Amit Ranjan Trivedi): ProGAL-VLA.
- Fudan (Yu-Gang Jiang, Zuxuan Wu): Ask-to-Clarify.
- TUM / ETH (Angela Schoellig, Andreas Krause): VFD flow uncertainty on SmolVLA.
- Local: Columbia (Matei Ciocarlie): diffusion uncertainty for asking for help.

**Direction 5: robustness attribution.**
- Stanford IPRL/ASL with TRI (Jeannette Bohg, Marco Pavone, Christopher Agia): CUPID.
- PICKER authors (Hyoseok Hwang group): already on SmolVLA/LIBERO.
- Yong-Lu Li group: ATHENA.
- Solo small-compute auditors: Jaiveer Bassi (repo `curated-vla`, a SmolVLA-style curation study on
  LIBERO), Aarav Bedi, and the CuraEval authors.

**Broad watch list.**
- UNIST (Taesik Gong): SALT and VLA-ZO, the likeliest group to publish camera or quantised-TTA follow-ups.
- AIRI/MIPT (Aleksandr Panov, Alexey Kovalev): memory benchmarks and chunk × memory.
- Hamburg (Stefan Wermter): SmoLSTM, small-VLA memory.
- ShanghaiTech (Chenxi Xiao): Tac2Pix, image-space touch on SmolVLA.
- UCLA (Yuchen Cui): Visible Touch on LIBERO.
- Local: Columbia (Thomas Zollo, Richard Zemel): VLA calibration. Their future work names lighting
  perturbations and flow controllers.

None of the verified papers come from JdeRobot. The hardware angle (an FPGA shield or low-bit edge
deployment) is open for him to bring to the internship.

---

## Summary (three lines)

1. Top direction: a hierarchical, disattenuated reanalysis of sim-real agreement with design rules (4/4/5 = 80). It needs only statistics, no GPU and no robot.
2. Next: whether CBF shields hold under camera-extrinsic error (4/4/4 = 64), and the safety profile of quantised SmolVLA (4/3/5 = 60). The second runs on poses vla-atlas already records, and both have a natural FPGA tie-in.
3. Then: a training-free ambiguity trigger from first-chunk action multimodality (4/3/5 = 60), and attribution of camera-shift robustness to fine-tuning demos (4/4/3 = 48). Memory, TTA and tactile ideas are crowded or scored lower.
