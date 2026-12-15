# Scouting: VLA failure prediction and uncertainty

Date: 2026-12-07. Scope: calibrated confidence, runtime failure detection, conformal prediction, asking for help and OOD detection for VLA and robot foundation policies. Written with vla-atlas in mind: LIBERO with SmolVLA, camera, lighting and colour sweeps, a fine-tuned small VLA, the w8a8/w4g32a8 quantisation study, and a CPU/MPS-only Mac. The FPGA interest and the JdeRobot internship also shaped the choices.

## 1. Annotated works (36, all checked on arXiv)

### Runtime failure detection on VLA features
- [SAFE](https://arxiv.org/abs/2506.09937), Gu et al., NeurIPS 2025 ([project](https://vla-safe.github.io/)). Multitask failure detector on OpenVLA, pi0 and pi0-FAST internal features, with functional conformal thresholds. It generalises to unseen tasks.
- [SAFECAST](https://arxiv.org/abs/2608.04246), Rajaprakash, ..., Thomason (USC), 2026. Follow-up to SAFE that uses contrast-set training and calibration to stay robust under deployment shift. Its full text has no camera-viewpoint shift and no graded shift severity.
- [Hide-and-Seek in Trajectories](https://arxiv.org/abs/2605.30834), Park, ..., Kira, Sharon Li, NeurIPS 2026. Learns a contrastive failure detector from trajectory-level labels. Tested on LIBERO, VLABench and a real robot with OpenVLA, pi0 and pi0.5.
- [Introspective Features (WAIT)](https://arxiv.org/abs/2612.06308), Shangguan, Song, Fitzgerald (Yale), 2026-12-03. Attention and hidden-state features feed temporal models that predict failure earlier, including on unseen tasks. It notes that continuous-head VLAs cannot use entropy features.
- [VLA-FAIL](https://arxiv.org/abs/2606.21386), Seligmann, ..., Neumann (KIT), CoRL 2026 ([project](https://vla-fail.github.io/vla-fail-2026)). Last-layer Mahalanobis distance (LLMD) plus action-chunk consistency (ACC), with no failure data. Introduces AUCPDT, a metric that scores precision, recall and detection time together.
- [FailureSpot](https://arxiv.org/abs/2609.04277), Ma, Liu, Zhu, 2026. Detects failure at the timestamp level, using weak supervision built from action chunks and active learning to choose which trajectories get dense labels.
- [Early Warning Signals for OpenVLA Failure under Visual Distribution Shift](https://arxiv.org/abs/2606.29699), Mahato, Ren, 2026. Layer-16 probes reach AUROC 0.972 on LIBERO-10 occlusion but transfer poorly to camera jitter (0.689), with 3.32 false warnings per clean episode. This is the closest prior work to vla-atlas.

### Detectors that work without failure data (any generative policy)
- [FAIL-Detect](https://arxiv.org/abs/2503.08558), Xu, ..., Nishimura, Itkina (TRI), RSS 2025. Distilled scalar uncertainty scores with time-varying conformal thresholds, trained on successful rollouts only.
- [FIPER: Failure Prediction at Runtime for Generative Robot Policies](https://arxiv.org/abs/2510.09459), Römer, ..., Schoellig (TUM), NeurIPS 2025 ([project](https://tum-lsy.github.io/fiper_website)). An RND OOD score on embeddings plus action-chunk entropy, each conformally calibrated. The alarm fires when both do.
- [Sentinel](https://arxiv.org/abs/2410.04640), Agia, ..., Pavone, Bohg (Stanford), CoRL 2024. STAC temporal action consistency catches erratic failures, and a VLM progress monitor catches task-progress failures.
- [RC-NF](https://arxiv.org/abs/2603.11106), Zhou, ..., Yu-Gang Jiang (Fudan), CVPR 2026. Robot-conditioned normalizing-flow anomaly monitor that plugs into pi0, runs in under 100 ms on GPU, and introduces the LIBERO-Anomaly-10 benchmark.
- [Failure Identification via Statistical and Semantic Filtering](https://arxiv.org/abs/2604.13788), Rolland, de Chamisso, Mouret, ICRA 2026. Conformal thresholds that vary over time and image patch, followed by semantic filtering.
- [Knowing When to Yield](https://arxiv.org/abs/2612.02664), Zhu et al., AAAI 2027. A systematic study of conformal failure alarms for chunked diffusion policies, comparing yielding to a fallback with self-repair.
- [How VLAs Fail Differently](https://arxiv.org/abs/2605.28726), Gupta, ICRA 2026 workshop ([code](https://github.com/krishnam94/vla-edge)). Black-box monitors on the action stream. Direction reversal predicts failure across all policies tested.
- [Deployment-Time Reliability of Learned Robot Policies](https://arxiv.org/abs/2603.11400), Agia, Stanford PhD thesis 2026. Overview of monitoring, data attribution and long-horizon coordination.

### Uncertainty and calibration of VLA confidence
- [Confidence Calibration in VLA Models](https://arxiv.org/abs/2507.17383), Zollo, Zemel (Columbia), TMLR. The foundational calibration study: calibration over time, prompt ensembling and action-wise Platt scaling. Per a refutation vote, it also covers 8-bit and 4-bit OpenVLA.
- [Temporal Difference Calibration](https://arxiv.org/abs/2604.20472), Francis-Meretzki, Mutti, Romano, Tamar (Technion), 2026. TD-based calibration of episode success confidence against a sequential Brier score.
- [CalVLA](https://arxiv.org/abs/2611.00394), Godwin, CoRL 2026 SPAIS workshop. LoRA fine-tuning with outcome supervision so OpenVLA's native token confidence flags failures.
- [VLAConf](https://arxiv.org/abs/2605.29605), Huang et al., 2026 ([project](https://sites.google.com/view/vlaconf)). Calibrated success confidence from frozen VLA features, used to trigger handoff to an expert. Works with flow VLAs.
- [Shifting Uncertainty to Critical Moments](https://arxiv.org/abs/2603.18342), Tang et al., 2026. Max sliding-window pooling, motion weighting and per-DoF calibration of token uncertainty, evaluated on LIBERO.
- [Evaluating Uncertainty and Quality of VLA-enabled Robots](https://arxiv.org/abs/2507.17049), Valle, Lu, Ali, Arrieta, 2025. Tests 8 uncertainty metrics and 5 quality metrics against expert ratings.

### Uncertainty for continuous and flow VLAs (relevant to SmolVLA)
- [UQ for Flow-Based Generalist Robot Policies](https://arxiv.org/abs/2606.18043), Römer, ..., Krause, Schoellig, 2026. Velocity-field disagreement across a small ensemble, used for failure detection and active fine-tuning (SAVE).
- [Perturbation-Based Epistemic Uncertainty](https://arxiv.org/abs/2606.20754), Lee, Har, 2026. Training-free uncertainty from disagreement between low-rank weight-perturbed copies.
- [MAE I Trust Myself?](https://arxiv.org/abs/2608.16697), Aniri, ..., Tresp, Chua, Ma, 2026. Attention entropy as an unsupervised reliability score. Introduces the LIBERO-Reflect benchmark (4,000 episodes).
- [FabriVLA](https://arxiv.org/abs/2607.08575), Yang et al., 2026. Lightweight VLA with conformal uncertainty on action chunks, the most direct competitor on small VLAs. Only the abstract was checked.

### World-model and VLM detectors
- [Foresight](https://arxiv.org/abs/2606.23085), Zhang, ..., Jenkins, 2026. V-JEPA 2-AC latents with functional conformal prediction, on LIBERO-Long, ManiSkill and BEHAVIOR-1K.
- [Foundational World Models Detect Bimanual Failures](https://arxiv.org/abs/2603.06987), Ward, ..., Kochenderfer, Schwager, 2026. Uncertainty from a Cosmos-latent world model used as the conformal score.
- [AHA](https://arxiv.org/abs/2410.00371), Duan, ..., Fox, Mandlekar, Guo (UW/NVIDIA), 2024 ([project](https://aha-vlm.github.io)). A VLM that detects and explains failures, trained on FailGen data.
- [FailSafe](https://arxiv.org/abs/2510.01642), Lin, Duan, ..., Wen, IROS 2026 ([project](https://jimntu.github.io/FailSafe)). Failure and recovery data generation plus a VLM. Gains of up to 22.6% for pi0-FAST, OpenVLA and OFT.
- [Semantic Anomaly Detection with LLMs](https://arxiv.org/abs/2305.11307), Elhafsi, Sinha, ..., Pavone, 2023.
- [AESOP: Real-Time Anomaly Detection and Reactive Planning with LLMs](https://arxiv.org/abs/2407.08735), Sinha, ..., Pavone, RSS 2024. A fast embedding detector, a slow LLM that picks a fallback, and MPC that keeps the fallback feasible.

### Asking for help and conformal control
- [INSIGHT](https://arxiv.org/abs/2510.01389), Karli, Shangguan, Fitzgerald (Yale), ICRA 2026. Token-uncertainty sequences from pi0-FAST decide when the robot asks for help.
- [KnowNo: Robots That Ask For Help](https://arxiv.org/abs/2307.01928), Ren, ..., Majumdar, CoRL 2023 ([project](https://robot-help.github.io/)). Conformal prediction sets over LLM plan options.
- [Introspective Planning](https://arxiv.org/abs/2402.06529), Liang, Zhang, Fisac, NeurIPS 2024. Tighter sets than KnowNo, with fewer over-asks.
- [Explore until Confident](https://arxiv.org/abs/2403.15941), Ren, ..., Itkina, Majumdar, Sadigh, RSS 2024. Conformally calibrated VLM confidence decides when exploration can stop.
- [Conformal Policy Learning under Distribution Shift](https://arxiv.org/abs/2311.01457), Huang, ..., Angelopoulos, Goldberg, Malik, 2023. Conformal switching between a base policy and a fallback.
- [Conformal Policy Control](https://arxiv.org/abs/2603.02196), Prinster, ..., Stanton, ICML 2026. A safe reference policy acts as a conformal regulator. No robot experiments.
- [Perceive With Confidence](https://arxiv.org/abs/2403.08185), Mei, Dixit, ..., 2024. Conformal guarantees for perception that carry over to safe navigation.
- [Safe Planning in Dynamic Environments using CP](https://arxiv.org/abs/2210.10254), Lindemann, ..., Pappas, 2022. The foundational work on conformal prediction regions for MPC.

### Quantised VLAs (context for vla-atlas)
- [VLAQuantBench](https://arxiv.org/abs/2609.25376), Xu et al., 2026 ([code](https://github.com/jiuyixu25/VLAQuantBench)). Closed-loop PTQ benchmark: 409 runs and 94,574 LIBERO episodes. Its abstract does not cover monitoring or confidence calibration.
- [QuantVLA](https://arxiv.org/abs/2602.20309), Zhang, ..., Mi Zhang, 2026. Training-free PTQ including the DiT action head. "Calibration" here means activation scales, not uncertainty.

## 2. Solved vs open

**Largely solved**
- Detection without failure data, using conformal thresholds calibrated on successes: FAIL-Detect, Sentinel, FIPER, VLA-FAIL, RC-NF.
- Detectors on VLA internal features that generalise to unseen tasks: SAFE, SAFECAST, WAIT, Hide-and-Seek.
- Token-confidence calibration for VLAs: Zollo and Zemel, TD calibration, CalVLA, VLAConf, Shifting Uncertainty.
- Uncertainty for flow and continuous VLAs: velocity-field ensembles, weight perturbation, LLMD, attention entropy. Refutation votes also flagged a NeurIPS 2026 velocity-disagreement paper on SmolVLA and a cost-free flow-geometry proxy (arXiv 2607.27933); both are unverified.
- Asking for help with conformal guarantees for LLM planners (KnowNo, IntroPlan) and its VLA version (INSIGHT).
- World-model and VLM detectors: Foresight, Cosmos-latent monitors, AHA, FailSafe.

**Open or thin**
- How conformal coverage and lead time degrade as a function of the size of a graded viewpoint or lighting shift, and whether weighted or adaptive conformal prediction repairs them. SAFECAST does not cover viewpoint or severity, and Early Warning Signals does not sweep magnitude.
- Monitors under model compression. This gap is now narrow. A NeurIPS 2026 paper flagged by a refutation vote reports that 4-bit SmolVLA keeps detection AUC but breaks the inherited conformal threshold. What remains is real w8a8 activation quantisation, several monitor families, and a measured effect of recalibration.
- Monitor cost on edge hardware and FPGAs: no work found reports a fixed-point, hardware-deployed conformal monitor for robot policies.
- No standard protocol yet for early warning versus false alarms under shift; AUCPDT and Knowing When to Yield are first steps.
- Small-VLA cascades that hand over to a larger model: NanoVLA and TUD (from refutation votes, unverified) already cover a large part of this.

## 3. Three open research questions

Candidates were scored after two adversarial refutation votes each. Two were dropped: the CPU cost of epistemic signals (refuted 2-0) and the small-to-large help cascade (split vote with strong prior work, NanoVLA and TUD).

**Q1. A conformal failure monitor in fixed point on FPGA.** Can a small Mahalanobis, RND or MLP monitor head on SmolVLA embeddings run in hls4ml at int8 or int4 with microsecond latency, and how much detection power (TPR at fixed coverage) does it lose compared with fp32 once it is recalibrated on bit-exact fixed-point scores?
- Novelty 3/5. The vote was 2-0 open, but recalibration restores coverage almost by construction, because split conformal is valid for any fixed score. The contribution is therefore in the systems results and the measured power loss, not a new guarantee.
- Impact 3/5.
- Feasibility 4/5. HLS C simulation and synthesis reports need no board or GPU. The SmolVLA embeddings already come from the LIBERO rollouts, and the work maps directly onto the JdeRobot FPGA-robotics internship.
- Closest prior work: FIPER and FAIL-Detect (floating-point monitors); hls4ml anomaly-detection autoencoders (arXiv 2006.10159); an FPGA probabilistic RNN that reports interval coverage (arXiv 2609.23141, read it in full first).

**Q2. Coverage under graded camera shift.** How do the coverage, lead time (AUCPDT) and false alarms per episode of a conformal failure alarm degrade with camera-pose shift magnitude? Does weighted conformal prediction (density ratio from embedding distance) or online adaptive conformal prediction hold coverage along that axis?
- Novelty 3/5. The vote was split 1-1. Every component exists, so the new part is the dose-response curve and the comparison of repair methods.
- Impact 4/5.
- Feasibility 4/5. It reuses the vla-atlas camera grid and the camera1 result directly. SmolVLA rollouts are slow on MPS but already budgeted.
- Closest prior work: SAFECAST (2608.04246), Early Warning Signals (2606.29699), and, per the votes, VLA-Scope (2609.21246), AdaptNC (2602.01629) and Streaming Failure Forecasting (2611.11688). Read all of these before starting.

**Q3. Real activation quantisation and monitor recalibration.** For SmolVLA quantised with real w8a8 and w4g32a8 post-training quantisation, do the monitor families (LLMD, RND, STAC/ACC) keep their AUROC while their inherited conformal coverage drifts? How many calibration rollouts from the quantised model does recalibration need?
- Novelty 2/5. A vote cites a NeurIPS 2026 paper, "Rank-Preserving, Threshold-Breaking" (https://neurips.cc/virtual/2026/162893, not verified), that already tests simulated 4-bit SmolVLA on LIBERO-Spatial. Zollo and Zemel also cover quantised OpenVLA confidence. Only the extension is left: real activation quantisation, several monitor families and the recalibration sample cost.
- Impact 3/5.
- Feasibility 5/5. The frozen PREREG rollouts already exist, so this is close to a free add-on to the quantisation paper. Cite those two works and position the study as a replication plus extension.

## 4. Competing groups to watch
- TRI (Itkina, Nishimura) with U Toronto (Shkurti, Gilitschenski): SAFE and FAIL-Detect. The most active group on VLA failure detection.
- TUM LSY (Schoellig) with ETH (Krause): FIPER and flow-VLA uncertainty. The closest work to SmolVLA-style policies.
- Stanford (Pavone, Bohg; Agia, Sinha): Sentinel, AESOP, the deployment-reliability thesis.
- Yale (Tesca Fitzgerald): INSIGHT and WAIT (Dec 2026).
- KIT ALR (Neumann): VLA-FAIL and the AUCPDT metric.
- USC GLAMOR (Thomason): SAFECAST. The closest threat to Q2.
- UW-Madison (Sharon Li) with Georgia Tech (Kira): Hide-and-Seek, with OOD expertise.
- Princeton IRoM (Majumdar) and the Fisac lab: KnowNo, IntroPlan and conformal help requests.
- Columbia (Zemel, Zollo): VLA calibration, at the same institution. A likely advisor or collaborator rather than a rival.
- The authors of FabriVLA, VLAQuantBench and the NeurIPS 2026 "Rank-Preserving, Threshold-Breaking" paper, for work on small or quantised VLAs with conformal monitors.

## Methods note
- Candidate works came from parallel searches of arXiv, Semantic Scholar, OpenReview, GitHub and lab pages. Each listed work was checked on its arXiv abs page for title, authors and date. Venues come from the arXiv comments where possible; otherwise they are marked unverified in the source data (AHA ICLR, Conformal Policy Learning ICRA, Perceive With Confidence CoRL).
- Several affiliations were not checked: VLAConf, Shifting Uncertainty, Lee and Har, FabriVLA, Knowing When to Yield.
- Corrections made during checking: a duplicate FIPER entry was merged, a duplicate Shifting Uncertainty entry was merged, the FailureSpot summary was corrected, the claim that VLAQuantBench reports "only success rates" was softened, and several venues were fixed (Hide-and-Seek NeurIPS 2026, CalVLA workshop).
- Each candidate gap got two independent adversarial refutation votes. Those votes cite some works that were not verified in this run: Rank-Preserving Threshold-Breaking, Structured Velocity-Field Disagreement, arXiv 2607.27933, GUARD, VLA-Scope, AdaptNC, Streaming Failure Forecasting, NanoVLA, TUD and BOKBO. They appear here only as threats to check, not in the verified list.
- Gaps were checked against abstracts and partial full texts, not complete readings. The Dec 2026 preprint stream is moving fast, so re-check before committing to any direction.
