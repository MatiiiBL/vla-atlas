# Scouting: VLA robustness benchmarks and failure taxonomies

Date: 2026-12-07. Scope: systematic evaluation of generalist robot policies (VLAs) under perturbation, failure taxonomies, and the parts of that literature that touch vla-atlas (camera/colour/lighting sweeps on LIBERO + SmolVLA, quantisation study w8a8/w4g32a8) and FPGA deployment.

Caveat: many entries are 2026 arXiv preprints. Each was checked for its title, authors and link. Venue claims marked "not checked" are unconfirmed. Group affiliations are often guesses and are labelled that way.

## 1. Annotated list of relevant works (40)

### A. Perturbation robustness benchmarks
1. **LIBERO-Plus** (Fei et al., 2025), https://arxiv.org/abs/2510.13626: perturbs LIBERO along 7 dimensions (21 components). Success falls from ~95% to <30%. Camera and robot initial state hurt most, and models largely ignore language.
2. **LIBERO-PRO** (Zhou et al., 2025), https://arxiv.org/abs/2510.03827: object, initial-state, instruction and layout shifts. OpenVLA, pi0 and pi0.5 go from >90% to ~0%, which points to memorisation.
3. **LIBERO-Pro2.0** (Zhou et al., 2026), https://arxiv.org/abs/2610.24587: 17 policies. Runtime shifts cost 26.5 points on average, and the cost varies a lot by perturbation type.
4. **LIBERO-MOR** (Chen et al., Nov 2026), https://arxiv.org/abs/2611.28867: perturbs every stage of the VLA pipeline. Very close to what vla-atlas does.
5. **VLATest** (Wang et al., FSE 2025), https://arxiv.org/abs/2409.12894: fuzzing-style generation of 18,604 ManiSkill2 scenes. Camera pose, lighting, unseen objects and distractors.
6. **LADEV** (Wang et al., 2024), https://arxiv.org/abs/2410.05191: language-driven scene generation and instruction paraphrasing from the same group.
7. **THE COLOSSEUM** (Pumacay et al., RSS 2024), https://arxiv.org/abs/2402.08191: RLBench with 14 perturbation axes.
8. **Colosseum V2** (Morgan et al., RA-L 2026), https://arxiv.org/abs/2605.27759: ManiSkill, 28 tasks, 16 factors. Simulation predicts real drops in relative terms (R^2 0.80) but not absolute success. Initial pose is the worst factor.
9. **VLA-Arena** (Zhang et al., ICML 2026), https://arxiv.org/abs/2512.22539: 170 tasks across safety, distractor, extrapolation and long-horizon groups, at levels L0-L2.
10. **VLA-GAUGE** (Xiao et al., 2026), https://arxiv.org/abs/2610.16567: single-factor and combined perturbations on 12 VLAs. Fine-tuning guided by its diagnosis gives pi0.5 +31.8 points.
11. **STRONG-VLA** (Xie et al., 2026), https://arxiv.org/abs/2604.10055: 28 text and visual perturbation channels plus decoupled robustness training.
12. **RobustVLA** (Guo et al., 2025), https://arxiv.org/abs/2510.00037: perturbations to actions, observations, environment and instructions, plus hardening.
13. **Eva-VLA** (Liu et al., 2025), https://arxiv.org/abs/2509.18953: optimises physical variations to find worst cases on LIBERO.
14. **SimplerEnv** (Li et al., CoRL 2024), https://arxiv.org/abs/2405.05941: real-to-sim evaluation that tracks real-world performance, with variants for lighting, background and camera.
15. **GemBench** (Garcia et al., 2024), https://arxiv.org/abs/2410.01345: four levels of generalisation (placement, rigid, articulated, long-horizon).
16. **VLABench** (Zhang et al., 2024), https://arxiv.org/abs/2412.18194: knowledge, implicit intent and long-horizon reasoning.
17. **INT-ACT** (Fang et al., 2025), https://arxiv.org/abs/2506.09930: separates intention (correct target) from execution.

### B. Evaluation methodology and behavioural metrics
18. **What Are We Actually Benchmarking in Robot Manipulation?** (Jiang et al., 2026), https://arxiv.org/abs/2606.04233: a language-free 0.09B probe matches SOTA on LIBERO, and only ~20% of SOTA claims are statistically significant.
19. **Is Success All You Need?** (Higham et al., 2026), https://arxiv.org/abs/2610.01351: behavioural metrics (smoothness, gripper chatter) on LIBERO and LIBERO-Plus. Equal success rates can hide different behaviour.
20. **RageVLA** (Singh & Kanjilal, 2026), https://arxiv.org/abs/2611.23517: augmentation training tops the LIBERO-Plus and LIBERO-PRO leaderboards. Flags an omission in the LIBERO-PRO leaderboard.
21. **LIBERO-RECOVER** (Liu et al., 2026), https://arxiv.org/abs/2609.05178: 1,000+ scenarios starting from real failure states, testing recovery.
22. **Paraphrase Consensus Is Not Self-Consistency** (Li et al., 2026), https://arxiv.org/abs/2610.19438: reconciles "paraphrase breaks VLAs" with "VLAs ignore language". Rewording costs OpenVLA 38 points.
23. **LIBERO-Para** (Kim et al., 2026), https://arxiv.org/abs/2603.28301: 43 paraphrase types and the PRIDE difficulty metric.
24. **LangGap** (Hou & Zhao, 2026), https://arxiv.org/abs/2603.00592: VLAs ignore language when the layout stays fixed. Targeted augmentation partly fixes this.

### C. Failure taxonomies and failure analysis
25. **Experiences from Benchmarking VLAs** (Zhang, Qi, Zheng, 2025), https://arxiv.org/abs/2511.11298: real-robot error taxonomy, cross-validated by annotators (state drift, grounding failures, execution slips).
26. **SO-101 failure and recovery** (Yu & Qiu, 2026), https://arxiv.org/abs/2606.08881: low-cost arm. Splits failures into semantic and execution, with recovery-aware metrics.
27. **Unsupervised Discovery of Failure Taxonomies** (Gupta, Ciftci, Bansal, 2025), https://arxiv.org/abs/2506.06570: clusters MLLM failure explanations from robot logs.
28. **AHA** (Duan et al., 2024), https://arxiv.org/abs/2410.00371: a VLM trained on a procedural failure taxonomy (incomplete grasp, slip, wrong object, and so on).
29. **RoboFAC** (Ye et al., 2025), https://arxiv.org/abs/2505.12224: dataset and VLM for analysing and correcting failures at the planning, motion and execution levels.
30. **Failing Forward** (Zheng et al., NeurIPS 2026), https://arxiv.org/abs/2605.08434: learns from failed rollouts. Grasp failure dominates.

### D. Runtime failure detection
31. **SAFE** (Gu et al., NeurIPS 2025), https://arxiv.org/abs/2506.09937: probes on internal features with conformal thresholds, generalising across tasks.
32. **FAIL-Detect** (Xu et al., 2025), https://arxiv.org/abs/2503.08558: uncertainty plus conformal prediction, using only success data.
33. **Hide-and-Seek in Trajectories** (Park et al., NeurIPS 2026), https://arxiv.org/abs/2605.30834: runtime monitors trained from labels on whole trajectories.
34. **Perturbation-Based Epistemic Uncertainty** (Lee & Har, 2026), https://arxiv.org/abs/2606.20754: training-free detection from disagreement under low-rank weight perturbations, evaluated on LIBERO-PRO.

### E. Quantisation and hardware (closest to vla-atlas and the FPGA work)
35. **LoopQ** (Bukhari, Almgren, Ali-Eldin, Nov 2026), https://arxiv.org/abs/2611.05093: >180k closed-loop episodes of quantised VLAs on LIBERO and LIBERO-plus. Settings that lose nothing on LIBERO drop 1.5-4.3 points under perturbation. **The main competitor.**
36. **QCRL: Recovering Low-Bit Failures** (Park et al., 2026), https://arxiv.org/abs/2610.15675: 4,050 real trials. Low-bit models fail on long-horizon tasks and under visual and semantic shift. RL recovery reaches ~full precision on Jetson Thor.
37. **QVLA** (Xu et al., 2026), https://arxiv.org/abs/2602.03782: channel-wise mixed precision. Finds the vision encoder robust, but tests on plain LIBERO only.
38. **QuantVLA** (Zhang et al., 2026), https://arxiv.org/abs/2602.20309: PTQ that includes the DiT action head. No robustness evaluation.
39. **EdgeDAE** (Chen et al., 2026), https://arxiv.org/abs/2610.00311: diffusion action expert run in fixed point on a KR260 FPGA (104 to 49.5 ms). Reports latency only.
40. **Weight Precision Rising over Flow Steps** (Geens et al., KU Leuven, 2026), https://arxiv.org/abs/2611.24234: RTL accelerator for the action head, 3.9x faster than BF16. In-distribution success only.

Other verified works not listed above: DA-PTQ (2604.11572), DyQ-VLA (2603.07904), HBVLA (2602.13710), XPU characterisation (2604.24447), LiteVLA-Edge (2603.03380), stage-aware token pruning (2610.05273), Streaming Failure Forecasting (2611.11688). Adversarial work: Wang et al. patches (2411.13587), Jones et al. (2506.03350), UPA-RFAS (2511.21192), EDPA (2510.13237), partially observable patches (2606.03556), BadVLA (2505.16640), RoboPAIR (2410.13691). Language and safety: AGENTSAFE (2506.14697), RoboJailBench (2605.19328), concept-dictionary safety (2602.01834). Surveys: VLA safety (2604.23775) and the evaluation-bottleneck survey (preprints.org 202606.0425).

## 2. Solved vs open

**Largely settled (do not redo):**
- VLAs at the 95%+ LIBERO level collapse under simple shifts. Camera viewpoint, robot initial state and object position are the most damaging, which LIBERO-Plus, LIBERO-PRO, Colosseum V2 and VLA-GAUGE all show.
- Perturbation benchmark infrastructure already exists in LIBERO, ManiSkill and RLBench. Another general perturbation suite adds little unless it measures something new. LIBERO-MOR and LIBERO-Pro2.0 arrived in the last two months.
- VLAs often ignore language, yet paraphrasing still hurts them. Several 2026 papers address this tension.
- Augmentation and targeted fine-tuning recover much of the lost robustness (RageVLA, VLA-GAUGE, STRONG-VLA).
- Plain LIBERO success is a weak and often statistically insignificant signal (Jiang et al. 2026).
- Quantised VLAs lose more under perturbation than plain LIBERO shows (LoopQ). Low-bit failure is concentrated in long-horizon tasks and visual/semantic shift (QCRL).
- Bit-flip attacks on VLAs in bf16 or int8 floating point: arXiv 2608.15475 (found by refuters).

**Still open:**
- No standard failure taxonomy connects to the perturbation benchmarks. Benchmarks report success rates, and the taxonomies (AHA, RoboFAC, Zhang et al., SO-101) are separate from the perturbation axes.
- Robustness results are rarely given with dose-response curves, direction splits or confidence intervals.
- Every quantisation × perturbation result is an aggregate success number on large VLAs on GPU or Jetson. None breaks results down by failure category, by quantised component or by axis, and none uses a small CPU-class VLA.
- Hardware number formats (fixed point, block floating point, INT8 saturation) have not been checked for closed-loop robustness. FPGA VLA papers report latency only.
- Failure monitors have not been tested under perturbation and quantisation together across several detector families.

## 3. Three open research questions (all survived refutation, 0/2 refuting votes)

### Q1. Does PTQ (w8a8, w4g32a8) change *which* failure categories SmolVLA shows under camera, lighting and colour shifts, not just how often it fails?
- **Novelty 4, Impact 3, Feasibility 4.**
- Why: LoopQ (2611.05093) reports only aggregate success by difficulty level and suite, for pi0.5, GR00T, OpenVLA-OFT and UniVLA. "Quantizing in the Loop" (2611.30178) studies activation drift, not behavioural categories. Neither labels failures as grasp miss, wrong object, freeze or drift. The question builds on the frozen vla-atlas PREREG rollouts. Labels can come from rules over end-effector and gripper traces, combined with the behavioural metrics of Higham et al. (2610.01351). No GPU is needed.
- Closest prior work from the refuters: LoopQ 2611.05093, Quantizing in the Loop 2611.30178, QuantVLA 2602.20309, failure taxonomy 2511.11298, and the NeurIPS 2026 paper on post-training decalibration of safety monitors. Risk: an appendix in LoopQ might break results down by category. Check before starting.
- Constraint: run this as a separate preregistered analysis. Do not change the frozen study.

### Q2. Do FPGA number formats (Qm.n fixed point, block floating point, INT8 DSP paths with saturation and rounding) in a small VLA's action expert change closed-loop robustness under perturbation beyond what int8 PTQ predicts?
- **Novelty 5 (narrowed), Impact 3, Feasibility 3.**
- Why: EdgeDAE (2610.00311) and the flow-precision accelerator (2611.24234) report latency or in-distribution success only. Bit-accurate formats can be emulated in PyTorch on CPU, and a KR260 run depends on the JdeRobot internship. This connects the FPGA interest directly to robustness.
- Narrowing required by both refuters: **drop the random bit-flip arm**. "Bit-Flip Attacks on VLAs" (2608.15475) already measures closed-loop LIBERO success after flips, finds the action head most vulnerable, and covers INT8 weights. Cite it and keep the focus on format and accumulation/saturation semantics under perturbation. Also cite VLAQuantBench (2609.25376), LoopQ and 2611.30178.

### Q3. Do runtime failure monitors (SAFE-style probes, FAIL-Detect uncertainty, weight-perturbation disagreement) still work under LIBERO-Plus-style perturbations *combined with* quantisation, on SmolVLA, within an edge compute budget?
- **Novelty 3 (narrowed from 4), Impact 4, Feasibility 3.**
- Why: monitors are what make edge deployment safe. Rollouts and internal features can be reused from vla-atlas, and small probes train on CPU. Weight-perturbation detectors multiply inference cost, so measure that cost as part of the edge budget.
- Narrowing required by refuters: "Rank-Preserving, Threshold-Breaking" (NeurIPS 2026, https://neurips.cc/virtual/2026/162893) already shows that on SmolVLA with simulated 4-/8-bit quantisation and clean LIBERO-Spatial, probe AUC holds while conformal thresholds drift. arXiv 2606.29699 tests probes under visual shifts without quantisation, and RESCUE (2610.13516) tests monitors on a LIBERO-Plus noise track. The open part is the factorial design (perturbation axis × precision × detector family) with measured CPU/edge cost. Present it as an extension of the NeurIPS 2026 paper.

Other gaps that survived but were not chosen: the quantisation sensitivity map by component and axis (strong, and a good follow-up to Q1); dose-response for camera direction asymmetry (the vla-atlas camera1 effect did not replicate, p 0.117, so a null result is likely); and adversarial-patch transfer across precisions (needs gradients through SmolVLA on MPS, which is slow).

## 4. Closest competing groups to watch
- **Bukhari / Almgren / Ali-Eldin** (likely Chalmers): LoopQ. Most direct overlap with the vla-atlas quantisation work.
- **Zxy-MLlab / Lichao Sun / Pan Zhou** (LIBERO-PRO, Pro2.0, BadVLA): high output on robustness and attacks.
- **LIBERO-Plus authors** (Fei et al., likely Fudan) and the **LIBERO-MOR** authors (Chen, Tu, Xu): pipeline-wide perturbation on LIBERO.
- **Lei Ma's group** (VLATest, LADEV): software-testing approach to VLAs.
- **Thomason / Sukhatme (USC) and Fox / Krishna (UW / NVIDIA)**: Colosseum, Colosseum V2, AHA. One Colosseum V2 co-author is at Columbia.
- **TRI (Nishimura, Itkina)** and **Gilitschenski / Shkurti (Toronto)**: FAIL-Detect and SAFE monitors.
- **Jungwook Choi lab** (QCRL) and **Verhelst (KU Leuven MICAS)** / **Sitao Huang (UC Irvine)** (EdgeDAE): hardware-aware VLA quantisation and FPGA/ASIC acceleration.
- **Matthew Walter (TTIC)**: rigour in benchmarking and significance testing.

## Methods note
- Candidates came from parallel subagent searches of arXiv, Semantic Scholar, OpenReview, GitHub and lab pages. Each work's title, authors and link were checked against its arXiv or official page. Venues marked "not checked" were not confirmed. One candidate failed verification and was dropped. Colosseum V2 came up twice and was merged.
- Each candidate gap went to two independent refuters, whose job was to find prior work that closes it. All six candidate gaps received 0/2 refuting votes. Several were narrowed: the bit-flip arm was removed from Q2, Q3 was reframed around the NeurIPS 2026 decalibration paper, and the natural-shift half of the adversarial gap was found to be covered by LoopQ. Refuters mostly read search snippets and abstracts, not full papers. Before committing to Q1, read the LoopQ appendix in full.
- Some prior work cited only by refuters (2608.15475, 2611.30178, 2609.25376, 2606.29699, 2610.13516, the NeurIPS 2026 decalibration paper) was not separately verified for authors.
