# Scouting: mechanistic interpretability of VLAs, and repairing distribution-shift failures without retraining

Date: 2026-12-07. Branch `MatiiiBL/scout-mech-interp`. Status: scouting notes, not results.

Scope: probing, circuits, activation patching, sparse autoencoders, and steering or model editing in
vision-language-action models (OpenVLA, pi0/pi0.5, Octo, SmolVLA, GR00T and others). The focus is on
explaining and fixing failures under distribution shift (camera viewpoint, lighting, objects) without
retraining, at a scale that runs on the M4 MacBook Air (16 GB, MPS, no NVIDIA GPU) that vla-atlas uses.

## Method

- **Sources searched.**
  - arXiv (listings and API) and the Semantic Scholar API.
  - OpenReview for CoRL, RSS, ICRA, NeurIPS and ICLR 2024-2026, and the NeurIPS and ICML 2026 workshops.
    OpenReview often served a bot challenge, so workshop papers were checked on the neurips.cc and icml.cc
    virtual pages, with the Wayback Machine as a fallback.
  - PMLR, CVF open access, MDPI/PMC, GitHub (repositories and READMEs), and lab and project pages.
- **Verification of works.** Each claimed paper was checked against its primary page: title, authors,
  venue, link and code. Its one-line claim was checked against the abstract or full text.
  - **71 works verified to exist. 1 dropped** (could not be verified).
  - Many one-liners were corrected along the way, for example:
    - the CTRL-STEER title;
    - the LIBERO-Plus all-black-frame claim;
    - the VLA-Trace venue;
    - the overclaim that test-time registers apply to SigLIP.
- **Gap refutation.**
  - Six candidate research gaps each went to three independent adversarial refuters. Their brief was to find
    prior work that closes the gap, or to argue it is ill-posed, using the vla-atlas code and data where
    useful.
  - A gap survives with fewer than 2 of 3 refuting votes. Four survived and two were refuted (Section 3).
  - Works the refuters found are marked **†**. Each has a link, and the refuters checked it by fetching its
    page.
  - The quantisation papers marked † were also verified independently in the quantisation paper's own
    94-entry citation audit (branch `MatiiiBL/qr-related-work`).
- **Checks made while writing this file.**
  - Re-ran the refuters' read-only behavioural scripts on `camera1-5x20x2` and `camera2-7x20x2-fresh`. The
    numbers in Q1 come from that re-run.
  - Confirmed three † papers on arXiv (Suh et al., Waseda et al., QuAR).
  - Read the Bajaj paper source and the SHIELD report text that the refuters had fetched.
  - Checked the code facts on their branches: the `atlas/quantize.py` docstring, `PREREG_EXTENSION.md`, the
    fine-tune's frozen-VLM setting, and the lerobot SmolVLA code.
  - One refuter claim was wrong and is corrected here. SmolVLA-LIBERO runs **all 32** SmolVLM2 text layers,
    not 16: `num_vlm_layers` is 0 in its config, and lerobot only truncates when it is above 0.
- **Limits.**
  - The refuters' shared web-search budget ran out partway through. After that they fetched known pages
    directly.
  - Coverage of papers under review (ICLR 2027, CoRL 2026 camera-ready) and of GitHub code is incomplete.
  - A paper posted in the last few weeks may be missing.
- **Citation rule.** This file cites only works from the verified list, or works found by refuters with a
  link.

## 1. The most relevant verified works (40)

Each entry gives the paper link, authors, venue and year, code, and one line on what it shows.

### A. Interpretability and steering of VLAs

1. **[Mechanistic interpretability for steering vision-language-action models](https://arxiv.org/abs/2509.00328)**
   Bear Häon, Kaylene Stocking, Ian Chuang, Claire Tomlin. *CoRL 2025 (PMLR 305).*
   Code: [Physical-AI-Safety-Institute/mechanistic-steering-vlas](https://github.com/Physical-AI-Safety-Institute/mechanistic-steering-vlas).
   Projects FFN activations onto the token-embedding basis to find sparse semantic directions (speed,
   direction). These steer OpenVLA in LIBERO and pi0 on a real UR5 zero-shot. Not aimed at distribution
   shift.
2. **[Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models](https://arxiv.org/abs/2603.19233)**
   Bryce Grant, Xijia Zhao, Peng Wang. *NeurIPS 2026 (poster).*
   Code: [CWRU-AISM/action-atlas](https://github.com/CWRU-AISM/action-atlas).
   520+ SAEs and 420k+ rollouts across pi0.5, OpenVLA-OFT, X-VLA, SmolVLA and GR00T. Injected action-expert
   activations replay task A's motor program, bound to absolute workspace coordinates (SmolVLA 52.1%). This
   is offered as a mechanistic account of perturbation brittleness.
3. **[Sparse Autoencoders Reveal Interpretable and Steerable Features in VLA Models](https://arxiv.org/abs/2603.19183)**
   Aiden Swann, Lachlain McGranahan, Hugo Buurmeijer, Monroe Kennedy III, Mac Schwager. *arXiv 2026.*
   Code: [swannaiden/drvla](https://github.com/swannaiden/drvla).
   SAEs on pi0.5 (and OpenVLA) separate a few general features (32 of 2,044 at layer 5) from memorised ones.
   Amplifying the general ones steers behaviour in LIBERO and on DROID hardware.
4. **[Event-Grounded Sparse Autoencoders for Vision-Language-Action Policies](https://arxiv.org/abs/2605.17204)**
   Xinchen Jin, Aditya Chatterjee, Pranav Kumar, Rohan Paleja. *NeurIPS 2026.* Code: none found.
   Ranks SAE features by behavioural events (keyframes clustered from end-effector trajectories) rather than
   text, giving the strongest causal effects on OpenVLA and pi0.5. Concludes SAEs are a sparse but imperfect
   basis for intervention.
5. **[Causal Analysis of Robot Foundation Models Enables Efficiency Gains](https://arxiv.org/abs/2610.20750)**
   Aiden Swann, Mathilde Papillon, Mozes Jacobs, et al. (Goodfire, Stanford, UCSB, Harvard). *arXiv 2026.*
   Code: [goodfire-ai/robotics_causal_analysis](https://github.com/goodfire-ai/robotics_causal_analysis).
   Activation patching finds an "action-conditioning interface": one to three mid-to-late layers carry most
   of the backbone's influence on the action expert. Restricting the expert to them cuts FLOPs by about 33%
   at equal success.
6. **[A Phenomenology of Neural Geometry in Vision-Language-Action Models](https://arxiv.org/abs/2610.20840)**
   Mozes Jacobs, Aiden Swann, Mathilde Papillon, et al. (Goodfire with Harvard, Stanford, UCSB). *arXiv 2026.*
   Code: [goodfire-ai/vla-geometry](https://github.com/goodfire-ai/vla-geometry).
   Task concepts have curved, multi-dimensional geometry: wrist orientation is an arc, and distance-to-target
   is split into coarse and fine rulers. The same geometry recurs in MolmoBot, pi0.5 and MolmoAct2, and the
   paper steers along it.
7. **[Observing and Controlling Features in Vision-Language-Action Models](https://arxiv.org/abs/2603.05487)**
   Hugo Buurmeijer, Carmen Amo Alonso, Aiden Swann, Marco Pavone. *arXiv 2026.* Code: none found.
   Linear "observers" read state and action from four VLAs. A minimal-edit controller keeps the readings
   within target ranges in closed loop (pi0.5, LIBERO and DROID), at about 1% overhead with no fine-tuning.
   A template for training-free repair.
8. **[DiMaS: Distribution Matching for Steering Vision-Language-Action Models](https://arxiv.org/abs/2607.14280)**
   Pegah Khayatan, Sara Meziane, Jayneel Parekh, Matthieu Cord. *arXiv 2026.*
   Code: [pegah-kh/dimas](https://github.com/pegah-kh/dimas).
   In flow-matching action experts, behaviour is linearly decodable but not linearly steerable. Transporting
   activations between distributions controls speed and height in **SmolVLA** and pi0.5 on LIBERO. No camera
   or lighting shift.
9. **[Closed-Loop Neural Activation Control in Vision-Language-Action Models](https://arxiv.org/abs/2606.00269)** (CTRL-STEER)
   Abhijith Babu, Ramneet Kaur, Nathaniel D. Bastian, Olivera Kotevska, Susmit Jha, Yanzhao Wu, Sumit Kumar Jha,
   Anirban Roy. *CVPR 2026 VisCon workshop.* Code: none found.
   A PID or RL feedback controller sets the steering strength online along motion-aligned residual directions
   in a fine-tuned OpenVLA. More stable than fixed coefficients. Targets behaviour concepts, not shift.
10. **[VLA-Trace: Diagnosing Vision-Language-Action Models through Representation and Behavior Tracing](https://arxiv.org/abs/2605.30117)**
    Haoyuan Shi, Xiancong Ren, Yingji Zhang, et al. (X-Humanoid and others). *EMNLP 2026.*
    Code: [VLA-Trace/VLA-Trace](https://github.com/VLA-Trace/VLA-Trace).
    Uses checkpoint-drift CKA, attention knockout per modality pathway, and behavioural probes on pi0.5 and
    OpenVLA in LIBERO. pi0.5 relies mainly on a visual-to-action pathway. Activation patching is left to future
    work.
11. **[The Hitchhiker's Guide to Mechanistic Interpretability of Vision-Language-Action Models](https://openreview.net/forum?id=mS9nh3L3iN)**
    Aryan Goyal. *ICML 2026 Mechanistic Interpretability workshop.* Code: none.
    LLM interpretability tools assume properties, such as one residual stream and one unembedding, that VLAs
    lack, so the tools can give plausible but invalid output. Maps which tools are safe for each VLA
    architecture type.
12. **[Partial Composition, Not Blind Substitution: Decomposing a Grounding Failure in VLA Models](https://neurips.cc/virtual/2026/162908)**
    Michael Schmalz, Anant Gupta. *NeurIPS 2026 RoboPAD workshop.* Code: promised.
    A 130-site patching sweep on LIBERO-finetuned **SmolVLA** seemed to localise a failure. A no-failure
    control produced the same profile, and no site survived correction. This is the main warning for any
    patching study on SmolVLA.
13. **[Beyond the Sink Interpretation: Radial Attention in Flow-Based VLA Policies](https://arxiv.org/abs/2611.26385)**
    Yuxi Zheng, Yueqian Lin, Yudong Liu, Zijia Tang, Junyu Pan, Yiheng Wang, Hai Helen Li, Yiran Chen (Duke).
    *arXiv 2026.* Code: none found.
    In pi0.5, RoPE explains the high-attention endpoint action tokens, which are not sinks. The BOS token does
    act as a sink, and zeroing its value raised success in two paired runs. Appendix G shows **SmolVLA has no
    BOS token**, and the mechanism does not transfer.

### B. Explaining and repairing shift failures from inside the model

14. **[When Listening Becomes Easier: Scrubbing Visual Cues for Shortcut-Free VLAs](https://arxiv.org/abs/2610.10912)**
    Jasper Gerigk, Kenzo Aspuru-Takata, Chin-Hsuan Wu, Mohammad Mohammadi, Shuhong Zheng, Igor Gilitschenski.
    *arXiv 2026.* Code: none found.
    Layer-wise attention knockout on pi0, pi0.5 and **SmolVLA**, with viewpoint and background shortcuts on
    LIBERO-Spatial. Shortcuts enter action representations early. A rollout-free "action margin" tracks the
    shortcut rate (Kendall tau-b 0.83). The fix retrains the model. It varies the size of the viewpoint change,
    never its direction.
15. **[Block the Heads: Improving the Robustness of VLAs to Spatial Object Perturbation via Attention-Head Blocking](https://neurips.cc/virtual/2026/164969)**
    Yunsu Lee, Kisung Shin, Suhyung Choi, Hyundo Lee, Sujin Jeon, Byoung-Tak Zhang. *NeurIPS 2026 workshop
    (OpenReview ei1BNFHxTo).* Code: none found.
    Under object-position shift, the new position is encoded at every layer but not used. Blocking the
    competing heads at inference helps in 3 of 6 VLAs (OpenVLA-OFT 2.5% to 14.2%).
16. **[Seeing Is Not Reaching: Instruction Shortcuts Override Visual Grounding in VLA Models](https://arxiv.org/abs/2611.32206)**
    Qing Zhang, Xuesong Li, Zhaoyuan Yang, Changlin Song, Xinyu Tian, Jing Zhang. *arXiv 2026.*
    Code: [QZhang2111/psg](https://github.com/QZhang2111/psg).
    Attention masks show that an instruction shortcut overrides visual grounding and sends the arm to an
    object's training location. Training-free Pathway-Separated Guidance raises success under position
    perturbation on LIBERO-PRO from 16.6% to 40.8%. SmolVLA appears in the paper's tables, though not in the
    abstract.
17. **[RoboIRS: Inference-Time Internal Representation Steering for Generalist Robot Policies](https://arxiv.org/abs/2610.04681)**
    Jiuzhou Lei, Chang Liu, Dayou Li, Zhiyuan Zhang, Xiao Liang, Yu She, Zhiwen Fan, Minghui Zheng. *arXiv 2026.*
    Project: [rollingoat.github.io/roboirs](https://rollingoat.github.io/roboirs/).
    Classifiers trained on success vs failure choose sites and directions in pi0.5's action expert. Steering
    with frozen weights lifts 15 LIBERO-PRO background and layout tasks from 44.4% to 66.2%. It needs outcome
    labels, and camera and lighting are not tested.
18. **[Contrastive Conceptor Activation Steering (COAST)](https://arxiv.org/abs/2605.17144)**
    Miranda Muqing Miao, Subin Kim, Brandon Yang, Lyle Ungar. *arXiv 2026 (submitted to NeurIPS 2026).*
    Code: none found.
    A conceptor for "success AND NOT failure" softly projects one action-expert layer. Gains are above 20
    points in simulation and above 40 on real robots, across pi0.5, pi0-FAST, GR00T N1.5 and Diffusion Policy.
    Failure subspaces transfer across tasks. Outcome labels are needed.
19. **[Steering Robustness into World Action Models via Mechanistic Interpretability and Optimal Control](https://arxiv.org/abs/2607.14943)** (WA-LQR)
    Jihoon Hong, Julian Skifstad, Qiyue Dai, Alice Chan, Glen Chou. *arXiv 2026.*
    Code: [trustworthyrobotics/steering_robustness_WAMs](https://github.com/trustworthyrobotics/steering_robustness_WAMs).
    Contrastive directions plus a reduced-order LQR controller improve LIBERO-10 robustness to camera-pose,
    gripper and noise perturbations, but only in world action models. Its App. D.1 reports the same
    mechanistic picture whether contrasts are split by success or by with/without perturbation, so a
    label-free contrast is close to what it does.
20. **[VLA Models Are More Generalizable Than You Think: Revisiting Physical and Spatial Modeling](https://arxiv.org/abs/2512.02902)** (FTM/FLA)
    Weiqi Li, Quande Zhang, Ruifeng Zhai, Liang Lin, Guangrun Wang. *CVPR 2026.* Code: none found.
    Viewpoint brittleness is traced to misaligned spatial modelling. A one-shot learned global affine on the
    visual tokens (about 4K parameters, one demo per task) lifts pi0.5's LIBERO viewpoint success from 48.5%
    to 87.1%. Any camera fix should be compared against this.
21. **[Don't Blind Your VLA: Aligning Visual Representations for OOD Generalization](https://arxiv.org/abs/2510.25616)**
    Nikita Kachaev, Mikhail Kolosov, Daniil Zelezetsky, Alexey K. Kovalev, Aleksandr I. Panov. *AAMAS 2026.*
    Code: [CognitiveAISystems/BlindVLA](https://github.com/CognitiveAISystems/BlindVLA).
    Probes and attention maps show that naive action fine-tuning degrades OpenVLA's inherited visual
    representations. Aligning the visual tokens to a frozen teacher during fine-tuning restores OOD
    generalisation.
22. **[Restoring Linguistic Grounding in VLA Models via Train-Free Attention Recalibration](https://arxiv.org/abs/2603.06001)** (IGAR)
    Ninghao Zhang, Bin Zhu, Shijie Zhou, Jingjing Chen. *ECCV 2026 according to the SMU repository and Semantic
    Scholar (not stated on arXiv).* Code: none found.
    Training-free: finds attention sinks and cross-modal heads, then moves attention from text sinks to the
    instruction tokens. This fixes "linguistic blindness" in pi0, pi0.5 and OpenVLA-OFT. The shift is in
    language, not vision.
23. **[Weight-Space Programming for Targeted Repair of Robot Foundation Models](https://arxiv.org/abs/2611.31715)**
    Kyle Coelho, Eugen Solowjow (Siemens Research). *arXiv 2026.* Code: none found.
    An LLM agent finds stuck-state signals in pi0.5's activations, then writes about 0.0002% of the
    action-expert weights to trigger a hand-specified correction, with no data or training. On RoboTwin, three
    of five fixes clearly worked.
24. **[Label-free Self-repair of Visual Fragility in World Action Models](https://arxiv.org/abs/2611.39284)** (ROOT)
    Zhiruo Zhou, Xiwen Chen, Zelin Li, Yinghao Wang, Xiaojun Zhu, Houde Liu. *arXiv 2026.* Code: promised.
    A change in table colour shows up mostly in the network's later half. A label-free LoRA trained to
    reproduce clean-view predictions gains 25.9 points on LIBERO-Plus. It needs about 15 A100-hours, so it is
    not feasible on a laptop.

### C. Probes and failure monitors

25. **[SAFE: Multitask Failure Detection for Vision-Language-Action Models](https://arxiv.org/abs/2506.09937)**
    Qiao Gu, Yuanliang Ju, Shengxiang Sun, Igor Gilitschenski, Haruki Nishimura, Masha Itkina, Florian Shkurti.
    *NeurIPS 2025.* Code/project: [vla-safe.github.io](https://vla-safe.github.io/).
    Last-layer features of OpenVLA, pi0 and pi0-FAST carry task-generic failure signals. Detectors with
    conformal thresholds flag failures on unseen tasks. Detection only.
26. **[Early Warning Signals for OpenVLA Failure under Visual Distribution Shift](https://arxiv.org/abs/2606.29699)**
    Dipesh Tharu Mahato, Rachel Ren. *arXiv 2026.* Code: none found.
    A layer-16 probe separates failed occlusion trajectories at AUROC 0.972 and transfers to camera jitter at
    0.689. It also fires 3.32 times per clean episode, so the claim is retrospective separability only.
27. **[VLA-Scope: Shift-Aware Failure Prediction for Vision-Language-Action Models](https://arxiv.org/abs/2609.21246)**
    Kaiwen Zhu, Dongfang Liu, Liangkai Liu. *arXiv 2026.* Code: none found.
    Pooled token embeddings detect OOD inputs (ROC-AUC 0.945), classify 7 LIBERO-Plus shift types at 91%, and
    predict OpenVLA failure (AUC 0.85). No fix.
28. **[ProbeAct: Probe-Guided Training-Free Failure Recovery in VLA Models](https://arxiv.org/abs/2606.09740)**
    Fan Zhang, Seongbin Park, Baharan Mirzasoleiman, Shahriar Talebi, Nader Sehatbakhsh (UCLA). *arXiv 2026.*
    Code: none found.
    A probe decodes the 3D positions of task objects from OpenVLA-OFT features, and a state machine flags
    empty grasps. A control-barrier filter then corrects the actions. LIBERO-Plus success rises from 69.6% to
    74.1% with no weight updates.
29. **[Decoding Task Progress from VLA Representations](https://arxiv.org/abs/2608.13474)**
    Atiksh Bhardwaj, Edward Weiyi Duan, Prithwish Dan, Wei-Chiu Ma, Preston Culbertson. *arXiv 2026.*
    Code: none found.
    Progress is linearly decodable from pi0.5's residual stream and works as a label-free OOD detector.
    Injecting along the probe direction does not steer the policy, which is the clearest "decodable is not
    steerable" warning.

### D. Camera and visual-shift benchmarks, and fixes from outside the model

30. **[LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models](https://arxiv.org/abs/2510.13626)**
    Senyu Fei, Siyin Wang, ..., Xipeng Qiu. *CVPR 2026.*
    Code: [sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus).
    10,030 perturbed LIBERO tasks over 7 factors. Success falls from about 95% to under 30%, mostly under
    camera and initial-state shifts. Masking only the third-person view keeps 43-67% under lighting changes,
    so the wrist view carries much of the robustness.
31. **[Homeward: No Place Like the Training View](https://arxiv.org/abs/2611.24455)**
    Mingyang Lyu, Yinqian Sun, ..., Bo Wang. *arXiv 2026.* Code: none found.
    Re-renders a moved camera back to the training view, with no training or calibration, rendering the arm
    from kinematics. Over 1,599 LIBERO-Plus camera variants, pi0.5 rises from 76.5% to 95.1%. It needs large
    3D models on a GPU.
32. **[AnyCamVLA: Zero-Shot Camera Adaptation for Viewpoint Robust VLA Models](https://arxiv.org/abs/2603.05868)**
    Hyeongjun Heo, Seungyeon Woo, Sang Min Kim, Junho Kim, Junho Lee, Yonghyeon Lee, Young Min Kim. *IROS 2026.*
    Project: [heo0224.github.io/AnyCamVLA](https://heo0224.github.io/AnyCamVLA/).
    A feed-forward novel-view-synthesis model (about 171M parameters) re-renders test images to the training
    camera for OpenVLA-OFT and pi0.5. It beats viewpoint-augmented fine-tuning.
33. **[Restoring the Right Stream: Training-Free OOD Robustness for Vision-Language-Action Policies](https://www.mdpi.com/1099-4300/28/9/975)** (G-PSMR)
    Zhiyin Yan, Gang Shen. *Entropy 28(9):975, 2026.* Code: none found.
    On a blind 1,120-instance test of frozen OpenVLA-OFT on LIBERO-Plus, its visual test-time augmentation did
    nothing (camera 60.0% to 59.4%). Only state debiasing held up. Its activation-steering baseline adds the
    mean clean-minus-corrupted residual at layer 16 and gave camera 62% to 65% in the earlier study.†
34. **[Adapting Vision-Language-Action Models to Unknown Visual Disruptions During Execution](https://arxiv.org/abs/2610.07946)** (SALT)
    Ahin Lee, Jinwoo Seo, Youngsoo Jang, Taesik Gong. *arXiv 2026.* Code: none found.
    Updates weights at test time toward the unexecuted remainder of the previous action chunk. **SmolVLA**
    rises from 43.9% to 53.2% over five corruptions on LIBERO-10. Its ActMAD baseline, which aligns the moments
    of SmolVLA's vision-encoder activations, gains almost nothing (43.9% to 44.5%).†
35. **[Lights, Camera, Malfunction: When Illumination Robustness Leaves VLA Models Blind to Color](https://arxiv.org/abs/2607.14698)**
    Marino Watanabe, Takami Sato, Kentaro Yoshioka (Keio). *arXiv 2026.*
    Project: [keio-csg.github.io/ChromaGuard](https://keio-csg.github.io/ChromaGuard/).
    A spotlight attack disrupts **SmolVLA**, and the usual colour-jitter defence makes the policy ignore colour
    (at most 48.8% on colour-dependent tasks, against 78.8%). The study is purely behavioural, so the internal
    explanation is open. It sits next to the vla-atlas colour and lighting runs.
36. **[Anatomy of a Closed-Loop Collapse: A Causal Case Study of a Compressed VLA Policy](https://arxiv.org/abs/2609.23048)**
    Fengze Jia (Ohio State). *IROS 2026 ScaleInfra workshop.*
    Records: [Xanadum/closed-loop-collapse](https://github.com/Xanadum/closed-loop-collapse).
    A compressed Octo student passes every offline check but succeeds in 0 of 72 SimplerEnv trials. A
    behavioural warning for the quantisation study that offline fidelity can miss a closed-loop collapse.

### E. Tools from VLM and ViT interpretability that transfer

37. **[Beyond the Training Cameras: Coverage-Controlled Probes of Viewing Direction in Frozen Vision Models](https://arxiv.org/abs/2611.19642)**
    Peize Ding (Columbia). *arXiv 2026, not peer-reviewed.* Code: none found.
    In rendered scenes, the relative viewing direction of two objects lies on a 2-D plane shared across scenes
    in eight frozen models, SigLIP So400m among them. Linear readouts extrapolate beyond the training cameras.
    On real scanned objects this breaks down, and editing the plane did not change the viewpoint. A possible
    local contact.
38. **[Prisma: An Open Source Toolkit for Mechanistic Interpretability in Vision and Video](https://arxiv.org/abs/2504.19475)**
    Sonia Joseph, Praneet Suresh, ..., Blake Aaron Richards. *CVPR 2025 MIV workshop.*
    Code: [Prisma-Multimodal/ViT-Prisma](https://github.com/Prisma-Multimodal/ViT-Prisma).
    TransformerLens-style hooks, ACDC, logit lens, and SAE and transcoder training for 75+ vision transformers.
    It has no SigLIP loader, so SmolVLA's encoder needs custom hooks.
39. **[Sparse Autoencoders Learn Monosemantic Features in Vision-Language Models](https://arxiv.org/abs/2504.02821)**
    Mateusz Pach, Shyamgopal Karthik, Quentin Bouniot, Serge Belongie, Zeynep Akata. *NeurIPS 2025.*
    Code: [ExplainableML/sae-for-vlm](https://github.com/ExplainableML/sae-for-vlm).
    SAEs on CLIP, SigLIP SoViT-400m and other encoders give far more monosemantic units than raw neurons, and
    clamping a vision-SAE latent steers LLaVA. The released SAEs do not cover SmolVLM2's smaller SigLIP.
40. **[Archetypal SAE: Adaptive and Stable Dictionary Learning for Concept Extraction in Large Vision Models](https://arxiv.org/abs/2502.12892)**
    Thomas Fel, Ekdeep Singh Lubana, Jacob S. Prince, Matthew Kowal, Victor Boutin, Isabel Papadimitriou, Binxu
    Wang, Martin Wattenberg, Demba Ba, Talia Konkle. *ICML 2025.*
    Code: [overcomplete](https://kempnerinstitute.github.io/overcomplete).
    Standard SAEs on DINOv2 and SigLIP are unstable across seeds: about half the concepts match between runs.
    Archetypal SAEs reach about 0.93. Run a seed-stability check before naming any "lighting" or "viewpoint"
    feature.

**Other verified works, not annotated (31).**

- **VLA probing and steering:**
  - [Wulff & Cangelosi, patching language grounding in pi0.5 and GR00T](https://arxiv.org/abs/2610.10178)
  - [Lu et al., symbolic-state probes in OpenVLA](https://arxiv.org/abs/2502.04558)
  - [Khan et al., SAE steering of a Magma-style VLA](https://openreview.net/forum?id=wtf3ww1EOL)
  - [Cai et al., reading and steering pi0.5 in English](https://openreview.net/forum?id=GQEGpBhtYk)
  - [SteerAct](https://arxiv.org/abs/2610.25632)
  - [Mitra et al., Robotic Steering](https://arxiv.org/abs/2511.22697)
  - [Zhang et al., success probes in frozen VLAs](https://arxiv.org/abs/2605.28527)
  - [Zhang, Wang & Lin, LLM weight edits of pi0.5](https://arxiv.org/abs/2611.09376)
  - [Embodied Interpretability (ISS/NMR)](https://arxiv.org/abs/2605.00321)
- **Shift benchmarks and fixes:**
  - [LIBERO-PRO](https://arxiv.org/abs/2510.03827)
  - [Aron et al., region-level validation of brightness and rotation](https://arxiv.org/abs/2609.22293)
  - [BYOVLA](https://arxiv.org/abs/2410.01971)
  - [Policy Contrastive Decoding](https://arxiv.org/abs/2505.13255)
  - [DTP](https://arxiv.org/abs/2601.16065)
  - [VLA-ZO](https://arxiv.org/abs/2610.06271)
  - [Verify, Act, Distill](https://arxiv.org/abs/2610.14885)
- **VLM and ViT tools:**
  - [Neo et al.](https://arxiv.org/abs/2410.07149)
  - [Nikankin et al.](https://arxiv.org/abs/2506.09047)
  - [test-time registers](https://arxiv.org/abs/2506.08010)
  - [PatchSAE](https://arxiv.org/abs/2412.05276)
  - [steering CLIP's ViT with SAEs](https://arxiv.org/abs/2504.08729)
  - [saev](https://arxiv.org/abs/2502.06755)
  - [Probe3D](https://arxiv.org/abs/2404.08636)
  - [Eyes Wide Shut](https://arxiv.org/abs/2401.06209)
  - [Hidden in plain sight](https://arxiv.org/abs/2506.08008)
  - [What's in the Image?](https://arxiv.org/abs/2411.17491)
  - [VTI](https://arxiv.org/abs/2410.15778)
  - [AdaptVis](https://arxiv.org/abs/2503.01773)
  - [Seeing but Not Believing](https://arxiv.org/abs/2510.17771)
  - [Basu et al.](https://arxiv.org/abs/2406.04236)
  - [VS2](https://arxiv.org/abs/2506.01247)

## 2. What is solved and what is open

### Largely solved, or well established

- **Reading information out of a VLA.** Gripper and object state, action direction, task progress and
  success are linearly decodable from hidden states (Lu et al.; Buurmeijer et al.; Bhardwaj et al.; SAFE;
  Zhang et al. 2605.28527).
- **Detecting failure and shift from the internals.** SAFE, VLA-Scope (shift type classified at 91%) and
  Mahato & Ren all do this. Detection is not repair.
- **Steering behaviour concepts without training.** Speed, direction, gripper and height can be steered
  (Häon et al.; Swann et al.; CTRL-STEER; DiMaS; Jacobs et al.).
- **Turning rollouts into fixes for background or layout shift.** Rollouts labelled success or failure can be
  turned into steering that fixes these shifts (RoboIRS, COAST, SteerAct). All three need outcome labels.
- **Feature dictionaries and locations.** SAEs exist at scale, SmolVLA included (Action Atlas). The
  action-conditioning layers have been located (Goodfire).
- **Camera shift from outside the model.** It can be largely undone without training if a GPU-sized 3D model
  is available (Homeward: pi0.5 from 76.5% to 95.1%; AnyCamVLA). It can also be undone with one demo and a
  4K-parameter learned affine on visual tokens (FTM).
- **Object-position shift.** It has been diagnosed as "encoded but unused" and partly fixed at inference
  (Block the Heads; Seeing Is Not Reaching).
- **Language grounding.** There is a training-free fix (IGAR) and a patching study (Wulff & Cangelosi).

### Partly solved

- **Where appearance and camera shift enter SmolVLA.** Bajaj, *Moved, Not Lost*†
  ([smolvla-appearance-shift](https://github.com/TusharBajaj07/smolvla-appearance-shift), no arXiv found)
  studied this on SmolVLA. Its camera shift is a 2D affine warp with no parallax, applied mostly to an SO-101
  checkpoint.
  - Drift is set at the vision encoder and passes through the frozen backbone unchanged.
  - 92-94% of the action change is carried by the image tokens' keys and values, read by the expert's
    cross-attention layers.
  - Camera shift acts mostly as an offset.
  - Restoring the image-token keys and values in closed loop rescues LIBERO-Object.
  - The paper says outright that it tested no remedy, and it did not test a real 3D camera orbit.
- **How a policy divides reliance between cameras.**
  - Waseda, Kurita & Echizen† ([2609.33707](https://arxiv.org/abs/2609.33707)) show that camera robustness
    on LIBERO-Plus can come from "view collapse" onto the wrist camera.
  - Suh, Han, Gholami & Jo† ([2609.39145](https://arxiv.org/abs/2609.39145), App. H.1, G.5) tried a
    training-free attention-logit bias per camera stream in pi0.5. Under scene blackout it recovered only 6.4%
    of the gain. Replacing the faulty camera's tokens with a mean embedding, switched on by a detector, did far
    better (9/150 to 102/150 under freezing).
- **Quantisation combined with shift.** The evidence is behavioural only:
  - LoopQ† ([2611.05093](https://arxiv.org/abs/2611.05093)) shows that quantisation losses hidden on LIBERO
    appear under LIBERO-Plus, with a per-category breakdown;
  - PIVOT-Q† ([2610.05745](https://arxiv.org/abs/2610.05745)) and Chen et al.†
    ([2611.30178](https://arxiv.org/abs/2611.30178)) report the same kind of effect.
  
  The mechanism has been shown only for ViTs: QuAR† ([2610.08358](https://arxiv.org/abs/2610.08358)) finds
  that per-channel code resolution is lost under shift, while saturation is rare.

### Open

1. **Repairing camera-viewpoint shift inside a reactive VLA, with no labels and no training.**
   - The nearest attempts are null or weak:
     - G-PSMR's mean-shift steering (62% to 65%);
     - SALT's ActMAD on SmolVLA (+0.6 points);
     - SHIELD† ([CS224R report](https://cs224r.stanford.edu/projects/pdfs/Tianhui%20Huang%20Jacob%20Lokheen%20Lee%20Daniel%20Contreras-Esquivel%20submission_416191313/main.pdf)).
       Its corrections inside SmolVLA's action expert do not rescue viewpoint shift, and it proposes injecting
       at the SigLIP output next.
   - WA-LQR covers only world action models.
2. **Failures that depend on the direction of the camera move.** No paper reports viewpoint results by orbit
   direction: LIBERO-Plus and Gerigk et al. vary only the size of the change. The vla-atlas camera runs show a
   one-sided drop and a specific new failure mode (Q1).
3. **A VLA-specific mechanism for quantisation combined with shift.** Nobody has localised activation-range
   mismatch by shift factor and token type in a VLA, or produced a bit-width map that accounts for shift
   (Q3).
4. **Reliability of the methods themselves.** Four warnings mean any claim needs controls:
   - patching artefacts on SmolVLA (Schmalz & Gupta);
   - probes that decode but do not steer (Bhardwaj et al.; DiMaS);
   - SAE seed instability (Archetypal SAE);
   - LLM tools that are invalid on non-autoregressive VLAs (Goyal).
5. **SmolVLA is no longer an empty niche.** It is studied by Grant et al., Gerigk et al., Schmalz & Gupta,
   DiMaS, Bajaj†, SHIELD†, Watanabe et al., SALT and Seeing Is Not Reaching. What is still unclaimed:
   - a real 3D camera orbit, analysed per direction;
   - methods that run on CPU;
   - the link from shift to quantisation.

A fact from the vla-atlas code that shapes all of this: the camera fine-tune
(`MatiiiBL/camera-robust-finetune`) trains only the action expert and the state projection, 97.5M of 604.9M
parameters, with `train_expert_only` set. On the same frame, every image and language activation in the VLM
is therefore identical between the stock and fine-tuned models. The fine-tune can only change how the expert
reads the scene. It cannot change what is perceived.

## 3. Three open research questions

**Selection.** Six candidate gaps went to refutation.

| candidate | refuting votes | outcome |
| --- | --- | --- |
| Why the SmolVLA camera drop is one-directional (encoding vs use) | 1 of 3 | survived; **reframed as Q1** |
| Closed-form, label-free internal correction for camera shift | 0 of 3 | survived; **Q2**, sharpened |
| Static W8A8 clipping under shift, and a mixed-precision fix | 1 of 3 | survived; **Q3**, sharpened |
| Agentview vs wrist reliance, plus an attention gain gated by a detector | 1 of 3 | survived; not chosen, folded into Q2 as baselines |
| The re-grasp loop as an ambiguous grasp-state representation | 3 of 3 | refuted |
| Diffing the camera fine-tune and transplanting it as an edit | 3 of 3 | refuted |

- **Why the camera-stream question is not one of the three.**
  - Suh et al.† already ran a training-free attention bias per camera stream in pi0.5. It lost clearly to
    mean-embedding replacement of the faulty camera.
  - Waseda et al.† already showed that camera robustness can come from collapsing onto the wrist view.
  - What remains is a per-layer map of each stream's contribution in SmolVLA, plus a knockout or replacement
    of the agentview tokens switched on by a detector. Both go into Q2 as baseline arms.
  - lerobot already honours a per-camera `{key}_padding_mask` in `prepare_images`, so knocking out the agentview
    tokens needs no new code.
- **Why the two refuted gaps fail.**
  - **The re-grasp loop.** It occurs just as often at the stock view (all 12 stock failures in camera1 and all
    19 in camera2), so it is not caused by the shift. During the loop the gripper is closed on nothing, so the
    grasp state is not ambiguous.
    - `n_action_steps` = 1 makes the policy resample every step, which
      [Bidirectional Decoding](https://arxiv.org/abs/2408.17355)† identifies as a cause of mode-switching
      jitter.
    - The same loop on SmolVLA-LIBERO was fixed by a one-number bias edit (42% to 64%) in
      [Weight-Space-Programming-VLA](https://github.com/Geeksongs/Weight-Space-Programming-VLA)†.
  - **The fine-tune diff.** Only the expert trains (see above), so diffing the VLM finds nothing by
    construction. A "transplanted" edit is then just a weight swap.

All three chosen questions were sharpened to answer the refuters. Their scores are revised from the candidate
scores where the refuters' arguments held.

---

### Q1. Why does orbiting SmolVLA's agentview one way make it put the bowl down past the plate?

**Question.** When the third-person camera orbits in the camera1 direction (+20° and +30°), most of the extra
failures in SmolVLA-LIBERO (LIBERO-Spatial task 0) are a new mode: **the bowl is lifted, then put down off
the plate**, past it on the +x side. The never-lifted re-grasp loop is about as common at every angle. Two
questions follow:

- Does the camera orbit cause this by lining the plate, the target bowl and the ramekin up along the camera's
  line of sight? If so, the plate's position has to be read from depth cues.
- Where in SmolVLA does the placement target go wrong? Is it in the image tokens, in the 32-layer VLM, or in
  how the action expert's cross-attention reads them?

**Evidence.** These come from the vla-atlas runs, re-analysed read-only on 2026-12-07 with a 4-5 cm lift
threshold.

| run | angle | successes | never lifted | lifted, not placed |
| --- | --- | --: | --: | --: |
| camera1 | 0° / +5° / +10° / +20° / +30° | 28 / 27 / 23 / 16 / 15 | 12 / 13 / 16 / 14 / 15 | 0 / 0 / 1 / 10 / 10 |
| camera2 | −30° / −20° / −10° / 0° | 24 / 27 / 27 / 21 | 11 / 11 / 13 / 19 | 5 / 2 / 0 / 0 |
| camera2 | +10° / +20° / +30° | 19 / 11 / 12 | 20 / 21 / 20 | 1 / 8 / 8 |

- **Most of the lost successes become this new mode.** About four-fifths of the successes lost at +20° and
  +30° became lift-then-misplace failures, in both independent seed sets.
- **The overshoot has a consistent direction.** In 35 of the 36 such failures at +20° and +30°, the bowl ends
  on the +x side of the plate centre, typically 2-9 cm out, usually with a +y offset as well. That is past
  the plate, away from the robot base at x = −0.66 m. At −30°, three of five land on the −x side.
- **The geometry is approximate.** It uses the recorded look-at point and the object poses. The angular
  spread of plate, target bowl and ramekin seen from the camera is:
  - 5.5° at stock;
  - 1.5° at +10°;
  - 3.5° at +20°, in reversed order;
  - 11° at −20°.
  
  So orbiting in the + direction lines the task-defining objects up along the viewing ray.
- **The bowl is not lost.** One refuter found that in every failure the gripper's first close is nearest the
  correct bowl.
- **Caveat.** The failure categories were defined after the runs, not before.

**Scores.**

| | score | why |
| --- | :-: | --- |
| Novelty | 3 | Bajaj† already has the SmolVLA toolkit: shared noise, KV patching, and probes with affine recalibration. Gerigk et al. already ran attention knockout under viewpoint change. New here: a real 3D orbit with parallax, a contrast by direction, a placement target, and a geometric hypothesis tested across tasks. No paper reports viewpoint failure by direction. |
| Impact | 3 | If alignment along the line of sight predicts failure across tasks, it gives a general, testable account of camera failures that depend on direction. It also suggests cheap mitigations: rules for camera placement, and a target for Q2. If it holds for only one layout, impact drops to 2. |
| Feasibility | 5 | The behavioural data already exist. The mechanism work is forward passes at about 0.5 s each, a few thousand in total, in daytime. The cross-task check is one night. |

**Closest prior work, and how this differs.**

- Bajaj, *Moved, Not Lost*†: a SmolVLA camera shift that is a 2D warp with no parallax, mainly on an SO-101
  checkpoint. It probes gripper opening and has no direction contrast. Q1 reuses its protocol but uses a 3D
  orbit, a placement target, and both directions.
- Gerigk et al. (2610.10912): SmolVLA viewpoint shortcuts, varying size only, with a fix that retrains.
- Block the Heads; Seeing Is Not Reaching: "encoded but unused" under object displacement, not camera motion.
- Grant et al. (Action Atlas): motor programs bound to absolute coordinates. One explanation for an overshoot
  is that the expert falls back on a memorised place location when the plate cue becomes ambiguous.
- [dnhacks26](https://github.com/mzhao1599/dnhacks26)† (hackathon, 10 episodes per arm): on SmolVLA
  LIBERO-Spatial, moving the camera barely hurt while a 6° tilt collapsed success. This points to how the
  scene is framed in the image, not the angle itself, which is consistent with the alignment hypothesis.

**Refuter objections, and how this version answers them.**

| objection | answer |
| --- | --- |
| The bowl is never lost, and its position is fixed by the BDDL (sd 1.5 cm), so a bowl-location probe has nothing to decode. | Dropped. The probe target becomes the bowl's displacement relative to the plate during transport, which changes every step, plus the release point. |
| The asymmetry is an artefact of one layout's geometry (impact 2). | Made into the hypothesis. Before any run, predict for each LIBERO-Spatial task the orbit angle at which its pick-place line lines up with the view, then test those angles. |
| Bajaj already ran shared-noise comparisons and KV patching. | Acknowledged. The method is reused, and the claimed contribution is the 3D, per-direction, placement-specific finding. |
| Patching artefacts on SmolVLA (Schmalz & Gupta); a ±5° control does not match a 40° image difference. | Use a no-failure control pair matched on embedding distance to stock, not on angle. Keep sites few: 4 token groups × the expert's 16 cross-attention layers. Permutation tests over states, Holm across sites. |
| States from stock trajectories are off-policy for +20°. | Patch on the policy's own +20° and +30° states. Re-render each from the 0° view in the same MuJoCo state. |
| The asymmetry rests on secondary tests (primary p = 0.117). | The lift-then-misplace mode recurs in two independent seed sets. A pre-registered classifier for it already exists (PREREG_EXTENSION E1, `scripts/failure_modes.py` on `MatiiiBL/qr-prereg`), so it can be confirmed prospectively. |
| A refuter said "SmolVLA uses 16 of 32 VLM layers". | Wrong for this checkpoint: `num_vlm_layers` = 0, so all 32 SmolVLM2 layers run, and the expert has 32 layers, 16 of them cross-attention. |

**First-month plan.** M4 Air, daytime work under `nice -n 15`, nights scheduled by Matías.

- **Week 1 (no policy compute).**
  - Classify camera1 and camera2 episodes with the existing `scripts/failure_modes.py`, and do the 30-minute
    blind video check that E1 asks for.
  - For the 36 misplaced episodes and the successes, extract the release step, the gripper height at release
    and the drift after release. This answers whether the error is in the aim or after the drop.
  - Compute for each of the 10 LIBERO-Spatial tasks the orbit angle at which its pick-object → place-target
    segment lines up with the agentview ray, and the predicted sign of the overshoot. Commit the predictions
    with a date before any new episode.
- **Week 2 (offline, a few thousand forward passes).**
  - Build shared hooks: connector output, the 32 VLM layers' image tokens pooled by agentview quadrant and by
    wrist view, the expert's per-layer K/V, and fixed flow-matching noise.
  - Check that patching nothing reproduces the run and patching everything gives the clean run.
  - Replay the +20° and +30° misplace episodes to the transport phase and re-render 0° frames in the same
    states.
  - Fit ridge probes, with episode-grouped CV, for plate-relative bowl displacement. Fit them at 0°, then test
    them at +20° and +30° with affine recalibration, which separates an offset from re-encoding.
  - Patch KV from 0° into +20° by token group × cross-attention layer, measuring the predicted release-point
    error.
- **Week 3 (one night).** Pre-register and run the cross-task test: 3 tasks × {0°, predicted bad angle, its
  mirror} × 20 initial states = 180 episodes, about 4.8 h at 96 s each.
- **Week 4 (part of a night).** Closed-loop oracle: restore the 0°-view agentview keys and values at every
  step at +30° on 20 states, about 40 episodes. The same oracle is Q2's ceiling.
- **Stop rule.** If the geometric prediction fails on the new tasks, report a single-layout effect, keep only
  the placement-mechanism analysis, and do not claim a general account.

---

### Q2. Can a closed-form, label-free correction of SmolVLA's image tokens undo the camera drop, and does it beat the cheap alternatives?

**Question.** Fit a correction from about 20-50 unlabelled frames at the new agentview pose, with no actions,
demos or success labels. Candidates are a mean shift, a per-channel affine, and a low-rank Gaussian
optimal-transport map. Apply it where Bajaj† located the drift: the agentview tokens at the connector output,
or their keys and values at the expert's cross-attention layers.

Does this recover the success lost at +20° and +30°, and does it beat each of these?

- G-PSMR-style mean-difference steering at one LM layer;
- knocking out the agentview tokens, or replacing them with their mean embedding;
- an FTM-style 4K-parameter affine trained on CPU from one demo.

**Scores.**

| | score | why |
| --- | :-: | --- |
| Novelty | 3 | The fitting methods exist: back-to-source shifting in [FOA](https://arxiv.org/abs/2404.01650)†, closed-form OT maps in [Linear-AcT](https://arxiv.org/abs/2410.23054)†, and CORAL-style whitening ([Sun et al.](https://arxiv.org/abs/1511.05547)†, cited by a refuter from memory). G-PSMR already tried a mean shift at one LM layer. New here: a label-free, gradient-free correction placed by causal localisation, under a real 3D viewpoint change in a reactive flow-matching VLA, tested head to head with FTM. Refuters put novelty at 2-3, and it would be 2 if SHIELD's team publishes first. |
| Impact | 3 | Homeward already recovers most of the camera loss with a GPU-sized model. The niche is calibration in seconds with no extra model, which suits edge hardware. A clean negative result, together with G-PSMR's, would settle whether matching moments can work under viewpoint shift. |
| Feasibility | 4 | Fitting and offline screening take minutes to hours on the M4. Closed-loop confirmation needs one or two nights, which compete with the quantisation queue. |

**Closest prior work, and how this differs.**

- **FTM/FLA (2512.02902).** Uses a gradient-trained affine with one demo per task on pi0.5 and has no
  unsupervised baseline. Q2 is the closed-form, label-free version, with FTM itself as the comparison.
- **G-PSMR (Entropy 28:975).** Tried mean-difference steering at layer 16 of OpenVLA-OFT, which is null. Q2
  moves the site to where the drift starts and adds per-position and covariance maps.
- **Bajaj†.** Located the drift and tested no remedy. Q2 tests the remedy that work implies.
- **SHIELD†.** Its corrections inside the action expert failed for viewpoint, and it proposes the SigLIP
  output as the next site. Q2 tests that site, which carries a risk of being scooped.
- **WA-LQR.** Works on world action models and needs a learned controller.
- **RoboIRS, COAST.** Need outcome labels.
- **[DART](https://arxiv.org/abs/2607.00666)†, VLA-ZO.** Need target-view demos.
- **Suh et al.†** The mean-embedding replacement baseline comes from it.

**Refuter objections, and how this version answers them.**

| objection | answer |
| --- | --- |
| "No training-free activation steering for viewpoint on LIBERO" is false: G-PSMR has one. | Corrected. G-PSMR's mean difference is run as a baseline arm. |
| Bajaj already localised the drift, so "which layer" is mostly answered. | The layer sweep is dropped as the headline. Only two sites are tested, the connector output and the image-token K/V. Checking Bajaj's 2D result on a real 3D orbit is a side result. |
| A real viewpoint change moves content between patches, so per-channel moment matching may barely change what matters. | Measure the ceiling first: the oracle that restores the 0°-view image tokens. Fit both pooled maps and maps per token position. If the oracle cannot recover most of the error, no feature-level correction can, so stop. |
| The drop is one-sided and may come from image content (see Q1). | Q1's oracle tells whether restoring the tokens fixes the misplacement. The correction is fitted per camera pose as a calibration step, so it needs no off-view detector that would fire at harmless negative angles. |
| With 40 episodes per arm, only near-full recovery is detectable. | Screen offline with fixed noise. Take only the best arm to closed loop, against no correction, pooled over +20° and +30°: 80 paired episodes per arm. |
| DiMaS put its transport map in the action expert, not the VLM. | Acknowledged. That paper steers behaviour style. For viewpoint, SHIELD's negative result in the expert is the relevant evidence. |

**First-month plan.**

- **Week 1.** Reuse Q1's hooks and paired frames. Offline, measure two oracle ceilings at +20° and +30° by the
  error in predicted actions and release point:
  - restoring 0° agentview tokens at the connector;
  - restoring them at all of the expert's cross-attention K/V.
  
  Also make the per-layer map of agentview against wrist contribution, from the surviving camera-stream gap.
- **Week 2.** Fit from unlabelled +20° and +30° frames of states 0-19, unpaired, so the frames come from
  different states than the 0° frames:
  - three maps: mean shift, per-channel affine, and low-rank Gaussian OT at rank 32-64;
  - two variants of each: pooled, and per token position over 64 agentview tokens;
  - two sites: connector and K/V.
  
  Then screen against these baselines:
  - G-PSMR mean difference at one LM layer;
  - agentview mean-embedding replacement;
  - agentview knockout through `padding_mask`;
  - an FTM-style affine trained on CPU for a few hundred steps on one demo the fine-tune pipeline has already
    re-rendered.
  
  Also check do-no-harm offline at 0° and −20°.
- **Week 3.** Write a pre-registration: one arm, primary test, held-out initial states 20-39 × 2 seeds at
  +20° and +30°, plus 40 episodes at 0°. That is about 200 episodes, about 5.3 h, one night. If the +30°
  cells use the camera fine-tune evaluation's seeds (initial states 20-39, seed base 20000), that run's
  stock-checkpoint arm becomes a free reference at +30°. The primary comparison stays inside this run.
- **Week 4.** Run when a night is free. If the result is positive, test transfer offline to +10°, +25° and
  lighting ×1.6.
- **Stop rule.** If the oracle recovers less than half of the action error, or fails in closed loop, write up
  the negative result with G-PSMR and stop.

---

### Q3. Under static, stock-calibrated activation scales, which SmolVLA layer inputs lose code resolution under lighting or camera shift, and does a shift-aware bit-width map remove the extra loss?

**Question.** This uses the static-scale arms the quantisation study has already drafted:

- `w8a8s`: int8 with static per-tensor input scales calibrated on stock scenes (PREREG_EXTENSION E3(b));
- `fx8`: saturating fixed point (E2).

It asks four things:

- Which linear-layer inputs saturate, or lose effective bits, under lighting ×0.15 and ×1.6 and camera +20°
  and +30°, by channel, token type and denoising step?
- Are they the inputs with no normalisation in front? These are the MLP down-projections, the attention output
  projections and the connector, as QuAR's ViT results and the extension's own reasoning predict.
- Does keeping only those layers or channels at 16 bits, or a QuAR-style single-pass recalibration, bring
  action error back to stock level?
- Can the result be delivered as a bit-width and fixed-point format map for an HLS implementation on an FPGA?

**Scores.**

| | score | why |
| --- | :-: | --- |
| Novelty | 3 | QuAR† showed the mechanism for ViTs on ImageNet-C. QVLA† ([2602.03782](https://arxiv.org/abs/2602.03782)) allocates per-channel bit widths for VLAs, but only in distribution. LoopQ† and PIVOT-Q† are behavioural. No work localises range mismatch by shift factor and token type in any VLA, or gives a shift-aware map. One refuter argued for 2. |
| Impact | 3 | Directly useful for fixed-point deployment on FPGA (the JdeRobot internship). It links the quantisation study to the interpretability work. A null result still gives a design rule: a stock calibration suffices for these shifts at 8 bits. |
| Feasibility | 5 | The fake-quant harness enumerates every quantised layer input, and the analysis is offline forward passes. Closed-loop tests go through E2 or E3 nights only if Matías adopts them. |

**Closest prior work, and how this differs.**

- **QuAR† (2610.08358).** The ViT mechanism, in which code resolution is lost while saturation stays at or
  below 0.1%. Q3 applies the same metric to a VLA, per shift factor and token type.
- **LoopQ† (2611.05093).** Reports per-category LIBERO-Plus losses with no mechanism.
- **PIVOT-Q† (2610.05745).** Quantised OpenVLA-OFT loses lighting robustness; the fix is LoRA training.
- **Chen et al.† (2611.30178).** On-policy calibration, used here as a competing repair.
- **QVLA†.** Per-channel bits from action sensitivity, in distribution only.
- **[Bysani, RoboPAD 2026](https://neurips.cc/virtual/2026/162893)†.** In SmolVLA, 8-bit quantisation
  perturbs the action expert about 100 times more than the text stream, with no shift tested.
- **[LLM.int8()](https://arxiv.org/abs/2208.07339)†, [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html)†.** Treat outlier channels in LLMs.
- **Beyond the Sink, App. G.** SmolVLA has no BOS sink token, so the state token takes that role.

**Refuter objections, and how this version answers them.**

| objection | answer |
| --- | --- |
| The study's `w8a8` uses dynamic per-token absmax scales, so nothing clips by construction, and there is no calibration. | Right, so the question is posed only for the static arms (`w8a8s`, `fx8`), with dynamic `w8a8` as the control (checked in the `atlas/quantize.py` docstring on `MatiiiBL/qr-quantize`). |
| PREREG §14 rules out claims about static scales from the frozen study, and per-level outcomes must stay blind. | Nothing here reads study outcomes. All recordings use the unquantised policy on layouts outside the study: the calibration layouts 40-49, and the extension's pilot layouts 40-41 with seed base 50000. Any closed-loop test goes through E3(b) if adopted, or runs on fresh blocks as exploratory. |
| In ViTs, resolution loss, not clipping, is the mechanism (QuAR). | Measure both: saturation fraction, and effective bits per channel (log2 of the used range over the step). |
| At ×1.6 the pixels are already saturated, and LayerNorm/RMSNorm remove global scale. | Analyse inputs with no norm in front separately. This is the extension's own reasoning. |
| The repair is not new (QVLA, LLM.int8(), SmoothQuant, QuAR). | Claimed as a shift-aware map plus an evaluation, with QuAR-style recalibration and shift-augmented calibration as competitors. |
| Activation ranges drift across denoising steps (CHASE-VLA†, [2610.02666](https://arxiv.org/abs/2610.02666)). | Split all statistics by flow-matching step, so step drift is not mistaken for shift. |
| A null result is plausible: LoopQ found generic 8-bit safe under shift. | The extension's 10% range rule and QuAR's half-bit rule together act as a stop rule before any night is spent. |

**First-month plan.**

- **By Wed 2026-12-09 07:30 (Matías's decision only).** PREREG_EXTENSION is PROPOSED, and its approval
  deadline is the floor-stop count. It already specifies a tiny daytime pilot that is exactly step 1 here:
  - per-layer input maxima on layouts 40-41;
  - lighting ×1.0, ×0.15 and ×1.6, and camera +30°;
  - the first 50 steps.
  
  Running it, or not, is for him to decide, since it bears on whether E3(b) is adopted.
- **Week 1.** Extend the recording to per-channel absmax and the 99.9th percentile, split by token type
  (agentview, wrist, language, state, expert action tokens) and by denoising step, on layouts 40-49 at stock
  and under each shift.
- **Week 2.** Compute the `w8a8s` per-tensor scales and the `fx8` Q*m*.*n* formats from the stock
  recordings. For every input, measure saturation fraction and effective bits under each shift. Run an offline
  fixed-noise comparison of action error against bf16 for `w8a8`, `w8a8s` and `fx8`, at stock and under
  shift.
- **Week 3.** Build the repair map: greedily promote layers or channels to 16 bits, or to dynamic scales, until
  the action error under shift matches the stock level. Compare against QuAR-style recalibration. Export a
  per-layer table of `ap_fixed` widths with the extra bit cost. This is the artefact for the FPGA work.
- **Week 4.** Run closed loop only through adopted E2/E3 nights (from Dec 14). Otherwise use one exploratory
  night on fresh blocks: `w8a8s` against `w8a8s` plus the map, at the worst shift factor.
- **Stop rule.** If no input leaves the stock range by more than 10% and no channel loses half a bit, record
  the null as a design rule and stop.

**Ordering.** Q1 comes first: it is the cheapest, and its hooks and oracle feed Q2. Q3 shares the hook code and
can run in daytime alongside them. Nights through about Dec 13 are already committed to the camera fine-tune
and the frozen quantisation queue, so closed-loop work for Q1 and Q2 starts in the second half of December.

## 4. Competing groups to watch

| group | key people | why watch | links |
| --- | --- | --- | --- |
| Tushar Bajaj (IIT Bombay) | Tushar Bajaj | Closest to Q1 and Q2: SmolVLA appearance and camera shift localised to image-token K/V, with the remedy explicitly untested. Most likely to publish the fix. | [smolvla-appearance-shift](https://github.com/TusharBajaj07/smolvla-appearance-shift)† |
| SHIELD team (Stanford CS224R) | Daniel Contreras-Esquivel, Tianhui Huang, Jacob Lokheen Lee | Frozen SmolVLA on LIBERO under viewpoint shift. Corrections in the action expert failed, and they name SigLIP-output injection as the next step. A direct scoop risk for Q2. | [report PDF](https://cs224r.stanford.edu/projects/pdfs/Tianhui%20Huang%20Jacob%20Lokheen%20Lee%20Daniel%20Contreras-Esquivel%20submission_416191313/main.pdf)† |
| CWRU AISM | Peng Wang, Bryce Grant | Action Atlas: 520+ SAEs, SmolVLA included, with a public explorer. The likely default toolkit and comparison point. | [action-atlas](https://github.com/CWRU-AISM/action-atlas), [project page](https://cwru-aism.github.io/vla-interp-page) |
| Stanford MSL / ARM lab / Pavone group | Mac Schwager, Monroe Kennedy III, Marco Pavone, Aiden Swann, Hugo Buurmeijer | SAEs on pi0.5, observers and controllers, SteerAct. The most productive steering line. | [drvla](https://github.com/swannaiden/drvla), [2603.05487](https://arxiv.org/abs/2603.05487) |
| Goodfire AI (with Stanford, Harvard, UCSB) | authors include Mozes Jacobs, Aiden Swann, Atticus Geiger, Thomas Fel, Matthew Kowal | Causal localisation of the action-conditioning layers and VLA concept geometry. Strong tooling. | [robotics_causal_analysis](https://github.com/goodfire-ai/robotics_causal_analysis), [vla-geometry](https://github.com/goodfire-ai/vla-geometry) |
| Toronto / Vector | Igor Gilitschenski, Florian Shkurti | Viewpoint shortcuts in SmolVLA and pi0 with attention knockout (Gerigk et al.), and SAFE failure detection. | [2610.10912](https://arxiv.org/abs/2610.10912), [vla-safe.github.io](https://vla-safe.github.io/) |
| ISIR Sorbonne / valeo.ai | Matthieu Cord, Jayneel Parekh, Pegah Khayatan | DiMaS: public OT steering code for SmolVLA. One step from a camera-shift experiment. | [dimas](https://github.com/pegah-kh/dimas) |
| Berkeley (Tomlin) / Physical AI Safety Institute | Claire Tomlin, Bear Häon | First steering framework for VLAs (CoRL 2025). | [mechanistic-steering-vlas](https://github.com/Physical-AI-Safety-Institute/mechanistic-steering-vlas) |
| ANU (Jing Zhang), with CSIRO and GE Research | Jing Zhang, Qing Zhang | Pathway ablation on SmolVLA and others, with a training-free fix for position shift. | [psg](https://github.com/QZhang2111/psg) |
| Georgia Tech Trustworthy Robotics | Glen Chou | Steering by LQR control against camera perturbation, on world action models. A move to reactive VLAs would overlap Q2. | [steering_robustness_WAMs](https://github.com/trustworthyrobotics/steering_robustness_WAMs) |
| UNIST | Taesik Gong | Test-time adaptation on SmolVLA (SALT) and zeroth-order camera adaptation (VLA-ZO). The black-box competitor for SmolVLA under shift. | [2610.07946](https://arxiv.org/abs/2610.07946), [2610.06271](https://arxiv.org/abs/2610.06271) |
| Sun Yat-sen University | Liang Lin, Guangrun Wang | FTM: the 4K-parameter viewpoint fix that Q2 must beat. | [2512.02902](https://arxiv.org/abs/2512.02902) |
| Camera fixes from outside the model | Young Min Kim (SNU); the Homeward team (CASIA and others) | They set the success-rate ceiling for camera shift. | [AnyCamVLA](https://heo0224.github.io/AnyCamVLA/), [Homeward](https://arxiv.org/abs/2611.24455) |
| VLA quantisation under shift | Bukhari, Almgren, Ali-Eldin (LoopQ); Cha, Kwon, Lee (QuAR) | Behavioural evidence for quantisation combined with shift (LoopQ), and the ViT mechanism Q3 tests in a VLA (QuAR). | [2611.05093](https://arxiv.org/abs/2611.05093)†, [2610.08358](https://arxiv.org/abs/2610.08358)† |
| Columbia (local) | Peize Ding | Probes of viewing direction in frozen encoders, SigLIP included. A possible collaborator, and on the same campus. | [2611.19642](https://arxiv.org/abs/2611.19642) |
