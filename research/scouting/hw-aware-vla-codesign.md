# Scouting: hardware-aware VLAs and VLA/chip co-design

Written 2026-12-07. Topic: quantisation, pruning, sparsity, token pruning, action chunking, early exit and
distillation of vision-language-action (VLA) policies; edge, embedded, FPGA, NPU and accelerator deployment;
and how compression interacts with robustness. It is written for this repo (LIBERO on Apple silicon, the
`smolvla_libero` checkpoint, the camera and lighting sweeps, the camera-robust fine-tune and the frozen
quantisation pre-registration on branch `MatiiiBL/qr-prereg`), with the FPGA-Robotics internship at JdeRobot in
mind. No experiment was run for this report.

**Summary.**

- The general claim "quantised VLAs that look lossless on LIBERO lose more under shift" is already published
  for 2B–7B models on GPUs and Jetson (LoopQ, PIVOT-Q, Quantizing in the Loop, QCRL). The frozen study's H1
  extends it to a sub-1B flow-matching model, with fake quantisation on Apple silicon and a layout-clustered
  paired design. It does not establish a new phenomenon.
- SmolVLA has already been run on an FPGA (int16 on a Kria KR260, a hobby repo with no success rates), on AMD
  NPUs (Cornell, FCCM 2026; FastFlowLM) and through real integer kernels (vla.cpp with FoldQuant W8A8, on CUDA).
  "First SmolVLA on an FPGA" is no longer available as a claim. "First measured closed-loop success and shift
  robustness for FPGA-style SmolVLA arithmetic" still is.
- The three questions proposed in section 3 are:
  - RQ1: bit width × chunk execution horizon × camera shift.
  - RQ2: FPGA-style approximations of the non-matmul operators, in closed loop and under shift.
  - RQ3: which component the shift fragility lives in, and the precision of an FPGA-resident action expert.

  All three run on the existing pipeline. RQ1 makes episodes cheaper, not dearer.

Conventions:

- "Verified" means the entry's title, authors and link were checked against the arXiv abstract page, venue
  page, PDF or repository (section 5).
- Every number is the paper's own. None was reproduced here.
- **N / I / F** are novelty, impact and feasibility, each scored 1–5. Feasibility means feasibility on a Mac with
  no CUDA.

---

## 1. Annotated list: the 40 most relevant works

There are 67 verified works. These 40 were chosen for relevance to this repo; the other 27 are listed in
Appendix A. Works checked only during the gap analysis are marked [gap check] where they are cited in sections
2–4.

**Read first:**

- LoopQ (#9)
- PIVOT-Q (#11)
- Quantizing in the Loop (#10)
- vla.cpp (#32)
- EdgeDAE (#26)
- Cornell's SmolVLA-on-XDNA (#27)
- Geens et al. (#28)

### 1.1 Quantisation methods for VLAs

1. **QuantVLA: Scale-Calibrated Post-Training Quantization for Vision-Language-Action Models**: Jingxuan Zhang, …, Mi Zhang. CVPR 2026. [arXiv 2602.20309](https://arxiv.org/abs/2602.20309).
   - Training-free post-training quantisation (PTQ) that claims to be the first to quantise a DiT action head.
   - Mainly W4A8 on pi0.5 and GR00T N1.5, with the attention projections kept in float.
   - No distribution-shift test. Code: AIoT-MLSys-Lab/QuantVLA.
2. **HoloQ-VLA: Uniform W4A4 Quantization of Vision-Language-Action Models**: Xinyu Wang, …, Peng Lu. arXiv 2026; v1 and v2 were titled "Omega-QVLA". [arXiv 2605.28803](https://arxiv.org/abs/2605.28803).
   - W4A4 on the backbone and the whole diffusion head, using a rotation plus Hadamard transform and per-denoising-step scales.
   - LIBERO: pi0.5 98.0% and GR00T-N1.5 87.8%, against FP16 at 97.1% and 87.0%.
3. **CHASE-VLA: Post-Training Quantization Framework for Vision-Language-Action Models with Chunk-Aware Scale Estimation**: Jin Hyun, Jung Gyu Min, Gyuhyun Jung, Youngjoo Lee. ACCV 2026. [arXiv 2610.02666](https://arxiv.org/abs/2610.02666).
   - W4A4 on the action expert. Activation scales are predicted from the previous chunk and the denoising-step group.
   - pi0.5 reaches 97.3% on LIBERO, and memory traffic falls by about 71%.
   - It is the only work found that ties quantisation to chunking (the scout's reading, not the paper's claim).
4. **FoldQuantVLA: Native Low-Bit Quantization of Vision-Language-Action Models via Consistent Folding**: Hung T. Ho, …, An T. Le. arXiv Sep 2026. [arXiv 2609.24433](https://arxiv.org/abs/2609.24433).
   - Real W4A4 TensorRT kernels run 1.20–1.33× faster than FP TensorRT on a Jetson AGX Orin.
   - Keeping the attention-output and FFN-down projections at W8A8 raises real-robot GR00T N1.7 from 80% to 92.5%.
   - Its repo's SmolVLA W8A8 issue was closed as completed on 2026-12-06 [gap check, section 2].
5. **ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models**: Arash Akbari, …, Yanzhi Wang. arXiv, v4 Nov 2026. [arXiv 2605.24011](https://arxiv.org/abs/2605.24011).
   - Mixed-precision, weight-only quantisation, with about 95% success at 3 bits per weight or fewer (OpenVLA-OFT, pi0.5).
   - Ships a native C/C++ runtime (OmniModel.cpp). Its latency table includes a MacBook Pro M4 Pro, measured on OpenVLA.
6. **QVLA: Not All Channels Are Equal in Vision-Language-Action Model's Quantization**: Yuhao Xu, …, Zhipeng Zhang. ICLR 2026. [arXiv 2602.03782](https://arxiv.org/abs/2602.03782).
   - Bit widths are allocated per channel from {0, 2, 4, 8, 16}. OpenVLA-OFT keeps 98.9% of its performance at 29.2% of the VRAM.
   - LoopQ (#9) reports that plain AWQ matches it.
7. **BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation**: Hongyu Wang, Chuyan Xiong, Ruiping Wang, Xilin Chen. arXiv, v2 Mar 2026, "work in progress". [arXiv 2506.07530](https://arxiv.org/abs/2506.07530).
   - A native ternary W1.58A8 VLA, trained with quantise-then-distill. It matches OpenVLA-OFT on LIBERO with 11× less memory.
   - vla.cpp (#32) runs it on an 8 GB Orin Nano.
8. **Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control** (SQIL): Seongmin Park, …, Jungwook Choi. arXiv May 2025. [arXiv 2505.15304](https://arxiv.org/abs/2505.15304).
   - Quantisation-aware training (QAT) that weights mission-critical states more heavily.
   - INT4 weight-only OpenVLA and pi0 run 2.5× faster on a Jetson. Its shift test is a small lighting check only.

### 1.2 Quantisation × robustness and closed-loop evaluation

9. **LoopQ: Fair, Closed-Loop Evaluation of Quantized Vision-Language-Action Models**: Syed Umer Bukhari, Magnus Almgren, Ahmed Ali-Eldin. arXiv Nov 2026. [arXiv 2611.05093](https://arxiv.org/abs/2611.05093).
   - **The closest competitor to the frozen study.** It covers more than 180k episodes on pi0.5, GR00T N1.5, UniVLA and OpenVLA-OFT, using LIBERO and LIBERO-plus.
   - Configurations that lose nothing on LIBERO lose 1.5–4.3 points under perturbation, and plain RTN, AWQ and GPTQ match the VLA-specific methods.
   - The same F16 file loses 3.7 points when run on another inference engine.
   - It runs on H100, L4 and Jetson AGX Thor, with no CPU.
   - Stated limitation: it cannot isolate the effect of activation quantisation. Code is promised on acceptance.
10. **Quantizing in the Loop: Drift-Aware Ultra-Low-Bit Vision-Language-Action Models**: Yanlong Chen, …, Yawei Li. arXiv Nov 2026, under review. [arXiv 2611.30178](https://arxiv.org/abs/2611.30178).
    - Its method is also named LoopQ, so cite both papers by title.
    - Calibrates on the policy's own rollouts. GR00T N1.7 at 2 bits scores 60.4% on LIBERO-Plus against 61.8% at full precision.
    - Table S1 shows that adding shifted frames to calibration gains +3.4 points on camera.
11. **Think Before You Distill: Generalization Recovery in Quantized VLAs via Selective Policy Distillation** (PIVOT-Q): Shen Ruan, …, Xin Zheng. arXiv, v3 Nov 2026. [arXiv 2610.05745](https://arxiv.org/abs/2610.05745).
    - Quantised GR00T, pi0.5 and OpenVLA-OFT keep their in-distribution scores but drop on all seven LIBERO-Plus axes.
      - OpenVLA-OFT with QVLA: lighting 79.6 → 45.4.
      - GR00T with QuantVLA: camera 73.3 → 62.5.
    - Selective distillation recovers this with about 20% of the distillation budget.
12. **VLAQuantBench: Closed-Loop Evaluation of Post-Training Quantization for Vision-Language-Action Models**: Jiuyi Xu, …, Yangming Shi. arXiv Sep 2026. [arXiv 2609.25376](https://arxiv.org/abs/2609.25376).
    - 409 runs and about 94.6k episodes.
    - Uncalibrated W4A4 RTN on pi0.5's head is non-monotone (7.0% → 70.5% as the quantised scope widens), and a two-episode calibration fixes it.
    - Layer sensitivity depends on the recipe. No shift test and no CPU.
13. **Rank-Preserving, Threshold-Breaking: Post-Training Silently Decalibrates Inherited Safety Monitors in VLA Policies**: Aahlad Bysani. NeurIPS 2026 RoboPAD workshop poster. [NeurIPS page](https://neurips.cc/virtual/2026/162893).
    - Simulated 4-bit SmolVLA on LIBERO-Spatial. The failure detector's AUC holds (0.766 → 0.765), but its inherited threshold's coverage falls from 0.77 to 0.41 against a 0.90 target.
    - 8-bit quantisation disturbs the action expert about 100× more than the text stream. In-distribution only.
14. **Recti-Q: Feature-Space Rectification for Out-of-Distribution-Robust Quantized Perception in Edge Robotics**: Hamidreza Yaghoubi Araghi, Parastoo Pilevar, Ming C. Lin. IROS 2026. [arXiv 2607.18540](https://arxiv.org/abs/2607.18540).
    - Names the "Quantization-Induced Robustness Gap": 4-bit PTQ is near-lossless in-distribution but loses on ImageNet-C and PACS.
    - A tiny LoRA head (6 KB or more) closes much of the gap. Perception only, but the fix could be ported to an action head.
15. **Bit-Flip Attacks on Vision-Language-Action Models: Action-Decoding Architecture Shapes the Vulnerability**: Yudong Gao, …, Honglong Chen. arXiv Aug 2026. [arXiv 2608.15475](https://arxiv.org/abs/2608.15475).
    - A few chosen flips in INT8 weights drive success to 0%.
    - Flow-matching heads need about 100–300 flips, against 1–5 for regression or token heads.
    - Relevant to faults such as single-event upsets (SEUs) in integer and FPGA deployment.

### 1.3 Pruning, token pruning, caching and early exit

16. **SPAR: Structural Pruning and Action Recovery for Vision-Language-Action Models**: Shenli Zheng, Zhou Fang, Yuan Du, Yijiang Liu, Li Du. arXiv Oct 2026. [arXiv 2610.26487](https://arxiv.org/abs/2610.26487).
    - Width-prunes about 96% of pi0.5's language backbone and recovers with RL, for 1.98× on an Orin.
    - LIBERO-Plus: 78.20 against 84.45. Before RL, at 90/10, camera falls 71.0 → 60.6, robot initial state 74.8 → 54.7 and language 85.8 → 68.8.
17. **When and What to Prune? Stage-Aware Visual Token Pruning for Efficient VLA** (SAPrune): Tianjun Shi, Haotian Xiong, Ziyu Gong, Qi Lu, Li Li. NeurIPS 2026. [arXiv 2610.05273](https://arxiv.org/abs/2610.05273).
    - Prunes 87.5% of visual tokens for up to 1.72×.
    - On LIBERO-Plus with pi0.5 the camera axis barely moves (74.5 against 75.7).
18. **SQAP-VLA: A Synergistic Quantization-Aware Pruning Framework for High-Performance Vision-Language-Action Models**: Hengyu Fang, Yijiang Liu, Yuan Du, Li Du, Huanrui Yang. arXiv 2025. [arXiv 2509.09090](https://arxiv.org/abs/2509.09090).
    - Quantisation distorts the attention statistics that token pruning relies on.
    - Co-designing the two gives 1.93× on CogACT at W4A4 (the numbers in the paper's body were not checked).
19. **Don't Run with Scissors: Pruning Breaks VLA Models but They Can Be Recovered**: Jason Jabbour, …, Vijay Janapa Reddi, Shayegan Omidshafiei. arXiv 2025. [arXiv 2510.08464](https://arxiv.org/abs/2510.08464).
    - Weight pruning sharply cuts success and raises safety violations.
    - GLUESTICK, a training-free interpolation between the dense and pruned weights, recovers both.
20. **Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models** (PCP): Jintao Cheng, …, Wei Zhang. AAAI 2027, posted 2026-12-03. [arXiv 2612.06518](https://arxiv.org/abs/2612.06518).
    - Token pruning by saliency or text-image alignment is brittle under observation noise.
    - Scoring tokens by action-conditioned covariance stays near-lossless at 70% pruning. It tests noise only, with no camera or lighting shift.
21. **DeeR-VLA: Dynamic Inference of Multimodal Large Language Models for Efficient Robot Execution**: Yang Yue, …, Gao Huang. NeurIPS 2024. [arXiv 2411.02359](https://arxiv.org/abs/2411.02359).
    - The first dynamic early-exit VLA, cutting language-model compute 5.2–6.5× on CALVIN.
    - Its exit thresholds are calibrated in-distribution only.
22. **Decoupled Early Exits for Task-Dependent Compute Allocation in Flow-Matching VLAs**: Riccardo Andrea Izzo, …, Alessandro Suglia. arXiv Sep 2026. [arXiv 2609.29382](https://arxiv.org/abs/2609.29382).
    - Early exits in both the VLM and the action expert of **SmolVLA** and pi0.5: −79.2% latency on LIBERO and Meta-World.
    - No shift evaluation.
23. **The Gate, Not the Cache: Gate Provenance Bounds the Closed-Loop Reliability of Training-Free VLA Token Skipping**: Qi Luo, …, Yun Chen. arXiv Aug 2026. [arXiv 2608.00391](https://arxiv.org/abs/2608.00391).
    - When the skip gate is computed by the accelerated model itself, success collapses: 0.68 with reuse and 0.31 with deletion, against 1.00 dense (LIBERO-Object, 0.9 skip).
    - A dense refresh once per chunk restores 0.98.
24. **VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching**: Siyu Xu, …, Chang Xu. NeurIPS 2025. [arXiv 2502.02175](https://arxiv.org/abs/2502.02175).
    - Reuses KV for static visual tokens, for up to 1.7×.
    - Implicitly assumes a slowly changing camera view.

### 1.4 Action chunking and latency

25. **Real-Time Execution of Action Chunking Flow Policies** (RTC): Kevin Black, Manuel Y. Galliker, Sergey Levine. NeurIPS 2025. [arXiv 2506.07339](https://arxiv.org/abs/2506.07339).
    - Inpaints the next chunk while the current one executes, with no retraining.
    - This is the mechanism by which a slow CPU or FPGA policy can still act smoothly.

### 1.5 Hardware co-design: FPGA, NPU, ASIC

26. **EdgeDAE: Acceleration of Diffusion Action Experts for Real-Time Physical AI with Tiny VLAs on Edge FPGA-GPU Systems**: Zhiheng Chen, Ye Qiao, Mohammad Abdullah Al Faruque, Sitao Huang. ASP-DAC 2027. [arXiv 2610.00311](https://arxiv.org/abs/2610.00311).
    - The vision transformer runs on the GPU and the diffusion action expert on the FPGA, with weights on chip in fixed point and a hardware RNG.
    - Octo-Small latency falls 52.5%, at about 17× the energy efficiency of an RTX 4090.
    - **The precedent for putting the expert on an FPGA.**
27. **Reconfigurable Computing Challenge: Deploying SmolVLA Model on an AMD XDNA NPU**: Xiaoyu Liang, Elaine Cao, Chun-Ning Kao, David Lin, Jiajie Li, Zhiru Zhang. FCCM 2026 Reconfigurable Computing Challenge, second place. [PDF](https://www.csl.cornell.edu/~zhiruz/pdfs/vla2npu-fccm2026.pdf).
    - SmolVLA on XDNA1 through the Allo DSL, with polynomial approximations of GeLU, SiLU and sin/cos.
    - End-to-end time falls from 654 s to 5 s, against a 0.26 s CPU baseline. The flow head falls back to the CPU.
    - Correctness is checked only by kernel tolerance (L-inf 1e-3) and one PushT run.
28. **Hardware Acceleration of Vision-Language-Action Models with Weight Precision Rising over the Flow Steps**: Robin Geens, Simon Haepers, Jonas Crols, Chao Fang, Marian Verhelst (KU Leuven MICAS). arXiv Nov 2026. [arXiv 2611.24234](https://arxiv.org/abs/2611.24234).
    - Weight precision rises from 2 to 4 bits over the flow steps, entropy-coded, on a 7 nm design that was synthesised but not fabricated.
    - The GR00T N1.6 head runs 1.7× faster than NVFP4 on a Jetson Thor at 9.1× less energy.
    - The schedule keeps success on 5 of 8 sim suites.
29. **Deltoris: Enabling Real-time VLA Inference in Embodied AI via Bit-level Sparsity and Speculative Inference**: Zheng Liu, …, Yiming Gan, Yu Feng. arXiv cs.AR, Aug 2026. [arXiv 2608.04428](https://arxiv.org/abs/2608.04428).
    - Computes only the bit-level deltas between consecutive inputs, adds speculative inference, and runs on a bit-serial systolic array.
    - Up to 34.2× faster than mobile GPUs.
30. **DaDu-Corki: Algorithm-Architecture Co-Design for Embodied AI-powered Robotic Manipulation**, earlier titled "Corki": Yiyang Huang, …, Yiming Gan. ISCA 2025. [arXiv 2407.04292](https://arxiv.org/abs/2407.04292).
    - Predicting trajectories cuts language-model inferences 5.1×. A trajectory-to-torque accelerator gives up to 5.9× overall.
    - The canonical case of co-design through chunking.
31. **Learning Quantized Continuous Controllers for Integer Hardware**: Fabian Kresse, Christoph H. Lampert. arXiv, v4 Jun 2026. [arXiv 2511.07046](https://arxiv.org/abs/2511.07046).
    - RL policies with 2–3-bit QAT on an Artix-7 FPGA, at microsecond latency and microjoules per action.
    - They are *more* robust to input noise than FP32. State inputs only.

### 1.6 Runtimes, CPU deployment and characterisation

32. **vla.cpp: A Unified Inference Runtime for Vision-Language-Action Models**: Khanh D. Nguyen, …, An T. Le (VinRobotics). arXiv Jun 2026. [arXiv 2606.08094](https://arxiv.org/abs/2606.08094).
    - A C++/ggml runtime for 11 or more VLAs, SmolVLA included.
    - Backends in the paper: CPU, Metal, CUDA, SYCL and OpenVINO. The GitHub repo adds ROCm, Hexagon, FoldQuant GGUF files and macOS arm64 builds.
    - **The precision of SmolVLA's positional-index preprocessing alone moves LIBERO-Object task 0 from 2/10 to 9/10.**
33. **vla.simd: Efficient CPU Inference for Language-Conditioned Manipulation**: Khanh D. Nguyen, Hoang M. Truong, An T. Le. arXiv Sep 2026. [arXiv 2609.24274](https://arxiv.org/abs/2609.24274).
    - A SIMD CPU engine, about 1.4× faster than compiled PyTorch at fp32 fidelity. Int8 runs on a Raspberry Pi 5.
    - Runs SmolVLA from a CPU on a UR10e. No robustness test.
34. **When Faster VLA Deployment Changes Closed-Loop Behavior: Task Success-Latency Analysis of SmolVLA Across PyTorch and ONNX Variants**: Rafiqul Islam. arXiv Sep 2026. [arXiv 2609.14146](https://arxiv.org/abs/2609.14146).
    - The "FP16/INT8" ONNX artifacts were byte-identical FP32 graphs.
    - Success on LIBERO-Spatial fell from 70% to 40–41% because of the width of the language context.
    - Lesson: audit the artifact before crediting quantisation.
35. **Do Inference Optimisations Survive the Closed Loop? A Cross-Layer Time-Budget Analysis of SmolVLA with Jetson Orin Nano Inference**: Yuhang Huang, Yueheng Zhang, Xinrui Shen, Zhiqiang Que. arXiv Nov 2026. [arXiv 2611.36267](https://arxiv.org/abs/2611.36267).
    - SmolVLA on an Orin Nano, hardware-in-the-loop with LIBERO-Spatial.
    - Weight-only INT8 and mixed 4/8-bit never beat FP16 latency.
36. **Characterizing Vision-Language-Action Models across XPUs: Constraints and Acceleration for On-Robot Deployment**: Kaijun Zhou, …, Jinyu Gu. ICML 2026. [arXiv 2604.24447](https://arxiv.org/abs/2604.24447).
    - A compute-bound VLM phase is followed by a memory-bound action expert.
    - Right-sized edge devices beat flagship GPUs. Public leaderboard.
37. **From Inference Efficiency to Embodied Efficiency: Revisiting Efficiency Metrics for Vision-Language-Action Models**: Zhuofan Li, …, Chaojian Li. arXiv Mar 2026. [arXiv 2603.19131](https://arxiv.org/abs/2603.19131).
    - Compression can keep success while raising completion time, path length and motion energy.
    - So FLOPs are the wrong efficiency metric.

### 1.7 Base model, benchmark, foundations

38. **SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics**: Mustafa Shukor, …, Remi Cadene. arXiv 2025. [arXiv 2506.01844](https://arxiv.org/abs/2506.01844).
    - About 450M parameters (the checkpoint used here is about 605M and keeps all 32 VLM layers).
    - 64 visual tokens per frame, a roughly 100M flow-matching expert and 50-action chunks, plus an async inference stack.
    - The authors say it runs on CPU.
39. **LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models**, CVPR 2026 version "…A Progressive Robustness Benchmark for Visual-Language-Action Models": Senyu Fei, …, Xipeng Qiu. [arXiv 2510.13626](https://arxiv.org/abs/2510.13626).
    - 10,030 tasks on 7 axes. It is the shift yardstick of every quantisation × robustness paper above.
    - The paper has no SmolVLA results.
40. **What Do Compressed Deep Neural Networks Forget?**: Sara Hooker, Aaron Courville, Gregory Clark, Yann Dauphin, Andrea Frome. arXiv 2019, v3 2021. [arXiv 1911.05248](https://arxiv.org/abs/1911.05248).
    - Compression keeps top-line accuracy but concentrates errors on atypical examples.
    - This is the mechanism behind "LIBERO fine, LIBERO-Plus broken". It argues for per-pair flip counts, which the atlas already reports.

---

## 2. What is solved and what is open

### 2.1 Largely settled (as of 2026-12-07)

- **In-distribution PTQ of VLAs works.**
  - W8, and calibrated W4 to W4A4, preserve LIBERO success for 2B–7B VLAs, diffusion and flow heads included (#1–#6).
  - So do 1–2-bit schemes, with care (#7, #10, HBVLA, SACQ).
  - Nobody would publish "int8 SmolVLA still works on LIBERO".
- **In-distribution parity hides losses under shift, but the size depends on method and axis.**
  - LoopQ: −1.5 to −4.3 points averaged over LIBERO-plus.
  - PIVOT-Q: up to −34 points for one method on one axis.
  - QCRL [gap check, [arXiv 2610.15675](https://arxiv.org/abs/2610.15675), Park … Jungwook Choi]: across five VLAs and 4,050 real trials, QAT narrows but does not close the gap on visually shifted tasks.
  - LoopQ and PIVOT-Q both report about −10.8 points on camera for GR00T with QuantVLA, while LoopQ finds generic W4 shows little camera loss.
  - A paired, Holm-corrected student study on pi0 found no significant penalty for vision-encoder W4 (+0.9, CI −1.4 to +3.2) or for whole-model W4 (+2.6, CI −1.1 to +6.1). It did not test camera [gap check, [SJSU CMPE 252 repo](https://github.com/cmpe252-quantvla-sjsu/pi0-quant-robustness), not peer-reviewed].
  - **No general law. The effect is method-, model- and axis-specific.**
- **Plain methods are as good as VLA-specific ones** in fair closed-loop comparison: RTN, AWQ and GPTQ match QuantVLA, ActQuant and QVLA (LoopQ).
- **The runtime is a first-order confound.**
  - The same weights lose 3.7 points on another engine (LoopQ).
  - SmolVLA's positional-index precision flips success 2/10 → 9/10 (vla.cpp).
  - "INT8" ONNX SmolVLA files were FP32 (#34).
  - Any result here must say "simulated quantisation on this stack".
- **Quantisation rarely buys batch-1 speed without integer kernels.**
  - No quantised pi0.5 or OpenVLA-OFT configuration was faster at batch 1 on an H100 (LoopQ).
  - Weight-only INT8 SmolVLA never beat FP16 on an Orin Nano (#35).
  - The real speedups come from integer kernels and fusion:
    - FoldQuant: 1.2–1.33×.
    - Arm's INT8 ExecuTorch SmolVLA: 2.0× on a CPU [gap check].
    - VLA-HWBench [gap check, [arXiv 2610.34717](https://arxiv.org/abs/2610.34717)]: 2.6–2.9× from 4-bit weights with fusion, only for pi0.5 and GR00T, only on Jetson. Parameter count explains at most 15% of latency variance.
- **Pruning has robustness costs that clean scores hide, and they depend on the method.**
  - SPAR's structural pruning hurts the robot-initial-state and language axes far more than camera. GLUESTICK shows the safety cost.
  - Token pruning is criterion-dependent:
    - SAPrune is near-neutral on camera.
    - GridS [gap check, [arXiv 2605.11817](https://arxiv.org/abs/2605.11817), ICML 2026 per arXiv] reports FastV and SparseVLM losing more than 20 points on LIBERO-Plus.
    - PCP finds saliency pruning brittle under noise.
  - Self-gated skipping breaks closed loop even in-distribution (#23).
- **Delay × shift is closed.** At +200 ms, pi0.5's delay-related drop is no larger under LIBERO-Plus than on LIBERO, and action coverage matters more [gap check, "When Delay Meets Distribution Shift", Kurapati, Raju, Saini, Gouru, [NeurIPS 2026 RoboPAD workshop](https://neurips.cc/virtual/2026/162917)].
- **SmolVLA on reconfigurable or NPU hardware exists, functionally.**
  - int16 on a Kria KR260 driving an SO-101 at 30 Hz, 0.752 s per 50-action chunk, max deviation 0.0017 from FP32, no success rates and no perturbation tests [gap check, [smolvla-kr260](https://github.com/athithan-elamaran1/smolvla-kr260), hobby repo].
  - XDNA1, with the head on the CPU (#27).
  - XDNA2, 186–254 ms per forward, checked only by cosine similarity [gap check, [FastFlowLM/smolvla-NPU2](https://huggingface.co/FastFlowLM/smolvla-NPU2)].
  - Octo's diffusion expert on an FPGA (#26).

### 2.2 Open or only partly addressed (adversarial gap check)

"Open" below means no closing work was found in the searches; it is not proof that none exists. The field moved
weekly in this period: PCP was posted 3 Dec, SpikeFlowVLA 1 Dec, and FoldQuant's SmolVLA port closed 6 Dec.

| gap | verdict | what exists | what is left | N / F |
| --- | --- | --- | --- | --- |
| G5 quantisation × chunk execution horizon × shift | **open** | CHASE (chunk-aware scales, no horizon sweep). CARE [gap check, [arXiv 2609.32550](https://arxiv.org/abs/2609.32550)]: one-step perturbation harm depends on execution length, with no quantisation. faultline [gap check, [repo](https://github.com/amanshah0729/faultline)]: SmolVLA on this same task, n_action_steps 20 → 70%, 50 → 43% | the bit-width × horizon interaction, under shift | 3 / 5 → **RQ1** |
| G13 FPGA/NPU numerics (non-GEMM approximations) in closed loop under shift | **open** | Simulators and ports without success rates: smolvla-kr260 (approximated norm, softmax, RoPE); lorenshung/smolVLA-quant [gap check, [repo](https://github.com/lorenshung/smolVLA-quant): FP8 E4M3 / BF16, per-layer RMSE only]; Cornell (PushT only). Geens keeps the nonlinear path in BF16/FP32 | closed-loop thresholds per operator, and whether shift moves them | 4 / 5 → **RQ2** |
| G4 action-head-only vs backbone-only quantisation under shift | partly | PIVOT-Q and LoopQ quantise the whole model, head included, under shift. A head-only W4 pi0 figure (68.5% on clean Spatial) is quoted from VLAQuantBench logs in the SJSU README; that project did not run the arm. CHASE: head only, clean | attribution under shift; anything on SmolVLA's ~100M expert | 3 / 5 → **RQ3** |
| G3 activation quantisation isolated (W8A16 vs W8A8) under shift | partly | LoopQ Table 9 pairs kernel paths on clean LIBERO only and calls the question open. QCRL compares INT4 W4A16 with NVFP4 W4A4, but in different formats | the paired contrast under shift (weights cheap; on CPU the A16 arms are emulated, so they say nothing about latency) | 3 / 5 → in **RQ3** |
| G12 small VLA on FPGA/NPU with closed-loop success and shift robustness | partly | the KR260 int16 port, Cornell, FastFlowLM, EdgeDAE (Octo), Geens (GR00T head, RTL simulation) | success rates and shift for fixed-point SmolVLA; going below int16 on fabric; a distilled head resident in BRAM | 3 / 3 → in RQ2 and RQ3 |
| G1 quantisation × camera for SmolVLA with real integer CPU kernels and graded viewpoint | partly | LoopQ, PIVOT-Q, QiL, QCRL for big models. SmolVLA near-misses: vla.cpp issue #89 [gap check, [issue](https://github.com/VinRobotics/vla.cpp/issues/89): quantised SmolVLA GGUFs on LIBERO-Object, CUDA on an RTX 3060 laptop, 177/200 at defaults; an issue, not a PR as the gap notes said]; FoldQuantVLA issue #3 [gap check, [issue](https://github.com/cair-vinuni/FoldQuantVLA/issues/3): SmolVLA W8A8, closed as completed 2026-12-06, SO-101 3/15 vs 3/15]; Arm INT8 ExecuTorch and INT4 ONNX learning paths [gap check, [INT8](https://learn.arm.com/learning-paths/laptops-and-desktops/smolvla-executorch-conversion/4-quantize-compare/), [INT4](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/): latency and MAE/SQNR, no task success] | the slot is open but crowded; VinRobotics is one run from LIBERO-Plus | **2** / 4: this is the frozen study |
| G2 robustness across runtimes (MPS vs CPU vs vla.cpp/ONNX) | partly | LoopQ App. E (pi0.5, GPU); #34; vla.cpp | Apple MPS/CPU, SmolVLA. Best as a control inside a study, not a paper | 2 / 5 |
| G6 calibration-set composition matched to shift | partly | QiL Table S1 (+3.4 on camera from shifted calibration at 2 bits); LoopQ: calibration does not help on weight-only paths | camera-shifted calibration for static W8A8 ranges, and a calibrate-on-X / test-on-Y matrix. Real risk of a null result | 2–3 / 4 (PREREG_EXTENSION E3b is the natural home) |
| G7 low bit width as a regulariser | partly | SJSU pi0 (paired; no significant gain); PIVOT-Q has some unpaired gains; Kresse & Lampert (state inputs) | a free secondary analysis, not a headline | 2 / 5 |
| G8 monitor decalibration under compression × shift | **open** | Bysani (in-distribution, on SmolVLA); Early Warning Signals [gap check, [arXiv 2606.29699](https://arxiv.org/abs/2606.29699): an OpenVLA probe under camera jitter, no compression] | the compounding question; Bysani can extend first | 3 / 4 |
| G9 token vs weight pruning vs layer skipping vs quantisation, head to head, with graded camera shift | partly | SAPrune, GridS, SPAR, Kim/Choi/Lee [gap check, [arXiv 2609.19579](https://arxiv.org/abs/2609.19579): overall LIBERO-Plus only], T3R, SQAP | an identical-protocol comparison on SmolVLA with viewpoint curves | 3 / 4 |
| G10 early-exit or layer-skip controllers under shift (is exit depth an OOD signal?) | **open** | DeeR, Decoupled Early Exits (SmolVLA, no shift). AVA-VLA [gap check, "Think Less, Act Early", Lei & Shan, ICML 2026, [arXiv 2606.15099](https://arxiv.org/abs/2606.15099)]: LIBERO+ success but no exit statistics. DySL-VLA [gap check, Yang … Meng Li, DAC 2026, [arXiv 2602.22896](https://arxiv.org/abs/2602.22896)] | exit dynamics under shift. SmolVLA has no trained exits, so they must be trained first | 4 / 3 (runner-up) |
| G11 temporal reuse / KV caching under camera jitter or lighting flicker | **open** | VLA-Cache (standard LIBERO); #23 | SmolVLA recomputes its prefix every call, so a cache must be built first | 3–4 / 4 (runner-up) |
| G16 dynamic compute (token budgets, exits, adaptive flow steps) realised on FPGA/NPU | **open** | static deployments only; Cornell names SmolVLA's dynamic shapes as a core difficulty | bucketed token budgets mapped onto a static HLS dataflow; synthesis needs Linux | 4 / 3 (runner-up, good JdeRobot fit) |
| G17 embodied cost under shift (steps, path, jerk, energy per success) | **open** | #37 (in-distribution); LoopQ (energy per call) | almost free here: steps and actions are already logged | 3 / 5 (add as a secondary endpoint everywhere) |
| G14 native binary/ternary flow head for LUT fabric | partly | SpikeFlowVLA [gap check, Sun … Su, [arXiv 2612.00997](https://arxiv.org/abs/2612.00997): binary spiking flow head, 97.2% on LIBERO, no FPGA, no shift]; BitVLA | the LUT mapping plus a shift evaluation; training needs a GPU | 3 / 2 |
| G15 hardware cost model on CPU, Apple silicon or FPGA | partly | LoopQ; VLA-Perf; VLA-HWBench; "Where Is VLA Inference Time Spent?" [gap check, Waseem & Ali-Eldin Hassan, [arXiv 2611.06710](https://arxiv.org/abs/2611.06710)]; vla.simd | Apple and FPGA numbers; low novelty alone, so fold into RQ1–RQ3 as measured latency | 2 / 4 |
| G18 robustness inheritance under architecture-shrinking distillation, per axis | partly | Kim/Choi/Lee (overall only); PIVOT-Q; Anatomy of a Closed-Loop Collapse [gap check, Fengze Jia, [arXiv 2609.23048](https://arxiv.org/abs/2609.23048)] | per-axis camera gap; needs a GPU | 3 / 2 |
| G19 flow-step reduction + token/layer skipping + low bit width, jointly under shift | partly | joint stacking is studied in-distribution or for latency only (#18, 2611.06710, Geens) | a factorial extension of RQ1–RQ3 | 3 / 4 |
| G20 mechanism: which layers amplify error under which shift | partly | QiL Sec. 3.2 decomposes input shift per module; LoopQ: GPTQ has lower action error but is not more robust | per-axis CKA or attention divergence at SmolVLA scale | 3 / 5 |
| G22 FPGA as a deterministic chunk executor/blender | partly | Corki; RTC; the KR260 port already runs a 30 Hz action queue on its Arm cores | an internship-scale engineering task; little research novelty | 2 / 3 |
| G23 sim-to-real transfer of mixed-precision allocations | partly | QbD-VLA [gap check, Xu … Shi, [arXiv 2610.38661](https://arxiv.org/abs/2610.38661): the allocation transfers for X-VLA, fails for pi0.5 on a real FR3] | needs a robot | 3 / 1 |
| G21 inference delay × shift | **closed** | "When Delay Meets Distribution Shift" | narrow residual | 1–2 / – |

### 2.3 Claims from the scouting pass that did not survive verification

These were corrected in sections 1 and 2.

- Bysani is not "the only quantisation work on SmolVLA". #35, vla.cpp, FoldQuant's SmolVLA port, the Arm
  learning paths and Cornell's port all quantise or compress SmolVLA. Bysani is the only work found on
  quantised SmolVLA's failure monitors.
- "No FPGA implementation of a SmolVLA/pi0-class flow head" is false (smolvla-kr260).
- "Token pruning is nearly robustness-neutral, while weight pruning hurts camera" is contradicted twice:
  - GridS reports FastV and SparseVLM losing more than 20 points on LIBERO-Plus.
  - SPAR's pruning hurts robot initial state and language more than camera.
- The SJSU repo did **not** run an action-head-only arm. The 68.5% head-only figure in its README is quoted from
  VLAQuantBench's logs, so "head-only W4 costs about 9.5 points against vision W4's 1.5" mixes two sources and
  is not used here.
- LoopQ is not GPU-only (it includes Jetson AGX Thor), but it has no CPU result.
- vla.cpp #89 is an issue, not a pull request, and it ran on CUDA.
- MoLe-VLA's AAAI abstract gives +9.7% success and 36.8% faster than OpenVLA. The scouting pass quoted the arXiv
  figures (+8% success, 5.6× less compute).
- SP-VLA's "lossless" claim comes from the poster abstract. The arXiv versions say less than a 3% drop.
- FlashVLA ("Think Twice, Act Once") is listed as withdrawn from ICLR 2026 only by a third-party mirror. This
  was not confirmed on OpenReview.
- Two different November 2026 papers are called LoopQ (#9, #10).
- The claims "first to tie quantisation scales to chunking" (CHASE) and "the closest prior work for a CPU-only
  setting" (vla.simd) are the scout's readings, not the papers' own.

### 2.4 What this means for the frozen quantisation study (`MatiiiBL/qr-prereg`)

Advice only; the study and its files are not touched.

- **Frame H1 as an extension, not a discovery.** What it adds:
  - a sub-1B flow-matching VLA;
  - fake quantisation on Apple MPS, with byte-identical replay;
  - a layout-clustered paired design;
  - a camera effect already replicated in one direction.

  LoopQ's W8A8-dyn and W4A8-dyn arms are the closest analogues of `w8a8` and `w4g32a8`.
- **Power.** PREREG section 7 gives about 60% power at a 17-point extra drop, and the study states that an extra
  drop below about 10 points is beyond it. LoopQ's averaged effects (1.5–4.3) and even the ~10.8-point
  camera loss reported for GR00T with QuantVLA sit at or below that floor. So:
  - a null result rules out only large amplification;
  - a positive result would be larger than anything averaged in the literature.

  The pre-registration already words this correctly.
- **Related work.** The draft on branch `MatiiiBL/qr-related-work` already cites LoopQ, PIVOT-Q, QiL, QCRL, the
  SJSU study, Bysani, vla.cpp, #34, #35, EdgeDAE, Geens, smolvla-kr260, Recti-Q and Hooker. A grep of its
  `refs.bib` on 2026-12-07 found these missing:
  - the two Arm learning paths;
  - vla.cpp issue #89 and FoldQuantVLA issue #3 (quantised SmolVLA on real integer kernels, CUDA);
  - vla.simd;
  - CHASE-VLA;
  - Williams & Aletras on calibration data;
  - the embodied-efficiency paper.
- **The proposed extension (PREREG_EXTENSION, not adopted) is well placed.**
  - No found work tests static calibrated activation scales (E3b) or FPGA number formats (E2: fx8, bfp8) under
    shift.
  - Calibration-set composition is the crowded part of that space, not the formats.
  - The deadline the extension sets applies to everything in section 3 as well: an item that reads the frozen
    reference arm must be approved before the primary analysis runs; otherwise it needs fresh blocks and its own
    reference.

---

## 3. Three open research questions

All three reuse the atlas sweep, the frozen quantiser (`atlas/quantize.py` on `MatiiiBL/qr-quantize`) and
`scripts/analyze_quant.py`'s interaction statistic. Each has an FPGA angle that fits JdeRobot's FPGA-Robotics
work, which today is a Verilog/Icestudio library for Alhambra II, ULX3S and Nexys4 boards, with Gazebo/ROS
simulation and no ML content [gap check, [JdeRobot/FPGA-robotics](https://github.com/JdeRobot/FPGA-robotics)].

Shared constraints:

- The study's five-night queue (from Tue Dec 8) comes first, and the extension's proposed nights follow.
- Fresh blocks need a seed base not in PREREG section 3's list of used bases, for example 60000.
- Power comes from PREREG section 7: about 11 points of standard error at 40 layouts × 1 block, and about 6.4
  points at 40 × 3.

### RQ1. Does quantisation error compound or wash out over open-loop chunk execution, and does camera shift change that?

**N 3 · I 4 · F 5.** Gap G5, open as far as searched.

**Question.**

- SmolVLA predicts 50-action chunks. The checkpoint's own setting executes one action and replans (h = 1).
- On slow hardware a policy must execute h > 1 actions per call, or run asynchronously.
- Estimate the three-way interaction Δ(h) = drop_q(h) − drop_ref(h): does the quantised arm's extra camera drop
  change with the horizon h?

Two mechanisms predict opposite signs:

- **Δ grows with h.** Replanning every step lets the closed loop correct an action perturbed by quantisation.
- **Δ shrinks with h.** Every replanning call is a fresh chance for a quantisation-induced bad decision, and
  long chunks commit. This project's failures are gripper-toggling loops (64–104 toggles in failed episodes, 1–14
  in successes, README).

The stock policy's camera drop is carried by lift-without-place failures (PREREG_EXTENSION E1 table, seen data).
That is the transport phase, where open-loop execution matters most.

**Why it is open.**

- CHASE conditions its scales on the chunk but never sweeps the horizon.
- CARE shows that perturbation harm depends on execution length, without quantisation.
- LoopQ, QiL and PIVOT-Q fix the horizon.
- faultline measured a 27-point swing from horizon alone on this very task (LIBERO-Spatial task 0, n = 20 vs 50).
- The main effect of h is therefore large and known. Only the interaction is new.

**FPGA angle: the horizon is the latency budget.**

- At LIBERO's 20 Hz, executing h actions per call gives the accelerator h × 50 ms.
- The KR260 int16 port needs 0.752 s per chunk, so it needs h ≥ 16 at 20 Hz (it runs at 30 Hz, so h ≥ 23).
- A narrower datapath is faster and admits a shorter h.
- If Δ(h) depends on h, then "low precision, short horizon" and "high precision, long horizon" are real
  alternatives, each with a measurable robustness cost. The frontier between them (precision × horizon ×
  robustness) is a co-design result that a JdeRobot-style FPGA controller would have to choose a point on.

**Scores.**

- **Novelty 3.** No work crosses bit width × horizon × shift, but CHASE and CARE sit next to it, and four
  searches finding nothing is weak evidence.
- **Impact 4.** Every chunked policy on slow hardware picks an h. If compression interacts with h, the
  fixed-horizon evaluations of every compression paper above misstate deployment robustness.
- **Feasibility 5.** `scripts/run_sweep.py` already takes `--n-action-steps`, which `atlas/sweep.py` passes to
  the policy config. The arms are the frozen quantiser's. Longer horizons make episodes *cheaper*: the 525 ms
  policy call is most of the 550 ms loop step, so at h = 10 an episode should cost roughly a fifth to a tenth of
  the study's 89–117 s (an estimate the pilot measures).

**First experiment.**

1. **Pilot** (reference arm only, about two hours).
   - h ∈ {1, 5, 10, 25, 50} at 0° and +30°, on layouts 40–49 × 2 seeds with a fresh seed base.
   - Check that h = 1, passed explicitly, replays one recorded stock cell (for example layout 0, seed 1000)
     byte-identically.
   - Keep the two horizons above 1 whose stock success stays at 50% or more (the study's floor rule is 35%).
2. **Main.**
   - Arms `fp32`, `w8a8` and `w4g32a8` at those two horizons, camera 0°, +20° and +30°, on the study's camera
     blocks (40 layouts × 3 blocks).
   - If pre-registered before the study's primary analysis, the h = 1 cells come from the study itself.
     Otherwise use fresh blocks with their own h = 1 reference.
   - Tests:
     - Δ(h) per horizon, by the frozen statistic;
     - the contrast Δ(h) − Δ(1), by the same sign-flip over layouts (a short new script, pre-registered).
   - Cost: about 2,160 episodes at an estimated 15–25 s each, or one to two nights.
3. **Secondary endpoints at no extra cost.** Steps to success, gripper toggles, and E1's failure categories if E1
   is adopted (G17).
4. **FPGA follow-up.** Combine the measured Δ(h) with per-call latency at each precision:
   - KR260 int16: 0.752 s per chunk;
   - vla.cpp's macOS CPU build on this Mac;
   - the Arm INT8 path, if hardware is available.

   The result is the feasible region in precision × horizon. An RTC-style asynchronous executor is the natural
   next arm.

### RQ2. Which of SmolVLA's non-matmul operators can run in FPGA-style approximate arithmetic without changing closed-loop success, and does a camera shift move that threshold?

**N 4 · I 3 · F 4.** Gap G13, open; the tooling exists, the results do not.

**Question.**

- Quantisation papers study the integer GEMMs, and so would PREREG_EXTENSION E2 (fx8, bfp8).
- Every hardware port of SmolVLA also approximates the operators around them:
  - softmax and exp;
  - SiLU and GELU;
  - RMSNorm and LayerNorm (a reciprocal square root);
  - rotary or positional embeddings, and the positional-index computation;
  - the flow-matching time embedding (sin/cos).
- For each operator class, find the cheapest approximation (piecewise-linear segments, LUT size, fixed-point
  width) that leaves closed-loop success unchanged at the stock view, and test whether that setting still holds
  at +30°.

**Why it is open, and why per-operator error is not enough.**

- The existing work checks these approximations numerically only:
  - The KR260 port approximates norm, softmax and RoPE in int16 vector units, with a max deviation of 0.0017 and
    no success rates.
  - Cornell's XDNA port checks its polynomial GeLU, SiLU and sin/cos to L-inf 1e-3 and with one PushT run.
  - FastFlowLM reports cosine similarity of 0.999 or more.
  - Arm reports MAE and SQNR.
  - lorenshung/smolVLA-quant reports per-layer RMSE.
- vla.cpp shows why that is not enough: the precision of one preprocessing step (positional indices) moved
  SmolVLA from 2/10 to 9/10 on a LIBERO-Object task.
- Geens et al. avoid the question by keeping the nonlinear path in BF16/FP32.
- Kresse & Lampert's integer controllers suggest low-precision arithmetic need not hurt robustness, but only for
  state inputs.

**Scores.**

- **Novelty 4.** No closed-loop study was found. At least three public SmolVLA hardware-numerics codebases could
  add success rates quickly, so the risk of being scooped is high.
- **Impact 3.** Directly useful to anyone building VLA kernels for an FPGA or NPU, and to JdeRobot. The audience
  is smaller at ML venues; it fits FPGA, FCCM or FPL workshops better.
- **Feasibility 4.**
  - The emulation is plain PyTorch.
  - The offline screen can reuse the fidelity harness (`scripts/quant_fidelity.py` on `MatiiiBL/qr-quantize`).
  - Closed loop costs the same as any arm.
  - A bit-exact HDL check of one operator runs on the Mac with Verilator and the open yosys/nextpnr flow.
  - Synthesis for the KR260's Xilinx part needs Vivado on x86 Linux, which is out of reach locally.

**First experiment.**

1. **Inventory** the non-GEMM operators of SmolVLA as lerobot 0.7.0 runs it: per component (vision encoder, text
   layers, action expert, time embedding) and calls per policy step.
2. **One emulated replacement per operator class**, with a precision knob. Its passthrough setting must replay a
   recorded stock episode byte-identically, the same check the study's `fp32` arm passes.
3. **Offline screen** on recorded stock and +30° observations: action error against the stock policy, per class
   and setting. Fix the acceptance threshold before looking. Treat the screen only as a way to choose arms:
   offline action error does not predict closed loop (LoopQ's GPTQ has lower action error and is not more robust;
   Anatomy of a Closed-Loop Collapse).
4. **Closed loop.**
   - Arms: one combined "fabric numerics" arm (every class at its chosen setting, GEMMs untouched) and the worst
     single class, each against the reference.
   - Camera 0°, +20° and +30°; 40 layouts × 1 block on a fresh seed base.
   - Cost: about 11 h at h = 1, or about 2 h at RQ1's horizon if RQ1 runs first.
   - Confirm on 40 × 3 blocks only if the screen shows a gap.
5. **FPGA.**
   - Write the winning approximation of one operator (for example a base-2 exponential for softmax, or a
     piecewise-linear SiLU) as a Verilog block in the style of JdeRobot's library.
   - Check it bit-exactly against the PyTorch emulator with Verilator, on activations dumped from real episodes.
   - Report LUT and DSP use from a yosys/nextpnr build for the ULX3S (ECP5), a board JdeRobot already supports.

   This is a self-contained contribution to a library that has no ML blocks today.

### RQ3. Where does quantisation-induced shift fragility live in SmolVLA, and what precision can an FPGA-resident flow-matching expert use?

**N 3 · I 4 · F 5.** Gaps G4 and G3 (partly addressed) and the remainder of G12.

**Question.** Split the frozen study's whole-model arms by component and by operand, measuring each arm's extra
camera drop Δ against the reference:

- action expert only, against the VLM only (vision encoder, connector and text layers);
- weight-only, against W8A8;
- one per-flow-step precision schedule for the expert.

**Why it matters for hardware.**

- Heterogeneous designs put the action expert on the accelerator:
  - EdgeDAE puts Octo's diffusion expert on an FPGA in fixed point.
  - Geens runs a weight-precision schedule over the flow steps.
  - Cornell's port could not move SmolVLA's flow head off the CPU.
- The XPU characterisation finds the expert memory-bound.
- SmolVLA's roughly 100M-parameter expert does not fit in the few MB of on-chip memory of a Kria-class device at
  any of these precisions, so weights stream from DDR and bits per weight set the memory traffic per flow step
  almost linearly.
- The robustness evidence points the other way: Bysani finds that 8-bit quantisation disturbs SmolVLA's expert
  about 100× more than the text stream (in-distribution).
- If the expert is where shift fragility lives, then the cheapest component to put on the FPGA is also the most
  fragile one to quantise, and the split must trade the two against each other.
- Whole-model quantisation under shift is published (PIVOT-Q, LoopQ). Attribution by component and by
  weights versus activations under shift is not: LoopQ names it as its open limitation, and nothing covers
  SmolVLA's expert.

**Scores.**

- **Novelty 3.** It is attribution and a model-class extension, not a new phenomenon.
- **Impact 4.** It decides what an FPGA-side expert can be, and it answers LoopQ's stated limitation.
- **Feasibility 5.**
  - Every arm is a setting of the existing fake quantiser. The `qr-quantize` fidelity pilot (commit `366ad3b`)
    already ran a component ablation, so per-component selection exists. Its results were not opened for this
    report, to keep the frozen study blind.
  - PREREG section 2 contrasts `w8a8` with weight-only `w8`, so weight-only settings appear to be in the
    quantiser's grammar (check).
  - The per-step schedule needs a hook in the 10-step denoising loop.

**First experiment.**

1. **Arms** against the reference. The schedule is fixed before any data, in the spirit of Geens's rising
   schedule.
   - expert-only `w4g32a8`;
   - VLM-only `w4g32a8`;
   - expert-only weight-only `w4g32` (bf16 activations);
   - expert with a rising schedule: `w4g32a8` on flow steps 1–5, `w8a8` on 6–10.
2. **Offline screen** on stock and +30° frames, to catch broken arms before spending nights. A screen only, as in
   RQ2.
3. **Closed-loop screen.**
   - Camera 0°, +20° and +30°, 40 layouts × 1 block (it detects only effects of about 25 points or more).
   - Cost: about two nights at h = 1, or under one night at RQ1's horizon.
   - Then confirm expert-only against VLM-only on 40 × 3 blocks, which has 60–87% power for 17–22.5-point
     effects at Holm's 0.025.
4. **FPGA tie-in.** Turn the precision that survives into memory traffic and latency per chunk for an expert
   streamed from DDR on a KR260-class board (bits per weight × parameters × 10 flow steps). Compare it with the
   KR260 port's int16 0.752 s per chunk, and feed it back into RQ1's precision × horizon frontier.

### Runners-up (not chosen)

- **G10, early exit under shift (N 4, F 3).** Needs trained exits for SmolVLA. Decoupled Early Exits already has
  them and could add LIBERO-Plus first.
- **G16, dynamic compute in HLS (N 4, F 3).** Strong JdeRobot fit, but synthesis needs Linux and the robustness
  question comes after RQ2.
- **G11, caching under camera jitter (N 3–4, F 4).** A cache must be built first.
- **G8, monitors under compression × shift (N 3, F 4).** Bysani, already working on SmolVLA, is one step away.
- **G17, embodied cost (F 5).** Not a question by itself. Add steps, path length and jerk as secondary endpoints
  to RQ1–RQ3.

---

## 4. Closest competing groups to watch

Ordered by overlap with this repo. Affiliations are given only where a fetched page showed them; the others are
marked unverified.

| group | verified work | overlap | watch for |
| --- | --- | --- | --- |
| Syed Umer Bukhari, Magnus Almgren, Ahmed Ali-Eldin (Chalmers / Gothenburg, per arXiv HTML); with M. D. Waseem | LoopQ (#9); "Where Is VLA Inference Time Spent?" | the frozen study; RQ3 (activation isolation is their stated limitation) | code release; a follow-up isolating activation quantisation |
| VinRobotics / VinUni CAIR: An T. Le, Khanh D. Nguyen, Hung T. Ho, Vien A. Ngo | vla.cpp, vla.simd, FoldQuantVLA; SmolVLA W8A8 closed 2026-12-06; issue #89 evaluates quantised SmolVLA on LIBERO | **highest scoop risk** for quantised SmolVLA on real kernels; they ship CPU and Metal backends | a LIBERO-Plus run of quantised SmolVLA; Apple/CPU numbers |
| Yawei Li group (NTU, per arXiv HTML): Yanlong Chen et al. | Quantizing in the Loop (#10) | calibration under shift (E3b, G6); mechanism (G20) | on-policy calibration applied to small VLAs |
| PIVOT-Q team: Shen Ruan, …, Dongchun Ren, Xin Zheng (affiliation unverified) | PIVOT-Q (#11) | per-axis LIBERO-Plus for quantised VLAs | SmolVLA or flow-head attribution |
| Jungwook Choi group (affiliation unverified) | SQIL (#8); QCRL (2610.15675) | quantised VLAs under real visual shift; QAT/RL recovery | head-level or chunk-level variants |
| Zhiru Zhang, Cornell Computer Systems Lab (Allo) | SmolVLA on XDNA1 (#27) | RQ2 (approximated nonlinearities); RQ3 (moving the flow head onto a dataflow fabric) | an FCCM/FPGA'27 follow-up with the head on the NPU and task success |
| Sitao Huang, Mohammad Abdullah Al Faruque (affiliation not shown on arXiv) | EdgeDAE (#26) | RQ3 (the expert on an FPGA) | extension to flow-matching experts (SmolVLA, pi0) with a robustness evaluation |
| Marian Verhelst, KU Leuven MICAS (Robin Geens, Chao Fang) | precision rising over flow steps (#28) | RQ3's schedule arm | taping out; LIBERO-Plus per axis |
| "DaDu" cluster: Yinhe Han, Yiming Gan (ICT-CAS) with Yu Feng, Jingwen Leng, Minyi Guo (SJTU), per the scout notes | Corki (#30), Deltoris (#29) | RQ1 (chunking as the co-design lever) | a chunk-aware accelerator with robustness |
| Li Du, Yuan Du, Yijiang Liu with Huanrui Yang (Nanjing per the scout notes, unverified) | SQAP-VLA (#18), SPAR (#16) | quantisation × pruning × LIBERO-Plus; Jetson | joint quantisation and pruning under shift (G19) |
| Yingyan (Celine) Lin, Chaojian Li (Georgia Tech EIC per the scout notes) | T3R; embodied efficiency (#37) | G17 endpoints; efficiency and robustness together | camera or lighting versions of T3R |
| Alessandro Suglia, Subramanian Ramamoorthy, Matteo Matteucci et al. | Decoupled Early Exits (#22), on SmolVLA | G10 runner-up | exits under LIBERO-Plus |
| Aahlad Bysani | monitor decalibration on SmolVLA (#13) | G8 | the shift version |
| Single developers and student projects close to this setup | SJSU CMPE 252 (Akhtar, Soman; a pre-registration-style pi0 study, no camera); smolvla-kr260 (GitHub athithan-elamaran1); lorenshung/smolVLA-quant; faultline (amanshah0729: SmolVLA on Apple silicon, camera ladder) | the most likely to publish a small version of RQ1 or RQ2 first | success rates added to the KR260 or lorenshung tooling |
| Benchmark and model owners: Xipeng Qiu (Fudan per the scout notes, LIBERO-Plus); Hugging Face LeRobot (SmolVLA); Physical Intelligence / Berkeley (RTC, FAST) | #38, #39, #25 | everything | an official SmolVLA LIBERO-Plus result; a SmolVLA async/RTC release |
| Vendor deployment paths: Arm learning paths (SmolVLA INT8 ExecuTorch, INT4 ONNX); FastFlowLM (XDNA2); NVIDIA Jetson Thor as the de facto reference platform (LoopQ, QiL, Geens) | [gap check] | baselines that hardware papers get compared against | task-success numbers appearing in vendor guides |
| JdeRobot FPGA-Robotics (URJC per the scout notes) | Verilog/Icestudio library, Gazebo/ROS simulation, no ML | **not a competitor: the opening** | any ML block in the library would be new |

---

## 5. Methods note

- **Date and coverage.** Searches and checks ran on 2026-12-07. Sources: arXiv, Semantic Scholar, OpenReview and
  venue pages (CoRL, RSS, ICRA, NeurIPS, ICLR, ICML, CVPR, ISCA, ASPLOS, ASP-DAC, FCCM, 2024–2026), GitHub and
  lab pages, searched by parallel scouting agents.
- **How papers were verified.**
  - A separate verification pass fetched each candidate's arXiv abstract page (or venue page, PDF or repo) and
    checked the title, authors and link, plus the headline numbers where the abstract or full HTML has them.
  - Corrected titles, renamed versions (HoloQ/Omega-QVLA, DaDu-Corki/Corki, PIVOT-Q's v1 title) and corrected
    venues are used above.
  - Numbers marked as unchecked were not verified in the paper body: SQAP-VLA's 1.93× and 64.4 vs 61.3, T3R's
    latency, and SQIL's CPU result.
- **How gaps were checked.**
  - Separate agents tried to refute each candidate gap. Their verdicts (open, partly addressed, closed) are used
    as given.
  - For this report, 23 of the works they cited were fetched again today: 2610.15675, 2605.11817, 2612.00997,
    2611.06710, 2609.19579, 2609.23048, 2610.34717, 2606.15099, 2610.38661, 2606.29699, 2602.22896,
    2609.32550, the NeurIPS RoboPAD page 162917, the SJSU repo, smolvla-kr260, vla.cpp issue #89, FoldQuantVLA
    issue #3, faultline, lorenshung/smolVLA-quant, both Arm learning paths, FastFlowLM/smolvla-NPU2 and
    JdeRobot/FPGA-robotics.
  - These are cited inline as [gap check].
  - Two corrections came out of this: the SJSU head-only figure, and vla.cpp #89 being an issue.
- **Kept and dropped.**
  - All 67 works in the verified paper list exist, and none was dropped: 40 are in section 1 and 27 in
    Appendix A.
  - 23 gap-check sources were cited after being fetched again.
  - 26 further works named only in the gap-check or group notes are **not cited**, because they were not
    verified for this report:
    - Flagged by the gap pass itself:
      - SR-VLA (2611.22356): seen only on a third-party aggregator.
      - "ReflexArc": unverified.
      - HeatViT: not re-verified.
      - 2603.25035: not fetched.
    - Not fetched:
      - quantisation and calibration: DyQ-VLA (2603.07904), DA-PTQ (2604.11572), Mix-QVLA (2606.19565);
      - chunking and latency: Prefix Execution (2611.41170), A2C2 (2509.23224), VLALagBench (2611.03103);
      - token caching and gating: Neural Introspection Gating (2608.10824), TVCache (2609.34319), VLN-Cache
        (2603.07080);
      - compute reduction: AC2-VLA (IJCAI 2026), AdaVLA (2608.29208), ProbeFlow (2603.17850), VLA-Pruner
        (2511.16449);
      - from the group notes only: VQVLA, LAQ, Evo-1, EdgeVLA, VLASH, the ISPASS 2025 embodied-AI
        characterisation, "A Winning Hand", the ETH SRI quantisation-attack work, and the Purdue fellowship
        project.
- **Limits.**
  - "Open" means not found, not proven absent.
  - All numbers are self-reported by their authors.
  - Affiliations not shown on a fetched page are marked unverified.
  - The frozen study's quantised fidelity results (`qr-quantize`) were deliberately not opened.
  - Cost estimates for RQ1–RQ3 come from the README's timings and PREREG section 8; the pilots should replace
    them.

---

## Appendix A. The other 27 verified works

Quantisation:

- **HBVLA: Pushing 1-Bit Post-Training Quantization for Vision-Language-Action Models**: Xin Yan, …, Ivor Tsang. arXiv, v2 Aug 2026. [arXiv 2602.13710](https://arxiv.org/abs/2602.13710). 1-bit PTQ in the Haar domain, keeping 92.2% of full precision on OpenVLA-OFT/LIBERO.
- **SACQ: Structure-Aware Codebook Quantization for Ultra-Low-Bit Vision-Language-Action Models**: Haesung Lee, Insu Han. arXiv Oct 2026. [arXiv 2610.41408](https://arxiv.org/abs/2610.41408). Codebook PTQ: GR00T N1.7 at 1.5 bits scores 93.85% on LIBERO.

Pruning, token pruning and dynamic compute:

- **MoLe-VLA: Dynamic Layer-skipping Vision Language Action Model via Mixture-of-Layers for Efficient Robot Manipulation**: Rongyu Zhang, …, Shanghang Zhang. AAAI 2026. [arXiv 2503.20384](https://arxiv.org/abs/2503.20384). A router chooses which layers run. The AAAI abstract gives +9.7% success and 36.8% faster than OpenVLA.
- **EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models**: Yantai Yang, …, Linfeng Zhang. NeurIPS 2025. [arXiv 2506.10100](https://arxiv.org/abs/2506.10100). Layer pruning, token selection and head caching: 1.93× on CogACT.
- **SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration**: Ye Li, …, Wenwu Zhu. ICLR 2026. [arXiv 2506.12723](https://arxiv.org/abs/2506.12723). Routes steps between a light generator and the full VLA, about 1.5× on LIBERO.
- **Think Twice, Act Once: Token-Aware Compression and Action Reuse for Efficient Inference in Vision-Language-Action Models** (FlashVLA): Xudong Tan, …, Tao Chen. arXiv 2025. [arXiv 2505.21200](https://arxiv.org/abs/2505.21200). Action reuse plus token pruning: −36% latency on LIBERO.
- **SpecPrune-VLA: Accelerating Vision-Language-Action Models via Action-Aware Self-Speculative Pruning**: Hanzhen Wang, …, Guohao Dai. ICML 2026. [arXiv 2509.05614](https://arxiv.org/abs/2509.05614). Action-aware token pruning: 1.57× on LIBERO.
- **T3R: Training-Free Two-Stage Token Refinement Towards Efficient and Robust VLA Models**: Mohammed Hassan, …, Chaojian Li. arXiv Nov 2026. [arXiv 2611.08413](https://arxiv.org/abs/2611.08413). Segmentation-guided pruning: up to +7 points under out-of-distribution object placement.

Small VLAs, action tokens, decoding and chunking:

- **TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation**: Junjie Wen, …, Jian Tang. arXiv 2024. [arXiv 2409.12514](https://arxiv.org/abs/2409.12514). A small backbone with a diffusion-policy decoder.
- **MiniVLA: A Better VLA with a Smaller Footprint**: Suneel Belkhale, Dorsa Sadigh. Stanford AI Lab blog, Dec 2024. [blog](https://ai.stanford.edu/blog/minivla/). Qwen2.5-0.5B with VQ action chunks: LIBERO-90 rises from 62% to 77–82%.
- **VLA-Adapter: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model**: Yihao Wang, …, Donglin Wang. arXiv 2025. [arXiv 2509.09372](https://arxiv.org/abs/2509.09372). A 0.5B backbone with a bridge-attention policy.
- **NORA: A Small Open-Sourced Generalist Vision Language Action Model for Embodied Tasks**: Chia-Yu Hung, …, Soujanya Poria. arXiv 2025. [arXiv 2504.19854](https://arxiv.org/abs/2504.19854). A 3B model with FAST+ tokens.
- **FAST: Efficient Action Tokenization for Vision-Language-Action Models**: Karl Pertsch, …, Sergey Levine. arXiv 2025. [arXiv 2501.09747](https://arxiv.org/abs/2501.09747). DCT plus BPE action-chunk tokens.
- **Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success** (OpenVLA-OFT): Moo Jin Kim, Chelsea Finn, Percy Liang. RSS 2025. [arXiv 2502.19645](https://arxiv.org/abs/2502.19645). Parallel decoding plus chunking: 26× throughput.
- **PD-VLA: Accelerating Vision-Language-Action Model Integrated with Action Chunking via Parallel Decoding**: Wenxuan Song, …, Haoang Li. IROS 2025. [arXiv 2503.02310](https://arxiv.org/abs/2503.02310). Jacobi decoding: 2.52× execution frequency.
- **CEED-VLA: Consistency Vision-Language-Action Model with Early-Exit Decoding**: Wenxuan Song, …, Haoang Li. arXiv 2025. [arXiv 2506.13725](https://arxiv.org/abs/2506.13725). Consistency distillation plus early-exit decoding: more than 4×.
- **Training-Time Action Conditioning for Efficient Real-Time Chunking**: Kevin Black, Allen Z. Ren, Michael Equi, Sergey Levine. arXiv Dec 2025. [arXiv 2512.05964](https://arxiv.org/abs/2512.05964). Real-time chunking without the inference-time inpainting cost.

Distillation:

- **Offline Semantic Guidance for Efficient Vision-Language-Action Policy Distillation** (VLA-AD): Jin Shi, Brady Zhang, Yishun Lu. arXiv 2026. [arXiv 2605.16241](https://arxiv.org/abs/2605.16241). A 158M student; robustness inheritance untested.
- **CoTinyVLA: Chain-of-Thought Distillation for a Sub-Billion-Parameter Vision-Language-Action Model**: Minhyeok Lee, …, Seokhyun Kim. arXiv 2026. [arXiv 2607.25487](https://arxiv.org/abs/2607.25487). 0.9B, 80.7–90.8% on LIBERO-Plus (self-reported).

Systems characterisation and deployment:

- **How Fast Can I Run My VLA? Demystifying VLA Inference Performance with VLA-Perf**: Wenqi Jiang, Jason Clemons, Karu Sankaralingam, Christos Kozyrakis. arXiv 2026. [arXiv 2602.18397](https://arxiv.org/abs/2602.18397). An analytical performance model.
- **Characterizing VLA Models: Identifying the Action Generation Bottleneck for Edge AI Architectures**: Manoj Vishwanathan, Suvinay Subramanian, Anand Raghunathan. arXiv 2026 (workshop paper). [arXiv 2603.02271](https://arxiv.org/abs/2603.02271). Up to 75% of latency is memory-bound action generation on Jetson.
- **Beyond LLM Serving: Characterizing Vision-Language-Action Workloads for Embodied AI System Design**: Seonghun Jung, …, Jaehyuk Huh. ASPLOS 2027. [arXiv 2610.05062](https://arxiv.org/abs/2610.05062). 43,200 closed-loop episodes; DVFS trade-offs.
- **EagleVLA: Towards Onboard Real-Time Robot Control via Foresight-Aligned Asynchronous Inference**: Zebin Yang, …, Meng Li. CoRL 2026 spotlight. [arXiv 2607.12659](https://arxiv.org/abs/2607.12659). Onboard asynchronous inference on a Jetson Orin, 14.71×.

Robustness benchmarks and compression robustness outside VLAs:

- **LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization**: Xueyang Zhou, …, Lichao Sun. arXiv, v2 May 2026. [arXiv 2510.03827](https://arxiv.org/abs/2510.03827). Perturbations show memorisation, with success collapsing to about 0%.
- **Decoding Compressed Trust: Scrutinizing the Trustworthiness of Efficient LLMs Under Compression**: Junyuan Hong, …, Bo Li. ICML 2024. [arXiv 2403.15447](https://arxiv.org/abs/2403.15447). 4-bit quantisation keeps trust; 50% pruning and 3-bit quantisation do not.
- **On the Impact of Calibration Data in Post-training Quantization and Pruning**: Miles Williams, Nikolaos Aletras. ACL 2024. [arXiv 2311.09755](https://arxiv.org/abs/2311.09755). Calibration data swings downstream results.

Survey:

- **A Survey on Efficient Vision-Language-Action Models**: Zhaoshu Yu, …, Heng Tao Shen. IEEE TPAMI (accepted). [arXiv 2510.24795](https://arxiv.org/abs/2510.24795). A taxonomy of the field. The companion systematic survey by Guan, Hu, Li and Cheng is [arXiv 2510.17111](https://arxiv.org/abs/2510.17111).
