# Citation audit: VLA safety under camera miscalibration (2026-12-07)

How we checked: one literature subagent per part opened the sources, and a separate adversarial audit subagent then rechecked each one. For arXiv entries the auditors compared title, authors and date against the arXiv API or abstract page. For non-arXiv entries they confirmed that the URL resolves. Statuses: **ok** (metadata matches, with any corrections noted), **corrected** (the earlier text had wrong metadata or a wrong description, and the correction below applies), **snippet-only** (seen only in a search snippet; not used in PROPOSAL.md related work). These were not full-text reads unless an entry says so.

## Part 1: shield under extrinsic error

| Paper | Link | Status | Correction / caveat |
|---|---|---|---|
| VLSA / AEGIS + SafeLIBERO | https://arxiv.org/abs/2512.11891 | ok | IROS 2026 confirmed by the p3 audit (v2 2 Jul 2026). The SafeLIBERO counts come from the project page and README. Collision avoidance of 77.9% / 68.9% against pi0.5's 18.7% / 17.1% comes from a snippet only. |
| KNOWS, "Your Model Already Knows" | https://arxiv.org/abs/2606.09749 | corrected | The "43%" is a collision-rate reduction against a latency-heavy baseline on dynamic scenes (per a snippet). It is **not** "beats the oracle by 43%". The perception-error limitation has not been checked. |
| VLPSA | https://arxiv.org/abs/2609.22462 | ok | 23.1% to 91.2% confirmed. The "2 cm inflation" and "buffer absorbs extrinsic drift" claims are snippet-only and unverified. |
| Multi-Link Safety Filtering | https://arxiv.org/abs/2609.40007 | ok | Collisions fall from 65.62% to 27.27%. The abstract says "barrier program", not CBF-QP, and gives 2.2 ms p99 on CPU. The future-work claim is snippet-only. |
| Noise-Space Safety Corrector (NSC) | https://arxiv.org/abs/2612.03665 | ok | Under review. The margin sweep is snippet-only. |
| When Delay Meets Drift | https://arxiv.org/abs/2611.02101 | ok | The p3 audit confirmed 4,000 paired episodes, +3.5 pp, +37 pp, and a 33.5 pp contrast (CI 25-43). |
| SafeVLA | https://arxiv.org/abs/2503.03480 | ok | NeurIPS 2025 Spotlight confirmed (p3 audit). |
| LIBERO-Safety | https://arxiv.org/abs/2606.23686 | ok | First author Rongxu Cui. 19,664 demonstrations confirmed. ECCV 2026 not verified. |
| Dean et al., MR-CBF | https://arxiv.org/abs/2010.16001 | ok | The arXiv page lists no venue. CoRL 2020 (PMLR 155) comes from a search listing. |
| Cosner et al., MR-CBF | https://arxiv.org/abs/2104.14030 | ok | No venue listed. |
| Yang, Pappas, Mangharam, Lindemann | https://arxiv.org/abs/2304.00194 | ok | CDC 2023 not re-verified. |
| Jahanshahi & Chen, conformal CBVF | https://arxiv.org/abs/2608.13819 | ok | |
| Gonzales et al., conformal risk control | https://arxiv.org/abs/2603.10392 | ok | |
| Lindemann et al. 2022 | https://arxiv.org/abs/2210.10254 | ok | RA-L venue comes from a snippet. |
| Dixit et al., adaptive CP | https://arxiv.org/abs/2212.00278 | ok | L4DC venue comes from a search result. |
| Latent CBF | https://arxiv.org/abs/2511.18606 | ok | |
| GS-VLA | https://arxiv.org/abs/2608.19066 | ok | The 3 cm/3 deg and 5 cm/5 deg numbers are unverified. Do not quote them. |
| Route-Guided CBF-QP Repair (added) | https://arxiv.org/abs/2611.01713 | ok (abstract) | SafeLIBERO, with AEGIS as baseline. No camera error. |
| Cocheteux et al., conformal online extrinsic calibration (added) | https://arxiv.org/abs/2501.06878 | ok (abstract) | Camera-LiDAR. No safety filter. |
| Huriot et al., learned filters + ACI (added) | https://arxiv.org/abs/2604.18482 | ok (title/search) | Not opened beyond the search title by one auditor. |
| VLA-Arena (added) | https://arxiv.org/abs/2512.22539 | ok (abstract) | Includes camera-pose perturbation. No shield. |
| Yoo et al., RGB-only distilled CBFs (added) | https://arxiv.org/abs/2609.36520 | ok (abstract) | Navigation. |
| X-Safe (added) | https://arxiv.org/abs/2606.22278 | ok (abstract/HTML) | 2 mm inflation matched to the homography calibration error. No collisions in 20 hardware runs. One fixed margin, no sweep. |
| ATOM-CBF (added) | https://arxiv.org/abs/2511.08741 | ok (abstract) | F1Tenth and quadruped. No extrinsics. |
| Rober, Jia, How, learning-based MR-CBF (added) | https://arxiv.org/abs/2608.20467 | ok (abstract) | Double integrator, quadrotor, Go2. |

## Part 2: token correction

All 22 arXiv IDs resolve, and title, first author and year match. The 4 non-arXiv URLs return HTTP 200, but their content was not re-read in the audit round. The lead read them once: the Bajaj README, the dnhacks26 README, the SHIELD PDF, and the G-PSMR MDPI full text.

| Paper | Link | Status | Correction / caveat |
|---|---|---|---|
| FTM/FLA | https://arxiv.org/abs/2512.02902 | ok | Demo count and CVPR 2026 not verified. Say "one-shot". |
| Bajaj, Moved Not Lost | https://github.com/TusharBajaj07/smolvla-appearance-shift | corrected (vs scouting) | It *does* test an oracle KV restore: under clutter, 7% to 80%, 6 tasks x 5 episodes, one seed. Its camera shift is a 2D warp. |
| SHIELD/FAPS (CS224R) | https://cs224r.stanford.edu/projects/pdfs/Tianhui%20Huang%20Jacob%20Lokheen%20Lee%20Daniel%20Contreras-Esquivel%20submission_416191313/main.pdf | ok | Course report, not peer reviewed. |
| SALT | https://arxiv.org/abs/2610.07946 | ok | The ActMAD-on-SmolVLA figure (43.9 to 44.5) is unverified. |
| VLA-ZO | https://arxiv.org/abs/2610.06271 | ok | Its data needs are unverified. |
| G-PSMR | https://www.mdpi.com/1099-4300/28/9/975 | ok | Table numbers come from the lead's read. |
| Homeward | https://arxiv.org/abs/2611.24455 | ok | v1 2026-11-18. |
| AnyCamVLA | https://arxiv.org/abs/2603.05868 | ok | |
| CoRe-VLA | https://arxiv.org/abs/2609.37150 | ok | |
| WA-LQR | https://arxiv.org/abs/2607.14943 | ok | The App. D.1 label-free variant is unverified. |
| DiMaS | https://arxiv.org/abs/2607.14280 | ok | |
| AcT | https://arxiv.org/abs/2410.23054 | ok | |
| FOA | https://arxiv.org/abs/2404.01650 | ok | |
| ActMAD | https://arxiv.org/abs/2211.12870 | ok | |
| Tent | https://arxiv.org/abs/2006.10726 | ok | |
| CORAL | https://arxiv.org/abs/1511.05547 | ok | |
| ADAPT | https://arxiv.org/abs/2508.15568 | ok | |
| LIBERO-Plus | https://arxiv.org/abs/2510.13626 | ok | |
| View collapse | https://arxiv.org/abs/2609.33707 | ok | |
| Blackout vs Freeze | https://arxiv.org/abs/2609.39145 | ok | |
| Scrubbing Visual Cues | https://arxiv.org/abs/2610.10912 | corrected (vs scouting) | The abstract does not name SmolVLA. |
| Do You Know Where Your Camera Is? | https://arxiv.org/abs/2510.02268 | ok | |
| CamVLA | https://arxiv.org/abs/2607.05396 | ok | |
| Ding, viewing-direction probes | https://arxiv.org/abs/2611.19642 | ok | |
| dnhacks26 | https://github.com/mzhao1599/dnhacks26 | ok | Self-reported hackathon repository. Uses simulator labels. |
| WACO / LIBERO-PoseShift (added) | https://arxiv.org/abs/2611.24360 | ok (abstract) | Estimates extrinsic shift from RGB-D and fine-tunes the policy. Narrows the gap. |
| T3R (added) | https://arxiv.org/abs/2611.08413 | ok (abstract) | Training-free token refinement. Not about camera. |

## Part 3: quantisation and safety

| Paper | Link | Status | Correction / caveat |
|---|---|---|---|
| SafeVLA-Bench | https://arxiv.org/abs/2606.00773 | corrected | "27 policy-benchmark entries", not 24 policies. The SmolVLA row and thresholds were confirmed in the v3 HTML. Code is not released. |
| Bysani, Rank-Preserving Threshold-Breaking | https://neurips.cc/virtual/2026/162893 | ok | RoboPAD workshop poster. Weight-only simulated 4-bit. |
| QAIL | https://arxiv.org/abs/2412.01034 | corrected (vs scouting) | 0.06 to 0.74 pedestrian collisions is QAIL's own W4A4 model, not naive PTQ. Driving (CARLA). |
| SimuGuard | https://arxiv.org/abs/2610.41857 | **misdescribed, corrected** | The abstract covers ejection events, flagging of physically implausible motion, replay and solver reruns, a ~2 cm PhysX false contact, and one model going from 89 to 98 of 100. "Objects inside supports", "stuck to gripper" and "650/2000 LIBERO states" are **not** in the abstract and are unverified. |
| When Delay Meets Drift | https://arxiv.org/abs/2611.02101 | ok | Numbers confirmed. |
| Bolla, Detecting Is Not Choosing | https://arxiv.org/abs/2611.29553 | ok | The CoRL workshop and the SmolVLA 83.8 to 98.6 figure are unverified. |
| VLAQuantBench | https://arxiv.org/abs/2609.25376 | ok | The full text should be grepped for physical-robot safety outcomes. |
| LoopQ (Bukhari et al.) | https://arxiv.org/abs/2611.05093 | ok | The 180k episode count was not visible. Name clash with 2611.30178. |
| Quantizing in the Loop | https://arxiv.org/abs/2611.30178 | ok | Cite by authors. |
| QuantVLA | https://arxiv.org/abs/2602.20309 | **wrong-metadata, corrected** | "Accepted to CVPR 2026" (v4 6 Apr 2026), not "submission". |
| DyQ-VLA | https://arxiv.org/abs/2603.07904 | ok | First author Zihao Zheng. |
| Kaya, 4-bit LLM safety | https://arxiv.org/abs/2611.22186 | ok | |
| Hide-and-Seek in Trajectories | https://arxiv.org/abs/2605.30834 | corrected | Evaluates OpenVLA, pi0 and pi0.5, **not SmolVLA**. The abstract does not say "time-varying". |
| LIBERO-Safety (added for p3) | https://arxiv.org/abs/2606.23686 | ok | Contact-force threshold (140 N) is snippet-only. Code released. |
| QVLA 2602.03782 | https://arxiv.org/abs/2602.03782 | snippet-only | Not opened. Not used. |
| Safety Is Not Free (NeurIPS 2026) | https://neurips.cc/virtual/2026/165004 | snippet-only | Not opened. Not used. |

## Part 4: fixed-point shield on FPGA

| Paper | Link | Status | Correction / caveat |
|---|---|---|---|
| JdeRobot FPGA-robotics | https://github.com/JdeRobot/FPGA-robotics | ok | |
| Machado et al. 2023 | https://doi.org/10.1016/j.micpro.2023.104974 | ok | Vol. 103, art. 104974. Open access in the URJC repository (CC BY-NC-ND 4.0). |
| Duarte et al. 2018 (hls4ml) | https://arxiv.org/abs/1804.06913 | ok | |
| Fahim et al. 2021 | https://arxiv.org/abs/2103.05579 | ok | |
| Schulte, Ramhorst et al. 2025 | https://arxiv.org/abs/2512.01463 | ok | The author count of 53 was not re-checked. |
| Govorkova et al. | https://arxiv.org/abs/2108.03986 | ok | |
| Jerez et al. 2014 | https://arxiv.org/abs/1303.1090 | ok | |
| OSQP | https://arxiv.org/abs/1711.08013 | ok | DOI 10.1007/s12532-020-00179-2. |
| RSQP | https://stanford.edu/~boyd/papers/rsqp.html | ok | Board names not confirmed. |
| Zhang et al. ZCU102 ADMM+PCG | https://arxiv.org/abs/2507.16177 | ok | Speedups of 2.89x (i7), 5.62x (A57) and 1.56x (GPU). Autonomous driving. |
| ReLU-QP | https://arxiv.org/abs/2311.18056 | ok | |
| MOBY-DIC2 | https://heemels.tue.nl/content/papers/RavOli_TCST23a.pdf | ok | TCST 31(6) 2023, pp. 2871-2878. 240 ns explicit against 30 us implicit (buck converter). |
| Explicit CBF filters, resource-aware | https://arxiv.org/abs/2512.10118 | **wrong-metadata, corrected** | Authors: Mestres, Mousavi, Ong, Yang, Das, Burdick, Ames. v1 10 Dec 2025, v2 21 Apr 2026. |
| Brunke et al. 2024 | https://arxiv.org/abs/2404.12329 | ok | Confirmed only from search titles and snippets in the audit. |
| Kresse & Lampert | https://arxiv.org/abs/2511.07046 | ok | v4 8 Jun 2026. |
| EdgeDAE | https://arxiv.org/abs/2610.00311 | ok | Octo-Small -52.5%, Octo-Base -38.7%. |
| Multi-Link (shared with p1) | https://arxiv.org/abs/2609.40007 | ok | |
| Mousavi et al., explicit CBF linear (added) | https://arxiv.org/abs/2604.04235 | ok (abstract) | |
| Embedded multirotor safety filter 2504.15850 | https://arxiv.org/abs/2504.15850 | snippet-only | Not used. |

## Excluded (not verified)
- RoboCulture 2505.14941, VersaCamVLA 2610.12451, G3VLA 2606.24472, PCP 2612.06518, BaFTA 2406.11309, EaqVLA 2505.21567, Omega-QVLA, DA-PTQ.
- Bemporad et al. IFAC 2014, Aster EMSOFT 2023, the Iowa State Zynq ADMM-MPC paper, and the Gersnoviez/Brox/Baturone and Johansen explicit-MPC hardware papers.

## Limits
- Searches covered web search and the arXiv API only. They did not cover Google Scholar, OpenReview or Semantic Scholar citation crawls.
- Almost all checks were abstract-level. This is not proof that no closer prior work exists.
