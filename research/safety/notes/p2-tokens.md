# Part 2 notes: label-free, training-free image-token correction under camera shift (2026-12-07)

## What was read
- **Scouting:** the scout-mech-interp report, sections B, C, D and Q2.
- **Sources:** 25, all opened once. Most were arXiv abstracts. Also read:
  - the G-PSMR MDPI full text
  - the Bajaj and dnhacks26 READMEs
  - the SHIELD PDF, with its text extracted locally
- **Audit:** all arXiv IDs resolve and their metadata matches. Two competitors were added: WACO (2611.24360) and T3R (2611.08413).

## Corrections to the scouting report
- **Bajaj did test an oracle KV restore:** under clutter, LIBERO-Object went from 7% to 80% (6 tasks x 5 episodes, 1 seed). Its camera shift is a 2D warp.
- **Gerigk et al. 2610.10912:** the abstract does not name SmolVLA.
- **FTM:** the demo count is not stated in the abstract.

## Landscape
1. **Re-render outside the model:** Homeward, AnyCamVLA, CoRe-VLA, GS-VLA. They are training-free but need heavy 3D or NVS models. Homeward's pi0.5 result (76.5% to 95.1%) is the bar any internal method has to meet.
2. **Learned fixes:** FTM/FLA, CamVLA, Plucker conditioning (Jiang et al., which includes SmolVLA), task scrubbing, and WACO (RGB-D extrinsic estimate plus fine-tuning).
3. **VLA test-time adaptation:** SALT, VLA-ZO and dnhacks26. None is closed-form and label-free at the vision-token site.
4. **Steering:** AcT, DiMaS, WA-LQR (world action models only) and G-PSMR (null on camera in its blind test). SHIELD found that correction on the expert side fails for viewpoint, and names SigLIP-output injection as its next step.
5. **Feature-statistics TTA:** Tent, ActMAD, CORAL, FOA (8-bit ViT) and ADAPT.
6. **Camera-pose probes:** nothing exists on VLA latents. Ding 2026 covers frozen vision models only.

## Open
- **Closed-form label-free correction:** fit at the SigLIP/connector output or the expert image-token K/V, under a real 3D orbit, against an oracle ceiling and FTM.
- **Safety outcomes after correction:** collisions, contact and placement error.
- **Probes of camera pose in VLA latents:** these could become a label-free extrinsic-error estimator feeding the Part 1 margin.

## Constraint
Every step loads SmolVLA, so nothing runs until the fine-tune and quantisation nights are clear.
