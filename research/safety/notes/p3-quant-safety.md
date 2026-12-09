# Part 3 notes: does quantisation make SmolVLA less safe? (2026-12-07)

## What was read
- **Scouting:** wildcards.md sections 1.2, 2.2 and 3.3, plus the Q1 notes in vla-failure-uncertainty.md.
- **Frozen quantisation pre-registration:**
  - qr-prereg PREREG.md (commit 4c839a5, tag prereg-v1).
  - PREREG_EXTENSION.md, which adds E1-E3 in families F-E1..F-E3. E1 already reads poses.npy for the lift split.
- **Reusable keys** in qr-related-work refs.bib: bysani2026rankpreserving, bukhari2026loopq, xu2026vlaquantbench, zhang2026quantvla, shukor2025smolvla, fei2026liberoplus, park2024quantization.

## Gap (not refuted in 3 searches)
No 2025-2026 work measures physical-safety outcomes of a quantised manipulation VLA:
- Bysani measures monitor coverage only.
- SafeVLA-Bench and LIBERO-Safety evaluate full-precision models only.
- VLAQuantBench, LoopQ, Quantizing-in-the-Loop, QuantVLA and DyQ-VLA report success only.

## Corrections applied
- **QAIL:** the collision increase belongs to QAIL's own W4A4 model (CARLA), not naive PTQ.
- **SimuGuard:** misdescribed. Only the ~2 cm PhysX false contact, the ejection flagging and the replay/reruns appear in the abstract. "650/2000 states", "objects inside supports" and "stuck to gripper" are unverified.
- **QuantVLA:** accepted to CVPR 2026.
- **SafeVLA-Bench:** 27 policy-benchmark entries.
- **Hide-and-Seek:** does not evaluate SmolVLA.
- **Name clash:** "LoopQ" names both 2611.05093 and 2611.30178. Cite both by authors.

## Design constraints
- **Analysis order:** do not open per-level quantisation outcomes before the frozen single analysis. Do not edit PREREG.md or PREREG_EXTENSION.md.
- **Separate pre-registration:** Part 3 is a secondary analysis pre-registered on its own (PREREG_SAFETY.md, new Holm family F-S). Commit it and timestamp it before the quantisation analysis runs.
- **Extractor validation:** validate the clause extractor only on fp sweeps (camera1/2, lighting, colour).
- **Contact force:** not logged in the current sweeps. Only kinematic clauses are available.
- **Matched-noise control arm (Kaya 2611.22186):** needs nights. It requires approval.

## To verify before writing
- Grep the VLAQuantBench full text for safety outcomes.
- Check Omega-QVLA and DA-PTQ.
