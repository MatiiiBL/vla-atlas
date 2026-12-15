# Part 1 notes: VLA safety shields under camera-extrinsic error (2026-12-07)

Sources: one literature subagent and two adversarial audit subagents. Per-entry status is in `citation_audit.md`.

## What was done
- Read scout-wildcards section 3.2 and its paper list (lines 88-180).
- Opened the arXiv abstract pages of all 17 listed papers.
- Ran standard and extended searches (2025-2026) on conformal and perception-robust CBFs, and on camera-extrinsic error against safety filters.
- The audits added 8 papers: Route-Guided Repair, Cocheteux, Huriot, VLA-Arena, Yoo, X-Safe, ATOM-CBF, Rober.

## Work outside VLAs (the scout's open caveat), now checked
- **Measurement-robust CBFs:** Dean 2020, Cosner 2021, and Rober/Jia/How 2026 (learned robust term).
- **Conformal bounds plus MR-CBF:** Yang, Pappas, Mangharam, Lindemann (CDC 2023). This is the direct template for the calibrated margin.
- **Further conformal CBF work:** conformal CBVF (2608.13819), conformal risk control (2603.10392), and ACI with learned filters (2604.18482).
- **Adaptive OOD margin:** ATOM-CBF (2511.08741), tested on mobile robots and a quadruped only.
- **Conformal bounds on extrinsics:** Cocheteux et al. (2501.06878), camera-LiDAR, with no safety filter.
- **An arm filter with a calibration margin:** X-Safe (2606.22278). It inflates by a single fixed 2 mm margin matched to the homography error, with no sweep. This is the nearest piece of prior evidence.

## Gap (holds on this search, not proof of absence)
No paper measures how a manipulator or VLA shield's violation rate degrades as the extrinsics used for back-projection become wrong. None calibrates a margin to extrinsic error and checks it against a target violation rate. The contribution is measurement plus a calibrated-margin evaluation. The margin method itself is not new.

## Corrections carried into the PROPOSAL
- KNOWS's "43%" is a collision reduction against a latency-heavy baseline, not "beats the oracle".
- The VLPSA 2 cm inflation and "buffer absorbs extrinsic drift" claims are snippet-only.
- The NSC margin sweep, the Multi-Link future-work claim and the GS-VLA cm/deg numbers are snippet-only.

## SafeLIBERO
- Code: github.com/THU-RCSCT/vlsa-aegis, MIT licence. It needs conda Python 3.8.13. The demo script is a placeholder.
- Data: HF THURCSCT/SafeLIBERO, 638 MB, MIT, 50 init states per scenario.
- Structure: 4 suites x 4 tasks x 2 levels.
- Not installed, and the closed-loop integration path is not decided.

## SmolVLA checkpoint coverage
- The local card says `datasets: unknown`.
- The checkpoint has been verified only on libero_spatial in this repo.
- A 1-episode smoke test per suite is needed before the PREREG fixes a suite.

## Prototype (atlas/safety, untracked, uncommitted)
The prototype and its tests are described in PROPOSAL.md, "Shared infrastructure".
