# Quantisation fidelity pilot: SmolVLA-LIBERO, simulated int8 and int4

How far each quantisation arm moves SmolVLA's actions from the unquantised policy, measured open loop on
recorded observations, plus one smoke episode per study arm from the study's run commit, for scheduling. This
is a pilot (157 frames from 6 episodes), not the sweep. Numbers are in `fidelity.json` and `runsha/`.
Machine: MacBook Air M4, 16 GB, macOS 27.2, MPS, lerobot 0.7.0, torch 2.15.0.

Commits (each arm's own commit is in `fidelity.json`):

- quantiser: `2d2f23a`
- frames recorded at `ac739ca`
- main arms replayed at `601a32a` (fp32) and `bfcf55a` (the rest)
- int4 ablation replayed at `b63b7f2` and `9c68041`

Nothing between these commits changes how an arm computes. Three arms were saved with `dirty_code`: w8a8t
and w8a8p2 while `scripts/quant_smoke.sh` was still untracked, and w4:vision while the review fixes of
`9c68041`, which change no numbers, were uncommitted.

## Summary

- **int8 weights barely move the actions.** With w8, the relative MSE of the 50-step action chunk is
  2.5e-3. Changing only the flow-matching noise moves the chunk by 0.50. The executed (first) action moves
  by a median of 0.013 at most in any dimension, and the gripper sign never flips.
- **int8 activations add about 6x that error.** w8a8 with one scale per token gives 1.6e-2. With one
  scale per tensor, w8a8t gives 0.17, 11x worse than per token: some activation channels are much larger
  than the rest. Power-of-two (fixed-point) scales, w8a8p2, give 3.8e-2.
- **Per-channel int4 is harsh.** w4 gives 0.39 and w4a8 0.41, close to the noise-only 0.50. The gripper
  sign flips on 11 of 157 frames, as often as when the noise changes. The damage comes from int4 in the
  vision encoder (0.216 alone) and in the LLM (0.216 alone); the action expert at int4 gives 0.023.
  Groups of 32 inputs per scale (w4g32) cut this to 0.105.
- **The float32 compute path changes nothing.** fp32lin runs every quantised layer's float32 code path
  without rounding, and gives the fp32 chunks bit for bit on 157/157 frames. So does fp32 replayed in a
  fresh process. MPS is deterministic here, and every deviation above comes from the rounding.
- **These are simulated integers.** Latency and memory are the simulation's own: the float32 copies of the
  weights make it larger and slower than the bf16 reference, not smaller. Storage at the arm's bit width
  is computed, not measured: 1071 MB (bf16, as loaded) -> 579 MB (int8) -> 336 MB (int4 per channel),
  or 365 MB (int4, groups of 32).
- **In episodes, the study's quantised arms are 1.70× slower per step.** w8a8 and w4g32a8 take 847-851 ms
  per step against fp32's 499 ms. At that speed, the pre-registered queue needs about 7 nights instead of
  5 (see "The study's run commit").
- **Shifted frames (open loop, not a test):** the error per group follows the noise-only yardstick. All
  arms deviate most on the lighting-shifted frames, which are also the frames where the noise alone moves
  the actions most. With 2 episodes per group, this says nothing yet about robustness. The sweep is for that.

## What is quantised

`atlas/quantize.py` (module docstring: the exact rules). In short:

- **Quantised:** every `nn.Linear` and `nn.Conv2d` that SmolVLA executes, 527 layers holding 509.3 M
  weights:

  | component | layers | weights |
  |---|---|---|
  | vision encoder (patch-embedding Conv2d + 12 layers × 6) | 73 | 85.5 M |
  | connector | 1 | 11.8 M |
  | LLM (32 layers × 7) | 224 | 314.6 M |
  | action expert (32 layers × 7) | 224 | 96.7 M |
  | heads (state/action/time projections) | 5 | 0.75 M |

- **Weights:** symmetric, with no zero point and one scale per output channel (`gN`: one per group of N
  inputs). Codes run from -127 to 127 (int8) or -7 to 7 (int4), rounded half to even. Computed once, on
  the CPU in float32.
- **Activations (`a8`):** the input of every quantised layer. Dynamic: the scale comes from the input itself,
  with no calibration. One scale per token (`t`: per tensor). The patch Conv2d's input (the pixels)
  always gets one scale per image.
- **Left as loaded:**
  - embeddings: 48.1 M
  - norms: 0.13 M
  - biases: 0.09 M
  - the attention score and value products, softmax, rotary embeddings and the KV cache
  - the time embedding, the noise and the Euler steps
  - lm_head: 47.3 M (in the checkpoint, never executed)
- **The arm named "fp32" is the checkpoint as lerobot runs it.** SmolVLA-LIBERO's VLM and action expert are
  stored and run in **bf16**; only the heads and the expert's cross-attention k/v projections are float32.
  `fp32` is the label of the unquantised arm, not its dtype.
- **Quantised layers run in float32.** A quantised layer's matmul runs in float32 on the exact grid values,
  then its output is cast back to the layer's dtype. That is what an integer layer computes, to float32
  precision. The control arm `fp32lin` shows that this path, without rounding, reproduces the bf16
  reference exactly.

## Method

- **Frames** (`scripts/quant_fidelity.py record`): the fp32 policy ran 6 episodes of LIBERO-Spatial task 0,
  at most 120 steps each. Initial states 40-41 and seeds 50040-50041 are used by no sweep. The batch the
  policy was given was kept every 3 steps, at most 30 per episode, 157 frames in all:

  | group | factor and level | initial state | steps | frames | success |
  |---|---|---|---|---|---|
  | nominal | lighting 1.0 (stock) | 40 | 74 | 25 | yes |
  | nominal | lighting 1.0 (stock) | 41 | 70 | 24 | yes |
  | camera | +30° | 40 | 120 | 30 | no |
  | camera | -30° | 41 | 71 | 24 | yes |
  | lighting | 0.15× | 40 | 120 | 30 | no |
  | lighting | 1.6× | 41 | 71 | 24 | yes |

  Images were kept as uint8, and the round trip back to the float tensor is bit-exact (checked per frame).
- **Replay** (`arm ARM`, one process per arm): `predict_action_chunk` on every frame. Frame i always uses
  the noise `torch.randn(1, 50, 32)` from seed 777000 + i, so two arms differ only by the arm.
- **Metrics** (`report`), comparing each arm's chunks (50 × 7) with fp32's:
  - in the policy's normalised output space: relative MSE (sum of squared differences / sum of squares of
    fp32) and cosine similarity per frame
  - after the postprocessor, in the units sent to LIBERO: the largest absolute difference in the first
    action, which is the one executed (n_action_steps = 1), and gripper sign flips in it
- **Latency:** the median per chunk, excluding the first 3 calls.

## Results (all 157 frames)

| arm | rel. MSE | nominal | camera | lighting | cosine (median) | first action max abs diff, median / p95 | gripper flips | ms per chunk | storage MB |
|---|---|---|---|---|---|---|---|---|---|
| fp32, fresh process | 0 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | 604 | 1071 |
| fp32lin (control) | 0 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | 556 | 1071 |
| fp32, other noise (yardstick) | 0.498 | 0.461 | 0.478 | 0.560 | 0.782 | 0.254 / 1.966 | 11 | 552 | 1071 |
| **w8** | 2.51e-3 | 2.23e-3 | 2.84e-3 | 2.43e-3 | 0.9996 | 0.013 / 0.033 | 0 | 717 | 579 |
| **w8a8** | 1.60e-2 | 1.49e-2 | 1.36e-2 | 1.99e-2 | 0.9963 | 0.026 / 0.129 | 1 | 1041 | 579 |
| w8a8p2 (pow-2 scales) | 3.76e-2 | 3.34e-2 | 2.84e-2 | 5.24e-2 | 0.9898 | 0.049 / 0.225 | 2 | 1037 | 579 |
| w8a8t (per-tensor act.) | 0.173 | 0.142 | 0.154 | 0.228 | 0.9388 | 0.131 / 0.721 | 4 | 949 | 579 |
| w4g32 | 0.105 | 0.079 | 0.101 | 0.136 | 0.9581 | 0.117 / 0.652 | 8 | 781 | 365 |
| **w4** | 0.394 | 0.317 | 0.340 | 0.537 | 0.8256 | 0.280 / 1.857 | 11 | 740 | 336 |
| **w4a8** | 0.408 | 0.330 | 0.363 | 0.541 | 0.8155 | 0.283 / 1.923 | 11 | 1032 | 336 |

- **Relative MSE** is in the normalised action space. The nominal, camera and lighting columns are per
  group (49 / 54 / 54 frames).
- **First action max abs diff** is in LIBERO's units. For scale, the mean |action| per dimension of fp32 on
  these frames is 0.49, 0.20, 0.49, 0.03, 0.04, 0.03 (dx dy dz droll dpitch dyaw) and 1.0 (gripper).
- **ms per chunk** is the simulation on MPS. Every quantised arm holds float32 copies of the quantised
  weights: 3.15 GB allocated on MPS against 1.18 GB for fp32.
- **Storage** is arithmetic: the executed parameters, quantised weights at the arm's bit width plus one
  16-bit scale per channel or group.

## Which component makes int4 harsh

Each row puts only that component at per-channel int4 and keeps the rest as loaded:

| int4 only in | layers | weights | rel. MSE | nominal | camera | lighting | first action max abs diff, median / p95 | gripper flips |
|---|---|---|---|---|---|---|---|---|
| vision encoder | 73 | 85.5 M | 0.216 | 0.158 | 0.193 | 0.303 | 0.169 / 1.658 | 9 |
| LLM | 224 | 314.6 M | 0.216 | 0.180 | 0.193 | 0.280 | 0.212 / 0.774 | 5 |
| action expert | 224 | 96.7 M | 0.023 | 0.018 | 0.026 | 0.026 | 0.062 / 0.115 | 1 |
| heads | 5 | 0.75 M | 0.010 | 0.010 | 0.011 | 0.010 | 0.044 / 0.137 | 3 |
| connector | 1 | 11.8 M | 0.004 | 0.002 | 0.004 | 0.005 | 0.013 / 0.045 | 1 |
| all (w4) | 527 | 509.3 M | 0.394 | 0.317 | 0.340 | 0.537 | 0.280 / 1.857 | 11 |
| all, groups of 32 (w4g32) | 527 | 509.3 M | 0.105 | 0.079 | 0.101 | 0.136 | 0.117 / 0.652 | 8 |
| all, groups of 32, int8 activations (w4g32a8) | 527 | 509.3 M | 0.111 | 0.079 | 0.107 | 0.147 | 0.120 / 0.596 | 7 |

- **The damage is in the VLM.** The vision encoder and the LLM each contribute about half; the action
  expert, the heads and the connector tolerate int4.
- **Vision errors reach the gripper.** int4 in the vision encoder alone flips the gripper sign on 9 frames,
  close to the full w4's 11. It also has the largest p95 first-action error (1.66).
- **Groups of 32 recover most of the loss.** w4g32 gives 0.105 for 29 MB more storage. Adding int8
  activations (w4g32a8) costs little on top of it.

## Smoke episodes (seconds per episode, for scheduling)

PREREG section 15's smoke test of the frozen checkout, plus stock fp32. One episode per arm, all on the same
cell outside the study: layout 45, lighting 1.0, seed 50045. Each ran through `scripts/overnight.sh run now`
as `qr_chain.sh` calls it (`HF_HUB_OFFLINE=1`, `PYTHONPATH` = the checkout, `REPEATS=1`), under `nice -n 15`,
one at a time, on 2026-12-08 from 22:38 to 22:54, from the run commit `e43ad45` (clean).
Only exit codes and timings were read, not success (`runsha/smoke.json`, `runsha/smoke.log`).

| arm | policy | exit | steps | s per episode | ms per step (median) | ms per policy call | per step vs fp32 | process overhead s |
|---|---|---|---|---|---|---|---|---|
| fp32 | stock | 0 | 280 | 145.3 | 499 | 475 | 1 | 14.7 |
| w8a8 | stock | 0 | 280 | 247.8 | 847 | 821 | **1.70×** | 14.2 |
| w4g32a8 | stock | 0 | 104 | 94.9 | 851 | 827 | **1.71×** | 14.1 |
| fp32lin | stock | 0 | 280 | 187.7 | 635 | 609 | 1.27× | 12.3 |
| fp32 | render (fine-tuned) | 0 | 280 | 164.1 | 533 | 508 | 1.07× | 11.9 |

- **What sets the time is the step, not the run.** SmolVLA is called at every step (n_action_steps 1). The
  quantised arms' float32 matmuls make each step 1.70× slower. Loading, quantising and post-processing add
  12-15 s per process for every arm. PREREG section 8 assumed instead about 30 s per run and no per-step
  cost.
- **A 280-step failure takes 248 s quantised.** That is longer than `run_sweep.py`'s 240 s reserve, so a
  quantised episode started just before the reserve can end a few seconds after the stop time (PREREG
  section 9 already says so).
- **fp32lin reproduces fp32 in closed loop.** On the same cell, the fp32lin episode's `poses.npy` and
  actions are byte-identical to fp32's over all 280 steps (`analyze_quant.py --repro`,
  `runsha/smoke_compare.txt`). The w8a8 and w4g32a8 episodes differ from fp32's, as they should.
- **`overnight.sh` post-processing fails in a clean checkout, and nothing else does.** Every run logged
  "post-processing had errors" for two reasons:
  - `summarize.py --viewer` needs `viewer/node_modules` (meshoptimizer), which a fresh worktree lacks;
  - `levels_strip.py` draws layout 0 by default and raises IndexError on a run without it.

  `summary.json` and the plots are still written, the exit code is 0, and the analysis reads only
  `episodes.jsonl`. For the study, this means the viewer data and the level strips are missing for most runs.

## The study's run commit (RUNSHA)

- **RUNSHA `e43ad45d2541fab3162e83e5209b3c6e4e2b28bd`**, branch `MatiiiBL/qr-run`. It is this branch at
  `ddd3f2c` plus a merge of tag `prereg-v1` (`3341f78`), which brings `qr_chain.sh`, `analyze_quant.py`,
  `failure_modes.py`, the extension scripts and the pre-registration. The merge had no conflicts: prereg-v1
  only adds files, and none of them is touched here. PREREG.md and PREREG_EXTENSION.md are as tagged.
- **Tests:** the full suite passes at RUNSHA (440 passed, 2 skipped, 1 xfailed).
- **Clean checkout:** `/Users/matias/orca/workspaces/vla-atlas/qr-run-e43ad45`, created with
  `git worktree add --detach` at RUNSHA. Its `.venv` is a symlink to the project venv (scope-and-slice's).
  `qr_chain.sh`'s own checks pass: the code is clean, and `parse_arm` accepts w8a8, w4g32a8 and fp32lin.
- **It contains `c2b58b6` and computes the arms as `bfcf55a` does.** `atlas/quantize.py` differs from
  `bfcf55a`'s only in three ways: two docstring corrections, the refusal of a module that already has its own
  `forward`, and `policy._qr_spec` being set before the layers rather than after. These were checked bit for
  bit on the CPU with the test suite's toy SmolVLA (`runsha/arith/`): `fake_quant_weight` matched on 40
  cases and `fake_quant_act` on 12. For 10 arms (w8, w4, w8a8, w4a8, w4g8a8, w8a8t, w8a8p2, fp32lin,
  w4:expert, fp32), the state dict, every buffer, the report and all 41 layers' outputs are identical. The
  real-policy check is under Verification.
- **Reuse check (queue step 0, PREREG sections 4 and 15): passed for both policies.**
  - **How it ran:** from the checkout, with section 15's four commands, under `nice -n 15`, one process at a
    time, on 2026-12-08 from 23:24 to 23:43 (12 episodes). All four `overnight.sh` runs exited 0. Each
    run.json records commit `e43ad45`, clean, with no quant key.
  - **Results:** every shared cell is byte-identical in `poses.npy`, and identical in the stored actions, to
    the fine-tune evaluation's run:

    | pair | cells (camera 0° and +30°) | identical |
    |---|---|---|
    | qr-repro-stockA / camft-stock-a | layouts 20, 21, 22 | 6 of 6 |
    | qr-repro-stockB / camft-stock-b | layout 30 | 2 of 2 |
    | qr-repro-renderA / camft-render-a | layout 20 | 2 of 2 |
    | qr-repro-renderB / camft-render-b | layout 30 | 2 of 2 |

    So stock passes on 8 of 8 cells and `render` on 4 of 4.
  - **Two independent checks agree:** `analyze_quant.py --repro` (`runsha/reuse/`) and a per-cell sha256
    comparison (`runsha/reuse_cells.py`, `runsha/reuse_cells.json`).
  - **Blinding:** no success, step count or per-cell time was read. The runs are complete, so the chain
    skips them.
  - **Process-check workaround:** `overnight.sh` waits on a plain `pgrep -f`. Another agent's waiter shell
    (sleeping until Wed 08:00) has `lerobot_eval` and `lerobot-eval` in its command line, as PREREG section
    9 warns. So the smoke and the reuse check ran with `runsha/pgrep-python` first on PATH: a pgrep that
    reports only Python processes. `overnight.sh` itself ran unchanged.
- **Dry run for Thu Dec 10 22:00 to Fri Dec 11 07:30** (`QR_DRY=1`, `runsha/dry_run.txt`): 70 runs,
  1,816 episodes unflagged, as in PREREG section 8. Filled with the measured speeds (`runsha/fit_nights.py`):
  - **Model:** PREREG section 8's seconds per fp32 episode at each level (89 s at 0°, 117 s at +20° and
    +30°), times each arm's measured seconds per step over fp32's, plus 2 s between episodes and the
    measured overhead per process. It also applies the chain's stop rules: no run starts in the last
    10 min, and no episode in the last 240 s.
  - **Night 1:** the reuse check is skipped as complete, then:

    | run | time | episodes |
    |---|---|---|
    | qr-camA-w8a8 | 22:00-01:05 | 60 |
    | qr-camA-w4g32a8 | 01:05-04:12 | 60 |
    | qr-camB1-ref, -w8a8, -w4g32a8 | 04:12-06:13 | 45 |
    | qr-camB2-ref, -w4g32a8 | 06:13-07:27 | 30 |

    That is 195 episodes, ending about 07:27. qr-camB2-w8a8 has under 10 min left and does not start.
    Everything the chain starts ends by about 07:30. A quantised failure that starts just before the
    reserve can overrun by a few seconds.
  - **Nights to each stage, measured speed vs PREREG's 1.0×** (nights from Thu Dec 10):

    | stage | complete after |
    |---|---|
    | block sets A + B and the determinism check | night 2 (Fri Dec 11), not night 1 |
    | + C | Sun Dec 13 |
    | + D | Mon Dec 14 |
    | lighting | Tue Dec 15 |
    | planned queue | **night 7 (Wed Dec 16)**, not night 5 (Mon Dec 14) |
    | extension E | night 9 (Fri Dec 18) |

    The same simulator at fp32 speed for every arm reproduces PREREG's 1.0× table: the planned queue is
    done after the 5th night.
  - **Caveat:** these are expected values at the reference's success rates. A quantised arm that fails more
    often runs longer.

## Is torchao an option on MPS?

No, measured on a toy stack of Linear layers (960 -> 2560 -> 960 -> 960, bf16 and fp32). torchao 0.18.0
went into an isolated directory, not the shared venv; its macOS wheel has no compiled kernels. Scripts and
raw output are in `torchao/`.

| torchao config | on MPS | latency vs unquantised |
|---|---|---|
| `Int8WeightOnlyConfig` | runs; int8 storage, but the weight is cast back to bf16 every call | 1.5× (bf16), 1.7× (fp32) |
| `Int4WeightOnlyConfig` (all packings) | fails (needs mslk / CUDA / CPU-only formats) | – |
| `IntxWeightOnlyConfig` int4 g32 | runs, but dequantises the whole weight per call (fake-quant inside) | 2.7× |
| `Int8DynamicActivationInt8WeightConfig` | correct, but the int8 matmul runs in int32 on MPS and the activation path syncs to the CPU | **46-56×** |
| W4A8 (`Int8DynamicActivationIntxWeightConfig`) | fake-quant inside | 3.8× |
| `UIntxWeightOnlyConfig` (MPS kernels) | fails: needs a source build with `TORCHAO_BUILD_EXPERIMENTAL_MPS=1` | – |

PyTorch's own `aten._weight_int8pack_mm` (int8 weight-only, 1.1-1.2×) and `aten._int_mm` (W8A8, 1.7-2.3×) do
run on MPS. They are the only real-integer paths close to bf16 speed, if latency on this Mac ever matters.
For the study, simulated quantisation is the transparent choice: the rounding is exactly specified and
identical on every platform, and an FPGA would not run these kernels anyway.

## Verification

Two adversarial verifiers ran. Each was an Opus subagent at xhigh effort, briefed to refute rather than
confirm. The second ran on the frozen checkout `e43ad45` on 2026-12-08 from 23:13 to 23:24. It used
11 minutes of policy time, one process at a time, on both the stock and the fine-tuned (`render`) policy.
The first ran on 2026-12-07 against this branch, on the stock policy only. Scripts and JSON outputs are in
`verification/` (Dec 8) and `verification/dec7/`.

Before trusting its probe, the Dec 8 verifier tested it on a small CPU model against two deliberately
broken copies of the quantiser: one with the activation scale on the wrong axis, one using floor instead
of round. The probe flagged both.

| claim | verdict | what decides it |
|---|---|---|
| The fp32 path is bit-identical to the code before the quantiser | **confirmed** | One episode three ways: base `220c220`, the checkout with no flag, and the checkout with `--quant fp32` (lighting 1.0, layout 0, seed 1000). All three ran 101 steps with the same outcome. `poses.npy` and `agentview.mp4` are byte-identical, and so are the actions. run.json matches apart from the run ID and has no quant keys. `atlas.quantize` is never imported. (`out/C2_compare.json`) |
| The quantiser changes exactly what it claims | **confirmed**, with one correction to the wording | See below |
| The run commit computes what `bfcf55a` computed | **confirmed** | On both policies, for fp32lin, w8a8 and w4g32a8, the two versions produce identical `_qr_weight` buffers and `.weight` in all 527 layers, and bit-identical chunks on 4 frames with fixed noise (`out/P_*.json`) |
| Quantised arms are deterministic | **confirmed** | In a fresh process, w8a8 and w4g32a8 gave bit-identical chunks (4 frames, max difference 0) and all 527 weight hashes, on both policies (`out/C3_*.json`) |

What "changes exactly what it claims" covers, on both policies:

- **Which layers:** exactly the 527 documented ones (vision 73, connector 1, LLM 224, expert 224,
  heads 5), as reported. Only these get their own forward, lm_head is never called, and no global torch
  function is patched.
- **What stays as loaded:** biases (103 entries), norms (155), the embeddings and lm_head are bitwise
  unchanged. State-dict keys and dtypes are unchanged.
- **The correction:** the values of the 527 target `.weight` entries do change for the rounding arms (w8,
  w8a8, w4g32a8). They are overwritten with the quantised values, rounded to bf16 in the bf16 layers, as
  `atlas/quantize.py`'s `_quantize_module` says. Only fp32 and fp32lin leave every value as it was.
- **Weights:** the effective weights match the verifier's own numpy implementation of the documented rules
  bit for bit in all 527 layers. The 490 bf16 layers use `_qr_weight`; the 37 float32 layers have no buffer
  and their `.weight` holds the value.
  - w8a8: at most 238 values per channel, codes up to ±127.
  - w4g32a8: at most 15 values per group of 32, codes up to ±7.
  - Every nonzero channel or group reaches the full code.
- **Activations:** checked on a real forward pass of 2,653 layer calls.
  - Every target is called. Every a8 call rounds its input exactly once, inside its own layer, and nowhere
    else.
  - Inputs and outputs equal the verifier's recomputation bit for bit.
  - Unique values per token: at most 251 (stock) and 250 (fine-tuned). The patch conv sees one image per
    call, with at most 243 values.
  - A policy assembled from the verifier's own implementation gives bit-identical chunks.
- **Weight-only (w8):** no activation is rounded.
- **fp32:** nothing changes at all, including module and policy attributes.
- **fp32lin:** it runs the float32 path without rounding. On MPS that path gives exactly the bf16 path's
  result: all 2,653 layer outputs and the chunks equal fp32's bit for bit on both policies. In the closed
  loop, the smoke episodes above are byte-identical too. **On this machine the fp32lin control measures
  exactly zero by construction.** In the study it reproduces the reference; it does not separate a compute
  path effect.

The Dec 7 verifier, on this branch and the stock policy, confirmed the 527 targets for w8, w4, w4g32, w8a8,
w4a8 and w4:expert. It measured at most 238 (int8) and 15 (int4) unique values per channel or group, found
fp32 touched nothing, and found MPS rounding half to even exactly as the CPU does. Its review findings were
fixed in `9c68041`.

## Reproduce

```sh
PYTHONPATH=. nice -n 15 .venv/bin/python scripts/quant_fidelity.py record --stop-by 21:30
PYTHONPATH=. nice -n 15 .venv/bin/python scripts/quant_fidelity.py all --stop-by 21:30 \
    --arms fp32 fp32-repeat fp32-noise1 fp32lin w8 w4 w8a8 w4a8 w4g32 w8a8t w8a8p2 \
           w4:vision w4:connector w4:llm w4:expert w4:heads w4g32a8
# from the checkout at RUNSHA (runsha/: the smoke test, the reuse check, the byte comparison, the night fit)
CK=<checkout> bash results/quantization/runsha/smoke_runsha.sh
CK=<checkout> bash results/quantization/runsha/reuse_check.sh
QR_DRY=1 <checkout>/scripts/qr_chain.sh "2026-12-10 22:00" "2026-12-11 07:30" | grep episodes \
  | python3 results/quantization/runsha/fit_nights.py --speeds results/quantization/runsha/speeds.json \
      --done qr-repro-stockA qr-repro-stockB qr-repro-renderA qr-repro-renderB
```

The two shell scripts hard-code this machine's paths, including `runsha/pgrep-python`'s place in the
scratchpad.

Frames, chunks and logs: `~/vla-atlas-data/quantization/fidelity/` (frames.pt 122 MB). Smoke runs:
`~/vla-atlas-data/runs/qr-smoke-*`; reuse-check runs: `qr-repro-*`.
