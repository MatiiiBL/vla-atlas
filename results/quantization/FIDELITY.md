# Quantisation fidelity pilot: SmolVLA-LIBERO, simulated int8 and int4

How far each quantisation arm moves SmolVLA's actions from the unquantised policy, measured open loop on
recorded observations, plus smoke episodes per arm for scheduling. This is a pilot (157 frames from 6
episodes, 2 smoke episodes per arm), not the sweep. Numbers are in `fidelity.json`. Machine: MacBook Air M4,
16 GB, macOS 27.2, MPS, lerobot 0.7.0, torch 2.15.0.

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

PENDING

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

PENDING

## Reproduce

```sh
PYTHONPATH=. nice -n 15 .venv/bin/python scripts/quant_fidelity.py record --stop-by 21:30
PYTHONPATH=. nice -n 15 .venv/bin/python scripts/quant_fidelity.py all --stop-by 21:30 \
    --arms fp32 fp32-repeat fp32-noise1 fp32lin w8 w4 w8a8 w4a8 w4g32 w8a8t w8a8p2 \
           w4:vision w4:connector w4:llm w4:expert w4:heads w4g32a8
scripts/quant_smoke.sh   # smoke episodes, one run_sweep.py at a time
PYTHONPATH=. .venv/bin/python scripts/quant_fidelity.py report --smoke qr-smoke-fp32 ...
```

Frames, chunks and logs: `~/vla-atlas-data/quantization/fidelity/` (frames.pt 122 MB). Smoke runs:
`~/vla-atlas-data/runs/qr-smoke-*`.
