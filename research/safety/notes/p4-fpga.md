# Part 4 notes: fixed-point shield and failure alarm on FPGA (2026-12-07)

## JdeRobot FPGA-robotics (checked on its GitHub page)
- **What it is:** a Verilog library with Icestudio blocks for vision-based robots on open FPGAs: Alhambra II, ULX3S and Nexys4.
- **Simulation:** Verilator, C/C++, Gazebo/ROS.
- **Licences:** GPL-3.0+, CERN-OHL-S-2.0, CC-BY-SA-4.0.
- **Contents:** no ML and no safety content.
- **Paper:** Machado et al., Microprocessors and Microsystems 103 (2023) 104974. It is open access in the URJC repository.
- **Natural tie-in:** a fixed-point safety block (shield or alarm) as a new module type.
- **Toolchain mismatch:** this library uses the open yosys/nextpnr flow, and our work uses Vitis HLS / hls4ml. This needs a decision.

## hls4ml (docs status and setup pages)
- **Layers:** MLP, Conv1D/2D, RNN/LSTM/GRU, GarNet, EinsumDense, and multi-head attention (experimental).
- **Frontends:** Keras with QKeras/HGQ, PyTorch, (Q)ONNX.
- **Simulation and synthesis:** `compile()` links a C simulation into Python and needs a C++11 compiler. The docs warn about clang header problems on macOS. Synthesis needs Vitis, which runs on Linux only.
- **No QP layer.** The shield must take one of three forms:
  - explicit (2512.10118 Mestres et al.; 2604.04235 Mousavi et al.)
  - ADMM unrolled as a ReLU network (ReLU-QP)
  - plain HLS C++ with ap_fixed

## Lineage
- **Fixed-point QP/MPC on FPGA:** Jerez 2014 (which already analyses fixed-point error), MOBY-DIC2, RSQP, and Zhang et al. (ZCU102).
- **Integer controllers on Artix-7:** Kresse & Lampert.
- **VLA expert on FPGA, with no safety layer:** EdgeDAE.
- **hls4ml anomaly alarm analogue:** Govorkova et al.

## Gap
No work found puts a VLA shield or failure alarm in fixed point on FPGA. None measures how word length changes intervene decisions or violations. None budgets fixed-point error together with camera error. A bare "first CBF on FPGA" claim is risky.

## Corrections
- 2512.10118: authors are Mestres, Mousavi, Ong, Yang, Das, Burdick, Ames.
- MOBY-DIC2: TCST 31(6) 2023.

## Excluded (unreadable or not opened)
- Bemporad IFAC 2014
- Aster EMSOFT 2023
- Iowa State Zynq ADMM-MPC
- Gersnoviez/Brox/Baturone and Johansen explicit MPC
