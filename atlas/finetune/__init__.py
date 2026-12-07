"""Camera-pose fine-tuning of SmolVLA-LIBERO: demos -> renders under rotated cameras -> training -> atlas eval.

Pipeline (each stage resumable, everything large under ~/vla-atlas-data/finetune/, see PLAN.md):
  demos.py   LIBERO's raw HDF5 demos -> per-task NPZ (MuJoCo states + actions, no-op steps removed)
  render.py  replay each demo's states in the atlas env with the policy camera orbited by random angles
  data.py    a torch Dataset over the renders (render augmentation, stock only, or image-space augmentation)
  train.py   a small training loop for SmolVLA on MPS with resumable checkpoints and a stop-by time
"""
