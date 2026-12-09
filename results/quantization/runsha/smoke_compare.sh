#!/bin/bash
# Closed-loop byte comparison of the smoke episodes against fp32 (same cell, seed 50045): fp32lin must be
# byte-identical, the quantised arms need not be. Prints counts only.
cd /Users/matias/orca/workspaces/vla-atlas/qr-run-e43ad45 || exit 1
for b in qr-smoke-fp32lin qr-smoke-w8a8 qr-smoke-w4g32a8; do
  .venv/bin/python scripts/analyze_quant.py --repro qr-smoke-fp32 "$b" > /private/tmp/claude-501/s/970826154629/scratchpad/qr_cmp.json
  printf '%s vs qr-smoke-fp32: ' "$b"
  python3 -c 'import json; d=json.load(open("/private/tmp/claude-501/s/970826154629/scratchpad/qr_cmp.json")); print({k: d[k] for k in ("shared", "identical_poses", "identical_actions", "pass")})'
done
shasum -a 256 ~/vla-atlas-data/runs/qr-smoke-fp32/episodes/*/poses.npy ~/vla-atlas-data/runs/qr-smoke-fp32lin/episodes/*/poses.npy | awk '{print substr($1,1,16), $2}'
