#!/bin/bash
# Runs ao_probe.py for all device/dtype combos, each under nice -n 15.
cd /private/tmp/claude-501/s/970826154629/scratchpad/scripts || exit 1
PY=/Users/matias/orca/workspaces/vla-atlas/scope-and-slice/.venv/bin/python
OUT=/private/tmp/claude-501/s/970826154629/scratchpad/out
export PYTHONPATH=/private/tmp/claude-501/s/970826154629/scratchpad/torchao_env
for d in cpu mps; do
  for dt in bf16 fp32; do
    s=$SECONDS
    env -u PYTORCH_ENABLE_MPS_FALLBACK nice -n 15 "$PY" ao_probe.py "$d" "$dt" > "$OUT/${d}_${dt}.txt" 2> "$OUT/${d}_${dt}.err"
    echo "$d $dt rc=$? took $((SECONDS - s))s"
  done
done
s=$SECONDS
PYTORCH_ENABLE_MPS_FALLBACK=1 nice -n 15 "$PY" ao_probe.py mps bf16 > "$OUT/mps_bf16_fallback.txt" 2> "$OUT/mps_bf16_fallback.err"
echo "mps bf16 fallback rc=$? took $((SECONDS - s))s"
for d in cpu mps; do
  for dt in bf16 fp32; do
    s=$SECONDS
    nice -n 15 "$PY" core_probe.py "$d" "$dt" > "$OUT/core_${d}_${dt}.txt" 2> "$OUT/core_${d}_${dt}.err"
    echo "core $d $dt rc=$? took $((SECONDS - s))s"
  done
done
