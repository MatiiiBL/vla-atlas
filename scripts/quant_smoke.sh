#!/bin/bash
# Smoke episodes per quantisation arm, one run_sweep.py process at a time, niced.
# Stock policy: lighting 1.0 (stock scene), initial states 40 and 41, seeds 50040 / 50041 (the fidelity
# recording's nominal episodes). Fine-tuned policy: initial state 40 only, fp32 and w4a8.
set -u
REPO=/Users/matias/orca/workspaces/vla-atlas/qr-quantize
PY=$REPO/.venv/bin/python
FT=$HOME/vla-atlas-data/finetune/runs/render/policy
LOGDIR=$HOME/vla-atlas-data/quantization/smoke
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1
wait_free() {  # another Python process holding a policy (shells that merely mention these names do not count)
  while pgrep -f "run_sweep.py|lerobot|atlas.finetune|quant_fidelity.py" | while read -r p; do
      ps -o command= -p "$p" | head -1 | awk '{print $1}'; done | grep -q "python"; do
    echo "$(date +%T) another policy process is running; waiting 30 s"; sleep 30
  done
}
run() {  # run-id, then extra args
  local id=$1; shift
  if [ "$(date +%H%M)" -ge 2115 ]; then echo "$(date +%T) past 21:15, not starting $id"; return 1; fi
  wait_free
  echo "$(date +%T) start $id"
  nice -n 15 "$PY" scripts/run_sweep.py --run-id "$id" --factor lighting --levels 1.0 --seed-base 50000 \
    --stop-by 21:30 --resume "$@" > "$LOGDIR/$id.log" 2> "$LOGDIR/$id.err"
  echo "$(date +%T) $id exit $?: $(grep -E '^\S+ \[' "$LOGDIR/$id.log" | tail -2 | tr '\n' ' ')"
}
for arm in ${ARMS:-fp32 w8 w4 w8a8 w4a8 w4g32}; do
  run "qr-smoke-$arm" --init-states 40 41 --quant "$arm" || break
done
for arm in ${FT_ARMS:-fp32 w4a8}; do
  run "qr-smoke-ft-$arm" --init-states 40 --quant "$arm" --policy-path "$FT" || break
done
echo "$(date +%T) smoke done"
