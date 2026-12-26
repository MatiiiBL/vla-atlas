#!/bin/bash
# Camera-robust fine-tuning, overnight and resumable. Two stages, one night each:
#
#   STAGE=train  render LIBERO-Spatial demos under orbited cameras (skips what is rendered), then fine-tune
#                SmolVLA with each config in CONFIGS in turn (default configs/finetune/render.yaml; e.g.
#                CONFIGS="configs/finetune/image.yaml configs/finetune/stock.yaml" for the other arms)
#   STAGE=eval   the atlas camera sweep on held-out layouts 20-39 and fresh seeds (base 20000), at
#                -30..+30 degrees, for the stock checkpoint and each fine-tuned policy in EVAL_ARMS,
#                in two halves (layouts 20-29, then 30-39) alternating policies, so a night cut short
#                still leaves complete, paired halves for every policy
#
#   scripts/finetune/overnight.sh start "YYYY-MM-DD HH:MM"   detach; wait until then, run until STOP_BY
#   scripts/finetune/overnight.sh resume                     detach; run now (until STOP_BY if set)
#   scripts/finetune/overnight.sh status | stop
#
# STOP_BY ("YYYY-MM-DD HH:MM") defaults to 07:30 on the day after the start. Nothing starts that might run
# past it: rendering stops between demos, training saves a checkpoint and exports policy/ ~5 min before,
# run_sweep.py starts no episode it might not finish. Every stage resumes where it stopped.
# The wrapper holds `caffeinate -i` (no idle sleep; closing the lid still sleeps the Mac) and waits while any
# other policy process (run_sweep.py, lerobot-eval, atlas.finetune) is running. Nothing is committed.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${VLA_ATLAS_DATA:-$HOME/vla-atlas-data}
STAGE=${STAGE:-train}
CONFIGS=${CONFIGS:-configs/finetune/render.yaml}  # relative to the repo, space-separated
NICE=${NICE:-0}  # 19 for daytime smoke tests
EVAL_ARMS=${EVAL_ARMS:-render}  # fine-tuned runs to evaluate next to the stock checkpoint
LEVELS=${LEVELS:--30 -20 -10 0 10 20 30}
SEED_BASE=${SEED_BASE:-20000}
STOP_BY=${STOP_BY:-}
PY=$REPO/.venv/bin/python
RUNPY=(nice -n "$NICE" "$PY")
FT=$DATA/finetune
WORK=$FT/overnight-$STAGE
LOG=$WORK/overnight.log
ERR=$WORK/overnight.err
PIDF=$WORK/wrapper.pid
case "$STAGE: $EVAL_ARMS " in eval:*" stock "*)
  echo "EVAL_ARMS contains stock, which here is the unmodified checkpoint (always evaluated): the fine-tuned" \
    "stock-view control would be skipped without a word; give it another name" >&2; exit 2 ;;
esac
mkdir -p "$WORK"
export PYTHONPATH=$REPO  # this checkout's atlas/, not another workspace's editable install

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [$STAGE] $*" >> "$LOG"; }
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
epoch() { date -j -f "%Y-%m-%d %H:%M" "$1" +%s 2> /dev/null; }

detach() {  # $1 = "YYYY-MM-DD HH:MM" or now
  if alive; then echo "already running (pid $(cat "$PIDF")); see: $0 status"; exit 1; fi
  if [ "$1" != now ]; then
    local t; t=$(epoch "$1") || { echo "start must be \"YYYY-MM-DD HH:MM\""; exit 2; }
    [ "$t" -gt "$(date +%s)" ] || { echo "$1 is in the past; use 'resume' to start now"; exit 2; }
  fi
  if [ -z "$STOP_BY" ] && [ "$1" != now ]; then
    STOP_BY="$(date -j -v+1d -f "%Y-%m-%d %H:%M" "$1" +%Y-%m-%d) 07:30"
  fi
  STOP_BY=$STOP_BY STAGE=$STAGE CONFIGS=$CONFIGS EVAL_ARMS=$EVAL_ARMS NICE=$NICE nohup "$PY" -c \
    'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    caffeinate -i /bin/bash "$REPO/scripts/finetune/overnight.sh" run "$1" >> "$LOG" 2>> "$ERR" < /dev/null &
  echo $! > "$PIDF"
  echo "detached (pid $!): stage $STAGE, start $1, stop by ${STOP_BY:-none}"
  echo "progress: tail -f $LOG"
}

others() { pgrep -f "scripts/run_sweep.py|lerobot_eval|lerobot-eval|scripts/quant_fidelity.py|-m atlas.finetune.(train|render)" \
  | grep -v "^$$\$" ; }

train_stage() {
  local name stop_ts rc config
  stop_ts=${STOP_BY:+$(epoch "$STOP_BY")}
  if ! ls "$FT/demos/libero_spatial/"*.npz > /dev/null 2>&1; then
    say "extracting demos"
    (cd "$REPO" && uv run --no-project --python 3.12 --with h5py --with numpy python -m atlas.finetune.demos \
      "$DATA/libero_datasets/libero_spatial" "$FT/demos/libero_spatial") >> "$LOG" 2>> "$ERR" \
      || { say "demo extraction failed; see $ERR"; exit 1; }
  fi
  say "rendering (resumes at the first missing demo)"
  "${RUNPY[@]}" -m atlas.finetune.render "$FT/demos/libero_spatial" "$FT/renders/libero_spatial" \
    ${stop_ts:+--stop-by "$stop_ts"} >> "$LOG" 2>> "$ERR"
  rc=$?
  if [ $rc -eq 3 ]; then say "stop-by reached while rendering; resume another night"; exit 0; fi
  if [ $rc -ne 0 ]; then say "render failed ($rc); see $ERR"; exit 1; fi
  for config in $CONFIGS; do
    config=$REPO/$config
    name=$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["name"])' "$config")
    say "training $name ($config)"
    "${RUNPY[@]}" -m atlas.finetune.train --config "$config" ${STOP_BY:+--stop-by "$STOP_BY"} >> "$LOG" 2>> "$ERR"
    rc=$?
    case $rc in
      0) say "training complete: $FT/runs/$name/policy" ;;
      3) say "stopped at stop-by with a checkpoint and policy/ (incomplete): resume another night"; exit 0 ;;
      *) say "training failed ($rc); see $ERR"; exit 1 ;;
    esac
  done
}

eval_stage() {
  local half inits arm policy rc
  for arm in $EVAL_ARMS; do
    policy=$FT/runs/$arm/policy
    [ -f "$policy/model.safetensors" ] || { say "no policy at $policy"; exit 1; }
    grep -q '"complete": true' "$policy/atlas_finetune.json" || say "WARNING: $arm stopped before its last step"
  done
  read -r -a LV <<< "$LEVELS"
  for half in a b; do
    if [ $half = a ]; then inits="20 21 22 23 24 25 26 27 28 29"; else inits="30 31 32 33 34 35 36 37 38 39"; fi
    for arm in stock $EVAL_ARMS; do
      if [ "$arm" = stock ]; then policy=$DATA/models/smolvla_libero; else policy=$FT/runs/$arm/policy; fi
      say "eval $arm, layouts $inits"
      # shellcheck disable=SC2086
      (cd "$REPO" && "${RUNPY[@]}" scripts/run_sweep.py --run-id "camft-$arm-$half" --factor camera --levels "${LV[@]}" \
        --init-states $inits --repeats 1 --seed-base "$SEED_BASE" --policy-path "$policy" --resume \
        ${STOP_BY:+--stop-by "$STOP_BY"}) >> "$LOG" 2>> "$ERR"
      rc=$?
      if [ $rc -eq 3 ]; then say "stop-by reached; resume another night"; exit 0; fi
      [ $rc -eq 0 ] || { say "run_sweep failed ($rc); see $ERR"; exit 1; }
    done
  done
  say "eval complete: python scripts/finetune/compare_policies.py --arms $EVAL_ARMS"
}

run() {
  local at=$1
  if [ "$at" != now ]; then
    local target; target=$(epoch "$at") || { say "bad start $at"; exit 2; }
    say "waiting until $at${STOP_BY:+, stop by $STOP_BY}"
    while [ "$(date +%s)" -lt "$target" ]; do sleep 30; done
  fi
  while [ -n "$(others)" ]; do say "another policy process is running: waiting 5 min"; sleep 300; done
  say "starting under caffeinate -i (commit $(git -C "$REPO" rev-parse --short HEAD))"
  case $STAGE in
    train) train_stage ;;
    eval) eval_stage ;;
    *) say "unknown STAGE $STAGE"; exit 2 ;;
  esac
}

status() {
  if alive; then echo "wrapper: running (pid $(cat "$PIDF"))"; else echo "wrapper: not running"; fi
  for r in "$FT"/runs/*/train.jsonl; do [ -f "$r" ] && echo "$(dirname "$r"): $(tail -n 1 "$r")"; done
  echo "rendered demos: $(ls "$FT"/renders/libero_spatial/task*/demo*.npz 2>/dev/null | grep -vc tmp) / 500"
  echo "--- $LOG (last 8 lines)"; tail -n 8 "$LOG" 2>/dev/null
}

stop() {
  if alive; then
    kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null || kill -TERM "$(cat "$PIDF")"
    say "stopped by '$0 stop'"; echo "stopped (training saves a checkpoint on SIGTERM)"
  else echo "not running"; fi
}

case "${1:-}" in
  start) detach "${2:?start needs \"YYYY-MM-DD HH:MM\"}" ;;
  resume) detach now ;;
  run) run "${2:-now}" ;;
  status) status ;;
  stop) stop ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
