#!/bin/bash
# The overnight lighting sweep: 5 lighting levels x 4 layouts (LIBERO's stored initial states 0-3)
# x 8 seeds per cell = 160 episodes of SmolVLA on LIBERO-Spatial task 0, one process.
#
#   scripts/overnight.sh start [HH:MM]   detach; wait until HH:MM today (default 23:00), then run
#   scripts/overnight.sh resume          detach; run now, skipping the episodes already recorded
#   scripts/overnight.sh status          alive or not, episodes done, the last log lines
#   scripts/overnight.sh stop            stop the wrapper and the sweep (recorded episodes are kept)
#
# The detached wrapper is its own session (it survives the terminal closing) and holds `caffeinate -i`
# from start to finish, so the Mac does not idle-sleep before or during the run (closing the lid still
# sleeps it; `resume` continues). The sweep itself also runs under `caffeinate -i`. When all episodes are
# recorded it writes the summary with per-cell 95% intervals, the figures and the viewer data into the
# working tree (nothing is committed). Settings can be overridden through the environment (the dry run
# does): RUN_ID FACTOR LEVELS INITS REPEATS SEED_BASE VIEWER_RUNS RESULTS_DIR VIEWER_DIR, and STOP_BY ("YYYY-MM-DD HH:MM":
# start no episode that might end after it; the run stops cleanly and `resume` continues it). QUANT picks a
# quantisation arm of atlas/quantize.py (default fp32: the policy untouched, everything as before; w8, w4, w8a8,
# w4a8, ...) and POLICY_PATH another checkpoint (default: run_sweep.py's, the stock SmolVLA-LIBERO).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${VLA_ATLAS_DATA:-$HOME/vla-atlas-data}
RUN_ID=${RUN_ID:-lighting2-5x4x8}
LEVELS=${LEVELS:-0.15 0.35 0.6 1.0 1.6}
INITS=${INITS:-0 1 2 3}
REPEATS=${REPEATS:-8}
SEED_BASE=${SEED_BASE:-1000}  # episode seed = SEED_BASE + initial state + 1000 x repeat
FACTOR=${FACTOR:-lighting}
STOP_BY=${STOP_BY:-}
QUANT=${QUANT:-fp32}
POLICY_PATH=${POLICY_PATH:-}
VIEWER_RUNS=${VIEWER_RUNS:-slice1-lighting slice1-repeat room1-livingroom $RUN_ID}
RESULTS_DIR=${RESULTS_DIR:-$REPO/results}
VIEWER_DIR=${VIEWER_DIR:-$REPO/viewer/public/data}
RUN_DIR=$DATA/runs/$RUN_ID
LOG=$RUN_DIR/sweep.log   # progress, one line per episode: tail -f this
ERR=$RUN_DIR/sweep.err   # progress bars, warnings, tracebacks
PIDF=$RUN_DIR/wrapper.pid
PY=$REPO/.venv/bin/python
read -r -a LV <<< "$LEVELS"
read -r -a IN <<< "$INITS"
TOTAL=$(( ${#LV[@]} * ${#IN[@]} * REPEATS ))
mkdir -p "$RUN_DIR"

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [wrapper] $*" >> "$LOG"; }
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
done_count() { if [ -s "$RUN_DIR/episodes.jsonl" ]; then grep -c . "$RUN_DIR/episodes.jsonl"; else echo 0; fi; }

detach() {  # $1 = start time (HH:MM or now)
  if alive; then echo "already running (pid $(cat "$PIDF")); see: $0 status"; exit 1; fi
  # a new session: no controlling terminal, not in this shell's process group
  nohup "$PY" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    caffeinate -i /bin/bash "$REPO/scripts/overnight.sh" run "$1" >> "$LOG" 2>> "$ERR" < /dev/null &
  echo $! > "$PIDF"
  echo "detached (pid $!, its own session), $RUN_ID: $TOTAL episodes, starting at $1"
  echo "progress: tail -f $LOG"
}

run() {  # foreground body, already under caffeinate -i
  local at=$1
  if [ "$at" != now ]; then
    local target
    target=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) $at:00" +%s) || { say "bad time $at"; exit 2; }
    if [ "$target" -le "$(date +%s)" ]; then say "$at has already passed today; starting now"; fi
    say "waiting until $at (wall clock, checked every 30 s)"
    while [ "$(date +%s)" -lt "$target" ]; do sleep 30; done
  fi
  # one sweep at a time on 16 GB: wait for any other policy process to finish
  while pgrep -f "scripts/run_sweep.py|lerobot_eval|lerobot-eval|scripts/quant_fidelity.py|-m atlas.finetune.(train|render)" > /dev/null; do
    say "another policy process is running (pgrep): waiting 5 min"; sleep 300
  done
  local q=; [ "$QUANT" != fp32 ] && q=$QUANT  # fp32: the command line and the log are what they were
  say "starting $RUN_ID ($TOTAL episodes; $(done_count) already recorded)${STOP_BY:+, stop by $STOP_BY}${q:+, quant $q}${POLICY_PATH:+, policy $POLICY_PATH} under caffeinate -i"
  caffeinate -i "$PY" "$REPO/scripts/run_sweep.py" --run-id "$RUN_ID" --factor "$FACTOR" \
    --levels "${LV[@]}" --init-states "${IN[@]}" --repeats "$REPEATS" --seed-base "$SEED_BASE" --resume ${STOP_BY:+--stop-by "$STOP_BY"} \
    ${q:+--quant "$q"} ${POLICY_PATH:+--policy-path "$POLICY_PATH"} >> "$LOG" 2>> "$ERR"
  local rc=$?
  say "run_sweep.py exited with $rc; $(done_count)/$TOTAL episodes recorded"
  if [ "$rc" -ne 0 ] || [ "$(done_count)" -lt "$TOTAL" ]; then
    say "not complete: see $ERR, then: $0 resume"; exit 1
  fi
  say "post-processing: summary (per-cell intervals), figures, viewer data"
  cd "$REPO" || exit 1
  local ok=1 r have=()
  "$PY" scripts/summarize.py "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  "$PY" scripts/plot_atlas.py "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  "$PY" scripts/plot_cells.py "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  "$PY" scripts/levels_strip.py "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  for r in $VIEWER_RUNS; do
    if [ -f "$DATA/runs/$r/run.json" ]; then have+=("$r"); else say "viewer data: no run $r on this machine, left out"; fi
  done
  [ ${#have[@]} -eq 0 ] || "$PY" scripts/summarize.py "${have[@]}" --viewer --results-dir "$RESULTS_DIR" \
    --viewer-dir "$VIEWER_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  if [ "$VIEWER_DIR" = "$REPO/viewer/public/data" ]; then
    (cd viewer && npx vite build >> "$LOG" 2>> "$ERR") || ok=0
  fi
  if [ $ok = 1 ]; then say "finished: results in $RESULTS_DIR/$RUN_ID, viewer data in $VIEWER_DIR"
  else say "post-processing had errors: see $ERR"; fi
}

status() {
  if alive; then echo "wrapper: running (pid $(cat "$PIDF"))"; else echo "wrapper: not running"; fi
  pgrep -fl "scripts/run_sweep.py" > /dev/null && echo "sweep process: $(pgrep -f 'scripts/run_sweep.py' | tr '\n' ' ')"
  echo "episodes recorded: $(done_count)/$TOTAL  ($RUN_DIR/episodes.jsonl)"
  echo "--- $LOG (last 8 lines)"; tail -n 8 "$LOG" 2>/dev/null
}

stop() {
  if alive; then
    kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null || kill -TERM "$(cat "$PIDF")"
    say "stopped by '$0 stop'; resume with: $0 resume"; echo "stopped; recorded episodes are kept"
  else echo "not running"; fi
}

case "${1:-}" in
  start) detach "${2:-23:00}" ;;
  resume) detach now ;;
  run) run "${2:-now}" ;;
  status) status ;;
  stop) stop ;;
  *) sed -n '2,18p' "$0"; exit 2 ;;
esac
