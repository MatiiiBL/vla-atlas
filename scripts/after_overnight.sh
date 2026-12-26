#!/bin/bash
# The colour experiment, chained after the overnight lighting sweep: 9 levels (the stock black bowl; red,
# green, blue, yellow with the stock instruction; the same four with the instruction naming the colour)
# x LIBERO's stored initial states 0-19 x 3 seeds = 540 episodes of SmolVLA on LIBERO-Spatial task 0.
#
#   scripts/after_overnight.sh start    detach; wait until the overnight lighting wrapper (scripts/overnight.sh run)
#                                       and every policy process have exited, then run
#   scripts/after_overnight.sh check    print what `start` would wait for, and the plan; runs nothing
#   scripts/after_overnight.sh resume   detach; run as soon as no policy process is running, skipping recorded episodes
#   scripts/after_overnight.sh status   alive or not, episodes done, the last log lines
#   scripts/after_overnight.sh stop     stop the wrapper and the sweep (recorded episodes are kept)
#
# It never touches overnight.sh or its process; it only watches for them with pgrep. It starts when the lighting
# wrapper has exited, whether that sweep finished or stopped (the log says which); if the lighting sweep is
# resumed later, overnight.sh itself waits for this one. Order is seed, then initial state, then level, so
# stopping after any number of episodes leaves complete paired blocks. Overrides: RUN_ID LEVELS INITS REPEATS
# RESULTS_DIR.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${VLA_ATLAS_DATA:-$HOME/vla-atlas-data}
RUN_ID=${RUN_ID:-colour2-9x20x3}
LEVELS=${LEVELS:-0 1 2 3 4 11 12 13 14}
INITS=${INITS:-$(seq -s ' ' 0 19)}
REPEATS=${REPEATS:-3}
RESULTS_DIR=${RESULTS_DIR:-$REPO/results}
LIGHTING_LOG=$DATA/runs/lighting2-5x4x8/sweep.log
RUN_DIR=$DATA/runs/$RUN_ID
LOG=$RUN_DIR/sweep.log
ERR=$RUN_DIR/sweep.err
PIDF=$RUN_DIR/wrapper.pid
PY=$REPO/.venv/bin/python
OVERNIGHT='scripts/overnight.sh run'
POLICY='scripts/run_sweep.py|lerobot_eval|lerobot-eval|scripts/quant_fidelity.py|-m atlas.finetune.(train|render)'
read -r -a LV <<< "$LEVELS"
read -r -a IN <<< "$INITS"
TOTAL=$(( ${#LV[@]} * ${#IN[@]} * REPEATS ))
mkdir -p "$RUN_DIR"

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [after_overnight] $*" >> "$LOG"; }
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
done_count() { if [ -s "$RUN_DIR/episodes.jsonl" ]; then grep -c . "$RUN_DIR/episodes.jsonl"; else echo 0; fi; }
others() { pgrep -f "$OVERNIGHT" > /dev/null || pgrep -f "$POLICY" > /dev/null; }

detach() {  # $1 = wait|now
  if alive; then echo "already running (pid $(cat "$PIDF")); see: $0 status"; exit 1; fi
  if [ "$1" = wait ] && ! pgrep -f "$OVERNIGHT" > /dev/null; then
    echo "note: no '$OVERNIGHT' process is waiting or running; this will start as soon as no policy process runs"
  fi
  nohup "$PY" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    caffeinate -i /bin/bash "$REPO/scripts/after_overnight.sh" run "$1" >> "$LOG" 2>> "$ERR" < /dev/null &
  echo $! > "$PIDF"
  echo "detached (pid $!, its own session), $RUN_ID: $TOTAL episodes, after the overnight lighting sweep"
  echo "progress: tail -f $LOG"
}

run() {
  say "waiting for the overnight lighting wrapper and any policy process to exit (checked every 60 s)"
  while others; do sleep 60; done
  say "lighting log, last line: $(tail -n 1 "$LIGHTING_LOG" 2>/dev/null)"
  say "starting $RUN_ID ($TOTAL episodes; $(done_count) already recorded) under caffeinate -i"
  caffeinate -i "$PY" "$REPO/scripts/run_sweep.py" --run-id "$RUN_ID" --factor colour \
    --levels "${LV[@]}" --init-states "${IN[@]}" --repeats "$REPEATS" --resume >> "$LOG" 2>> "$ERR"
  local rc=$?
  say "run_sweep.py exited with $rc; $(done_count)/$TOTAL episodes recorded"
  if [ "$rc" -ne 0 ] || [ "$(done_count)" -lt "$TOTAL" ]; then say "not complete: see $ERR, then: $0 resume"; exit 1; fi
  cd "$REPO" || exit 1
  local ok=1
  "$PY" scripts/summarize.py "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  for s in plot_atlas plot_cells levels_strip; do
    "$PY" "scripts/$s.py" "$RUN_ID" --results-dir "$RESULTS_DIR" >> "$LOG" 2>> "$ERR" || ok=0
  done
  if [ $ok = 1 ]; then say "finished: results in $RESULTS_DIR/$RUN_ID (not committed)"; else say "post-processing errors: see $ERR"; fi
}

check() {
  echo "$RUN_ID: ${#LV[@]} levels (${LV[*]}) x ${#IN[@]} initial states x $REPEATS seeds = $TOTAL episodes; $(done_count) recorded"
  echo "would wait for: '$OVERNIGHT' -> $(pgrep -f "$OVERNIGHT" | tr '\n' ' ')  policy processes -> $(pgrep -f "$POLICY" | tr '\n' ' ')"
  if others; then echo "so it would wait"; else echo "so it would start now"; fi
}

status() {
  if alive; then echo "wrapper: running (pid $(cat "$PIDF"))"; else echo "wrapper: not running"; fi
  echo "episodes recorded: $(done_count)/$TOTAL  ($RUN_DIR/episodes.jsonl)"
  echo "--- $LOG (last 8 lines)"; tail -n 8 "$LOG" 2>/dev/null
}

stop() {
  if alive; then
    kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null || kill -TERM "$(cat "$PIDF")"
    say "stopped; resume with: $0 resume"; echo "stopped; recorded episodes are kept"
  else echo "not running"; fi
}

case "${1:-}" in
  start) detach wait ;;
  resume) detach now ;;
  run) run ;;
  check) check ;;
  status) status ;;
  stop) stop ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac
