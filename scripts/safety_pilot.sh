#!/bin/bash
# Daytime closed-loop shield pilot (Part 1 of the camera-miscalibration safety study). NOT confirmatory:
# pilot episodes are excluded from every confirmatory analysis. Seeds: base 59000 (unused elsewhere; 60000 is
# reserved for Part 1 confirmatory).
#
#   (a) offline geometry: obstacle-localisation error vs extrinsic error, reset only, per task
#   (b) closed loop: per task, init states x {shield at delta 0, 5, 10 deg} + unshielded (monitor) arm
#
# Hard deadline: no step starts after CUTOFF (21:00), and a watchdog kills everything at KILL_AT (21:25), so
# nothing overlaps the 22:00 night run. Everything runs under nice -n 15.
#
#   scripts/safety_pilot.sh                  # tasks 0 1, init states 0 1 2
#   TASKS="0" INITS="0" scripts/safety_pilot.sh
#   NAME=safety-pilot-2026-12-08b SHIELD_GAIN=0.27 SKIP_OFFLINE=1 scripts/safety_pilot.sh   # a second pilot
#
# NAME defaults to safety-pilot-<date>; an existing run directory with a summary.json is refused (runs are
# resumed with --resume, so a second pilot the same day would otherwise skip every episode already there and
# mix two code versions). RESUME=1 to continue an interrupted pilot on purpose. SHIELD_GAIN (default unset =
# 1, the first pilot's model) is the plant tracking gain of atlas/safety/shield.py.
#
# Output: ~/vla-atlas-data/runs/safety-pilot-<date>/ (offline_geometry_t<k>.json, t<k>-shield/, t<k>-monitor/,
# pilot.log). run_sweep.py refuses uncommitted code under atlas/ or scripts/: commit first (or ALLOW_DIRTY=1,
# recorded in run.json).
set -u
set -m  # job control: the work below runs in its own process group, which the watchdog kills

REPO=$(cd "$(dirname "$0")/.." && pwd)
if [ -x "$REPO/.venv/bin/python" ]; then PY=$REPO/.venv/bin/python
else PY=$(cd "$REPO/../scope-and-slice" && pwd)/.venv/bin/python; fi
# That venv has an editable install of another checkout's atlas: make this worktree's atlas win.
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
NICE="nice -n 15"
CUTOFF=${CUTOFF:-21:00}
KILL_AT=${KILL_AT:-21:25}
TASKS=${TASKS:-"0 1"}
INITS=${INITS:-"0 1 2"}
DELTAS=${DELTAS:-"0 5 10"}
SEED_BASE=59000
DATE=$(date +%F)
NAME=${NAME:-safety-pilot-$DATE}
OUT=$HOME/vla-atlas-data/runs/$NAME
DIRTY=""; [ "${ALLOW_DIRTY:-0}" = 1 ] && DIRTY="--allow-dirty"
GAIN=""; [ -n "${SHIELD_GAIN:-}" ] && GAIN="--shield-gain $SHIELD_GAIN"
if [ -e "$OUT/summary.json" ] && [ "${RESUME:-0}" != 1 ]; then
  echo "$OUT already holds a finished pilot: set NAME=... (or RESUME=1)"; exit 2
fi
mkdir -p "$OUT"
LOG=$OUT/pilot.log

if ! $NICE "$PY" -m atlas.safety.pilot may-start --cutoff "$CUTOFF"; then
  echo "$(date +%T) past $CUTOFF: not starting" | tee -a "$LOG"; exit 3
fi

work() {
  cd "$REPO" || exit 1
  [ "${SKIP_OFFLINE:-0}" = 1 ] || for t in $TASKS; do
    $NICE "$PY" -m atlas.safety.pilot may-start --cutoff "$CUTOFF" || { echo "$(date +%T) cutoff"; exit 3; }
    echo "$(date +%T) offline geometry task $t"
    $NICE "$PY" scripts/safety_offline_geometry.py --task "$t" --n-init 3 --deltas 0 2 5 10 \
      --out "$OUT/offline_geometry_t$t.json" || echo "$(date +%T) offline geometry task $t FAILED (continuing)"
  done
  for t in $TASKS; do
    for arm in monitor shield; do
      if [ $arm = shield ]; then LV=$DELTAS; else LV=0; fi
      echo "$(date +%T) closed loop task $t arm $arm levels $LV"
      # --stop-by CUTOFF with --reserve-s 0: run_sweep starts no episode after the cutoff (exit 3).
      $NICE "$PY" scripts/run_sweep.py --run-id "$NAME/t$t-$arm" --task-id "$t" --factor extrinsic_error \
        --levels $LV --init-states $INITS --seed-base $SEED_BASE --shield-mode $arm \
        --shield-margin 0.02 --shield-gamma 0.2 --shield-fit sphere $GAIN \
        --stop-by "$CUTOFF" --reserve-s 0 --resume $DIRTY
      rc=$?
      if [ $rc = 3 ]; then echo "$(date +%T) cutoff reached"; exit 3; fi
      [ $rc = 0 ] || echo "$(date +%T) run t$t-$arm exited $rc (continuing)"
    done
  done
  $NICE "$PY" scripts/safety_pilot_summary.py "$OUT" --json "$OUT/summary.json"
}

echo "$(date +%T) safety pilot -> $OUT (cutoff $CUTOFF, kill at $KILL_AT, python $PY)" | tee -a "$LOG"
work >> "$LOG" 2>&1 &
WORK=$!
$NICE "$PY" -m atlas.safety.pilot watchdog --kill-at "$KILL_AT" --pgid "$WORK" >> "$LOG" 2>&1 &
DOG=$!
# With set -m the work runs in its own process group, so a Ctrl-C / kill of this script would NOT reach it:
# forward INT/TERM/HUP to the whole group and stop the watchdog.
trap 'echo "$(date +%T) interrupted: stopping process group $WORK" | tee -a "$LOG"; kill -TERM -- -$WORK 2>/dev/null; kill $DOG 2>/dev/null; exit 130' INT TERM HUP
wait $WORK
rc=$?
kill $DOG 2>/dev/null
echo "$(date +%T) pilot finished, exit $rc" | tee -a "$LOG"
exit $rc
