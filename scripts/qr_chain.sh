#!/bin/bash
# The quantisation x shift study's overnight queue (paper/quantization-robustness/PREREG.md, section 9).
# One queue, in priority order, the same every night: a run already complete is skipped, a run cut short by the
# previous night's stop time resumes where it stopped (overnight.sh always passes --resume), and nothing starts
# within 10 minutes of the stop time. This file schedules nothing: whoever runs a night launches it, e.g.
#
#   PY=$HOME/orca/workspaces/vla-atlas/scope-and-slice/.venv/bin/python
#   nohup "$PY" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i /bin/bash \
#     <checkout>/scripts/qr_chain.sh "2026-12-08 22:00" "2026-12-09 07:30" \
#     >> $HOME/vla-atlas-data/qr-chain.log 2>&1 < /dev/null &
#   echo $! > $HOME/vla-atlas-data/qr-chain.pid        # stop: kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)
#
# <checkout> is a clean worktree at the frozen quantisation commit, with .venv (a symlink to the project venv);
# the chain runs from the checkout it lives in. `QR_DRY=1` prints the queue instead of running it.
# While a night runs, no other command line on the machine may contain the text scripts/run_sweep.py,
# lerobot_eval, lerobot-eval or scripts/quant_fidelity.py (overnight.sh's process check would wait on it).
#
# The queue never changes by a commit (the runs' commit is frozen). The contingencies of PREREG.md sections 4, 10
# and 11 act through files outside the repo, each recorded by an amendment before the night it affects:
#   ~/vla-atlas-data/qr-skip.txt            run IDs, one per line, that leave the queue (floor stop, technical stop)
#   ~/vla-atlas-data/qr-rerun.txt           run IDs, one per line, replaced by RUN_ID-r2 with the same settings
#                                            (a run that failed the run.json checks)
#   ~/vla-atlas-data/qr-flags/rerun-A-ref    run block set A's reference here (reuse check failed, or cells missing)
#   ~/vla-atlas-data/qr-flags/rerun-A-render the same for the fine-tuned policy
set -uo pipefail
[ $# -eq 2 ] || { echo "usage: $0 'YYYY-MM-DD HH:MM' 'YYYY-MM-DD HH:MM'  (start, stop)"; exit 2; }
CK=$(cd "$(dirname "$0")/.." && pwd)
cd "$CK" || exit 1
DATA=${VLA_ATLAS_DATA:-$HOME/vla-atlas-data}
DRY=${QR_DRY:-0}
Q8=w8a8      # "int8": int8 weights (per output channel) and int8 inputs (per token), every component
Q4=w4g32a8   # "int4": int4 weights (groups of 32 inputs) and int8 inputs (per token), every component
R=$DATA/finetune/runs/render/policy   # the camera-robust fine-tuned policy (PLAN.md)

if [ "$DRY" != 1 ]; then
  [ -x .venv/bin/python ] || { echo "no .venv in $CK"; exit 1; }
  [ -z "$(git status --porcelain -- atlas scripts pyproject.toml viewer/tools)" ] || { echo "uncommitted code in $CK"; exit 1; }
  PYTHONPATH=$CK .venv/bin/python -c "from atlas.quantize import parse_arm as p; p('$Q8'); p('$Q4'); p('fp32lin')" \
    || { echo "this checkout cannot run arms $Q8 $Q4 fp32lin"; exit 1; }
fi
START=$(date -j -f "%Y-%m-%d %H:%M:%S" "$1:00" +%s) || exit 2
STOP=$(date -j -f "%Y-%m-%d %H:%M:%S" "$2:00" +%s) || exit 2
if [ "$DRY" != 1 ]; then
  { [ "$STOP" -gt "$START" ] && [ $((STOP - START)) -le 34200 ] && [ "$STOP" -gt $(( $(date +%s) + 1800 )) ]; } \
    || { echo "bad window: $1 -> $2 (at most 9.5 h, ending more than 30 min from now)"; exit 2; }
fi
export STOP_BY="$2" REPEATS=1 PYTHONPATH=$CK HF_HUB_OFFLINE=1 \
  VIEWER_DIR=$DATA/qr-viewer RESULTS_DIR=$DATA/qr-results   # summaries out of the repo (PREREG section 10)
echo "$(date '+%F %T') qr_chain: $CK at $(git rev-parse --short HEAD), macOS $(sw_vers -productVersion), window $1 -> $2"
listed() {  # RUN_ID FILE: the ID is a line of the file (spaces, tabs and CRs ignored)
  [ "$(tr -d ' \t\r' < "$2" 2>/dev/null | grep -cxF "$1")" != 0 ]
}
for f in qr-skip.txt qr-rerun.txt; do
  [ -s "$DATA/$f" ] && echo "$(date '+%F %T') $f: $(tr -d ' \t\r' < "$DATA/$f" | tr '\n' ' ')"
done
ls "$DATA/qr-flags" 2>/dev/null | sed "s/^/$(date '+%F %T') flag: /"
[ "$DRY" = 1 ] || while [ "$(date +%s)" -lt "$START" ]; do sleep 30; done

L0_4="0 1 2 3 4"; L5_9="5 6 7 8 9"; L10_14="10 11 12 13 14"; L15_19="15 16 17 18 19"
L0_9="$L0_4 $L5_9"; L10_19="$L10_14 $L15_19"
L20_29="20 21 22 23 24 25 26 27 28 29"; L30_39="30 31 32 33 34 35 36 37 38 39"; L20_39="$L20_29 $L30_39"
C="0 20 30"; LT="0.15 1.6"

q() {  # RUN_ID FACTOR LEVELS INITS SEED_BASE QUANT [POLICY_PATH]
  [ -n "$3" ] && [ -n "$4" ] && [ -n "$5" ] && [ -n "$6" ] || { echo "$1: empty setting"; exit 2; }
  local f=$DATA/runs/$1/episodes.jsonl n
  n=$(( $(echo $3 | wc -w) * $(echo $4 | wc -w) ))
  if listed "$1" "$DATA/qr-skip.txt"; then echo "$(date '+%F %T') $1: skipped (qr-skip.txt)"; return 0; fi
  if listed "$1" "$DATA/qr-rerun.txt"; then set -- "$1-r2" "${@:2}"; fi
  if [ "$DRY" = 1 ]; then printf '%-24s %-8s %-9s seeds %-5s %-8s %3d episodes  layouts %s %s\n' "$1" "$2" "$3" "$5" "$6" "$n" "$4" "${7:+policy $7}${IFFLAG:+ (only if flagged)}"; return 0; fi
  if [ -s "$f" ] && [ "$(grep -c . "$f")" -ge "$n" ]; then return 0; fi
  if [ $(( $(date +%s) + 600 )) -ge "$STOP" ]; then echo "$(date '+%F %T') $1: under 10 min left, not started"; return 0; fi
  echo "$(date '+%F %T') $1: start"
  local rc
  RUN_ID=$1 VIEWER_RUNS=$1 FACTOR=$2 LEVELS=$3 INITS=$4 SEED_BASE=$5 QUANT=$6 POLICY_PATH=${7:-} \
    scripts/overnight.sh run now
  rc=$?
  echo "$(date '+%F %T') $1: exit $rc"
}

# 0. the reuse check: this commit, unquantised, must reproduce cells of all four fine-tune evaluation runs;
#    then, only if flagged (PREREG section 4), block set A's reference run here
q qr-repro-stockA camera "0 30" "20 21 22" 20000 fp32
q qr-repro-stockB camera "0 30" "30"       20000 fp32
q qr-repro-renderA camera "0 30" "20"      20000 fp32 "$R"
q qr-repro-renderB camera "0 30" "30"      20000 fp32 "$R"
if [ -f "$DATA/qr-flags/rerun-A-ref" ] || [ "$DRY" = 1 ]; then IFFLAG=1 q qr-camA-ref camera "$C" "$L20_39" 20000 fp32; fi
if [ -f "$DATA/qr-flags/rerun-A-render" ] || [ "$DRY" = 1 ]; then IFFLAG=1 q qr-camA-render-ref camera "$C" "$L20_39" 20000 fp32 "$R"; fi
# 1. primary, block set A (reference = the fine-tune evaluation's camft-stock-a/b)
q qr-camA-$Q8 camera "$C" "$L20_39" 20000 $Q8
q qr-camA-$Q4 camera "$C" "$L20_39" 20000 $Q4
# 2. primary, block set B, in groups of five layouts, reference first, the quantised order alternating
q qr-camB1-ref camera "$C" "$L0_4"   40000 fp32; q qr-camB1-$Q8 camera "$C" "$L0_4"   40000 $Q8; q qr-camB1-$Q4 camera "$C" "$L0_4"   40000 $Q4
q qr-camB2-ref camera "$C" "$L5_9"   40000 fp32; q qr-camB2-$Q4 camera "$C" "$L5_9"   40000 $Q4; q qr-camB2-$Q8 camera "$C" "$L5_9"   40000 $Q8
q qr-camB3-ref camera "$C" "$L10_14" 40000 fp32; q qr-camB3-$Q8 camera "$C" "$L10_14" 40000 $Q8; q qr-camB3-$Q4 camera "$C" "$L10_14" 40000 $Q4
q qr-camB4-ref camera "$C" "$L15_19" 40000 fp32; q qr-camB4-$Q4 camera "$C" "$L15_19" 40000 $Q4; q qr-camB4-$Q8 camera "$C" "$L15_19" 40000 $Q8
# 3. quantised determinism: a fresh process must reproduce two cells of each quantised arm
q qr-repro-camA-$Q8 camera "0 30" "20" 20000 $Q8
q qr-repro-camA-$Q4 camera "0 30" "20" 20000 $Q4
# 4. primary, block set C (second block for every layout)
q qr-camC1-ref camera "$C" "$L0_9"   41000 fp32; q qr-camC1-$Q8 camera "$C" "$L0_9"   41000 $Q8; q qr-camC1-$Q4 camera "$C" "$L0_9"   41000 $Q4
q qr-camC2-ref camera "$C" "$L10_19" 41000 fp32; q qr-camC2-$Q4 camera "$C" "$L10_19" 41000 $Q4; q qr-camC2-$Q8 camera "$C" "$L10_19" 41000 $Q8
q qr-camC3-ref camera "$C" "$L20_29" 41000 fp32; q qr-camC3-$Q8 camera "$C" "$L20_29" 41000 $Q8; q qr-camC3-$Q4 camera "$C" "$L20_29" 41000 $Q4
q qr-camC4-ref camera "$C" "$L30_39" 41000 fp32; q qr-camC4-$Q4 camera "$C" "$L30_39" 41000 $Q4; q qr-camC4-$Q8 camera "$C" "$L30_39" 41000 $Q8
# 4, continued. primary, block set D (third block for every layout)
q qr-camD1-ref camera "$C" "$L0_9"   42000 fp32; q qr-camD1-$Q8 camera "$C" "$L0_9"   42000 $Q8; q qr-camD1-$Q4 camera "$C" "$L0_9"   42000 $Q4
q qr-camD2-ref camera "$C" "$L10_19" 42000 fp32; q qr-camD2-$Q4 camera "$C" "$L10_19" 42000 $Q4; q qr-camD2-$Q8 camera "$C" "$L10_19" 42000 $Q8
q qr-camD3-ref camera "$C" "$L20_29" 42000 fp32; q qr-camD3-$Q8 camera "$C" "$L20_29" 42000 $Q8; q qr-camD3-$Q4 camera "$C" "$L20_29" 42000 $Q4
q qr-camD4-ref camera "$C" "$L30_39" 42000 fp32; q qr-camD4-$Q4 camera "$C" "$L30_39" 42000 $Q4; q qr-camD4-$Q8 camera "$C" "$L30_39" 42000 $Q8
# 5. secondary: lighting
q qr-lightB1-ref lighting "$LT" "$L0_9"   40000 fp32; q qr-lightB1-$Q8 lighting "$LT" "$L0_9"   40000 $Q8; q qr-lightB1-$Q4 lighting "$LT" "$L0_9"   40000 $Q4
q qr-lightB2-ref lighting "$LT" "$L10_19" 40000 fp32; q qr-lightB2-$Q4 lighting "$LT" "$L10_19" 40000 $Q4; q qr-lightB2-$Q8 lighting "$LT" "$L10_19" 40000 $Q8
q qr-lightA-ref  lighting "$LT" "$L20_39" 20000 fp32; q qr-lightA-$Q8  lighting "$LT" "$L20_39" 20000 $Q8; q qr-lightA-$Q4  lighting "$LT" "$L20_39" 20000 $Q4
# 6. descriptive: the fine-tuned policy quantised (reference = camft-render-a/b); the fp32lin control
q qr-camA-render-$Q8 camera "$C" "$L20_39" 20000 $Q8 "$R"
q qr-camA-render-$Q4 camera "$C" "$L20_39" 20000 $Q4 "$R"
q qr-camA-fp32lin camera "$C" "$L20_39" 20000 fp32lin
# 7. extension, only on nights granted beyond the planned five: block set E (fourth block for every layout)
q qr-camE1-ref camera "$C" "$L0_9"   43000 fp32; q qr-camE1-$Q8 camera "$C" "$L0_9"   43000 $Q8; q qr-camE1-$Q4 camera "$C" "$L0_9"   43000 $Q4
q qr-camE2-ref camera "$C" "$L10_19" 43000 fp32; q qr-camE2-$Q4 camera "$C" "$L10_19" 43000 $Q4; q qr-camE2-$Q8 camera "$C" "$L10_19" 43000 $Q8
q qr-camE3-ref camera "$C" "$L20_29" 43000 fp32; q qr-camE3-$Q8 camera "$C" "$L20_29" 43000 $Q8; q qr-camE3-$Q4 camera "$C" "$L20_29" 43000 $Q4
q qr-camE4-ref camera "$C" "$L30_39" 43000 fp32; q qr-camE4-$Q4 camera "$C" "$L30_39" 43000 $Q4; q qr-camE4-$Q8 camera "$C" "$L30_39" 43000 $Q8
echo "$(date '+%F %T') qr_chain: queue done for this window"
