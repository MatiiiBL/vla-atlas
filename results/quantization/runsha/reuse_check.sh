#!/bin/bash
# PREREG section 15 reuse check (queue step 0, 12 episodes) from the frozen checkout, the four commands as written
# there, under nice -n 15, one policy process at a time. Only change: PATH puts a pgrep first that reports only
# Python processes, because another agent's waiter shell (pid 67589, sleeping until Wed 08:00) mentions
# lerobot_eval / lerobot-eval in its command line and overnight.sh's plain `pgrep -f` would wait on it all night.
# Then analyze_quant --repro per pair: counts and differing cells only (no success rates are read).
# As run on 2026-12-08 this script also printed each run's seconds (removed: they reveal episode lengths of
# study cells) and its summary print failed on a bash 3.2 quoting bug (fixed); the JSONs were written either way.
set -u
CK=${CK:?checkout}
SHIM=/private/tmp/claude-501/s/970826154629/scratchpad/pgrep-python
OUT=$HOME/vla-atlas-data/quantization/reuse-check
mkdir -p "$OUT"
cd "$CK" || exit 1
others() {
  for p in $(/usr/bin/pgrep -f "run_sweep|lerobot|atlas.finetune|quant_fidelity|safety|qr_chain"); do
    ps -o command= -p "$p" | head -1 | awk '{print $1}' | grep -qi python && echo "$p"
  done
}
gate() {
  if [ "$(date +%s)" -ge "$(date -j -f '%Y-%m-%d %H:%M' '2026-12-09 06:45' +%s)" ]; then
    echo "$(date '+%F %T') past 06:45, not starting $1"; exit 1; fi
  while [ -n "$(others)" ]; do echo "$(date '+%F %T') waiting: python policy process $(others | tr '\n' ' ')"; sleep 30; done
  echo "$(date '+%F %T') $1: start"
}
export PATH=$SHIM:$PATH
E="REPEATS=1 PYTHONPATH=$PWD HF_HUB_OFFLINE=1 VIEWER_DIR=$HOME/vla-atlas-data/qr-viewer RESULTS_DIR=$HOME/vla-atlas-data/qr-results FACTOR=camera LEVELS='0 30' SEED_BASE=20000 QUANT=fp32"
R=$HOME/vla-atlas-data/finetune/runs/render/policy
gate qr-repro-stockA;  eval "$E RUN_ID=qr-repro-stockA VIEWER_RUNS=qr-repro-stockA INITS='20 21 22' nice -n 15 scripts/overnight.sh run now"; echo "$(date '+%F %T') qr-repro-stockA: exit $?"
gate qr-repro-stockB;  eval "$E RUN_ID=qr-repro-stockB VIEWER_RUNS=qr-repro-stockB INITS=30 nice -n 15 scripts/overnight.sh run now"; echo "$(date '+%F %T') qr-repro-stockB: exit $?"
gate qr-repro-renderA; eval "$E RUN_ID=qr-repro-renderA VIEWER_RUNS=qr-repro-renderA INITS=20 POLICY_PATH=$R nice -n 15 scripts/overnight.sh run now"; echo "$(date '+%F %T') qr-repro-renderA: exit $?"
gate qr-repro-renderB; eval "$E RUN_ID=qr-repro-renderB VIEWER_RUNS=qr-repro-renderB INITS=30 POLICY_PATH=$R nice -n 15 scripts/overnight.sh run now"; echo "$(date '+%F %T') qr-repro-renderB: exit $?"
for pair in "qr-repro-stockA camft-stock-a" "qr-repro-stockB camft-stock-b" "qr-repro-renderA camft-render-a" "qr-repro-renderB camft-render-b"; do
  set -- $pair
  .venv/bin/python scripts/analyze_quant.py --repro "$1" "$2" > "$OUT/$1.json" 2> "$OUT/$1.err"
  echo "$(date '+%F %T') repro $1 vs $2: exit $?"
  .venv/bin/python -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k: d.get(k) for k in ("shared","identical_poses","identical_actions","differ","pass","note")})' "$OUT/$1.json"
done
echo "$(date '+%F %T') reuse check done"
