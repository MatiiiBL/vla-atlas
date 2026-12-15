#!/bin/bash
# PREREG section 15 smoke test of the frozen checkout, plus stock fp32: one episode per arm, layout 45,
# lighting 1.0, seed base 50000 (episode seed 50045), through overnight.sh exactly as qr_chain.sh calls it
# (HF_HUB_OFFLINE=1, PYTHONPATH=checkout, REPEATS=1), under nice -n 15, one policy process at a time.
# Reads exit codes and timings only (wall_s, n_steps, policy_ms_median), never success.
set -u
CK=${CK:?checkout}
DATA=$HOME/vla-atlas-data
R=$DATA/finetune/runs/render/policy
OUT=$DATA/quantization/smoke-runsha
SHIM=/private/tmp/claude-501/s/970826154629/scratchpad/pgrep-python  # Python-only pgrep for overnight.sh (see the shim)
mkdir -p "$OUT"
cd "$CK" || exit 1
others() {  # pids of other Python policy processes
  for p in $(/usr/bin/pgrep -f "run_sweep|lerobot|atlas.finetune|quant_fidelity|safety|qr_chain"); do
    ps -o command= -p "$p" | head -1 | awk '{print $1}' | grep -qi python && echo "$p"
  done
}
one() {  # RUN_ID QUANT [POLICY_PATH]
  local id=$1 q=$2 pol=${3:-}
  if [ "$(date +%s)" -ge "$(date -j -f '%Y-%m-%d %H:%M' '2026-12-09 07:00' +%s)" ]; then
    echo "$(date '+%F %T') $id: past 07:00, not started"; return 1; fi
  while [ -n "$(others)" ]; do echo "$(date '+%F %T') waiting: python policy process $(others | tr '\n' ' ')"; sleep 30; done
  local t0=$(date +%s)
  echo "$(date '+%F %T') $id: start (quant $q${pol:+, policy $pol})"
  REPEATS=1 PYTHONPATH=$CK HF_HUB_OFFLINE=1 VIEWER_DIR=$OUT/viewer RESULTS_DIR=$OUT/results \
    STOP_BY="2026-12-09 07:15" RUN_ID=$id VIEWER_RUNS=$id FACTOR=lighting LEVELS=1.0 INITS=45 SEED_BASE=50000 \
    QUANT=$q POLICY_PATH=$pol PATH=$SHIM:$PATH nice -n 15 scripts/overnight.sh run now
  local rc=$? t1=$(date +%s)
  local f=$DATA/runs/$id/episodes.jsonl
  local timing=$("$CK/.venv/bin/python" -c "
import json,sys
for l in open('$f'):
    d=json.loads(l); print(f\"episodes 1 seed {d['seed']} wall_s {d['wall_s']} n_steps {d['n_steps']} policy_ms_median {d['policy_ms_median']} step_ms_median {d['step_ms_median']}\")
" 2>&1)
  local hq=$("$CK/.venv/bin/python" -c "
import json; h=json.load(open('$DATA/runs/$id/run.json')); c=h.get('config',{})
g=h.get('git',{}); print('run.json quant', h.get('quant','fp32 (absent)'), '| commit', g.get('commit','?')[:7], '| dirty', g.get('dirty','?'), '| macOS', h.get('machine',{}).get('os'), '| policy', c.get('policy_path','?'))
" 2>&1)
  echo "$(date '+%F %T') $id: exit $rc, process ${t0}->${t1} = $((t1 - t0)) s; $timing; $hq"
  grep -E "run_sweep.py exited|post-processing|finished" "$DATA/runs/$id/sweep.log" | tail -3 | sed "s/^/    /"
}
one qr-smoke-fp32        fp32
one qr-smoke-w8a8        w8a8
one qr-smoke-w4g32a8     w4g32a8
one qr-smoke-fp32lin     fp32lin
one qr-smoke-render-fp32 fp32 "$R"
echo "$(date '+%F %T') smoke done"
