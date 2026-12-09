#!/bin/bash
# qr-verify2 steps; every policy process runs alone, one after another:  bash run2.sh <step>
#   c2        claim 2: one episode at base 220c220, at CK (default), at CK --quant fp32; then compare (CPU)
#   pstock    claims 1+4 on the stock policy: fp32, fp32lin, w8a8, w4g32a8 (CK deep+hooked, bfcf55a, my reference)
#   pft       the same on the fine-tuned policy
#   rstock    claim 3: fresh process, CK w8a8 + w4g32a8 chunks/hashes again (+ w8 deep+hooked: weight-only arm)
#   rft       claim 3 on the fine-tuned policy
set -uo pipefail
V=/private/tmp/claude-501/s/970826154629/scratchpad/verify2
CK=/Users/matias/orca/workspaces/vla-atlas/qr-run-e43ad45
BASE=$V/base220
PY=$CK/.venv/bin/python
STOCK=$HOME/vla-atlas-data/models/smolvla_libero
FT=$HOME/vla-atlas-data/finetune/runs/render/policy
cd "$V" || exit 1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

sweep() {  # $1 run id, $2 checkout, rest: extra run_sweep args
  local rid=$1 src=$2; shift 2
  echo "$(date +%T) start $rid"
  PYTHONPATH=$src nice -n 15 "$PY" "$V/qr2_lerobot_eval_sweep.py" "$src" "out/$rid.wrapper.json" --run-id "$rid" \
    --factor lighting --levels 1.0 --init-states 0 --seed-base 1000 "$@" > "out/$rid.log" 2> "out/$rid.err"
  local rc=$?; echo "$(date +%T) $rid exit $rc"; return $rc
}
probe() {  # $1 tag, rest: probe args
  local tag=$1; shift
  echo "$(date +%T) start $tag"
  PYTHONPATH=$CK nice -n 15 "$PY" "$V/qr2_lerobot_eval_probe.py" --checkout "$CK" --out "out/$tag.json" "$@" \
    > "out/$tag.log" 2> "out/$tag.err"
  local rc=$?; echo "$(date +%T) $tag exit $rc"; return $rc
}
case "${1:-}" in
  c2)
    sweep qr-verify2-base "$BASE" || exit 1
    sweep qr-verify2-ck "$CK" || exit 1
    sweep qr-verify2-ckfp32 "$CK" --quant fp32 || exit 1
    "$PY" "$V/qr2_compare.py" c2 qr-verify2-base qr-verify2-ck qr-verify2-ckfp32 > out/C2_compare.json
    echo "$(date +%T) c2 compare exit $?" ;;
  pstock) probe P_stock --policy "$STOCK" --arms fp32 fp32lin w8a8 w4g32a8 --old --ref --deep --hooked ;;
  pft)    probe P_ft --policy "$FT" --arms fp32 fp32lin w8a8 w4g32a8 --old --ref --deep --hooked ;;
  rstock) probe R_stock --policy "$STOCK" --arms w8a8 w4g32a8 w8 --deep-arms w8 --hooked ;;
  rft)    probe R_ft --policy "$FT" --arms w8a8 w4g32a8 ;;
  *) echo "steps: c2 pstock pft rstock rft"; exit 2 ;;
esac
