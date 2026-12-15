#!/bin/bash
# launchd launcher for quantisation nights 2-9 (Dec 11-18). Stays in the foreground: the chain is exec'd,
# so launchd's job is the chain itself and nothing is reaped. No nohup. Stop: kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)  (process group)
set -u
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin  # D9: launchd gives a bare PATH; ffmpeg lives in /opt/homebrew/bin
DATA=${QR_DATA:-$HOME/vla-atlas-data}; ARM=${QR_ARM:-$DATA/qr-arm}; LOG=$ARM/launch.log
TODAY=$(date +%F)
echo "$(date '+%F %T') nights launcher fired (test=${QR_TEST:-0})" >> "$LOG"
case "$TODAY" in 2026-12-1[1-8]) ;; *) [ "${QR_TEST:-0}" = 1 ] || { echo "not a planned night ($TODAY); exit" >> "$LOG"; exit 0; } ;; esac
MARK=$ARM/night-$TODAY.launched
[ -e "$MARK" ] && { echo "already launched for $TODAY; exit" >> "$LOG"; exit 0; }
PIDF=$DATA/qr-chain.pid
if [ -f "$PIDF" ] && ps -o command= -p "$(cat "$PIDF")" 2>/dev/null | grep -q "qr_chain\.sh"; then echo "chain already alive (pid $(cat "$PIDF")); exit" >> "$LOG"; exit 0; fi
CK=/Users/matias/orca/workspaces/vla-atlas/qr-run-e43ad45
[ "$(/usr/bin/git -C "$CK" rev-parse HEAD)" = e43ad45d2541fab3162e83e5209b3c6e4e2b28bd ] || { echo "checkout not at RUNSHA; refusing" >> "$LOG"; exit 1; }
[ -z "$(/usr/bin/git -C "$CK" status --porcelain)" ] || { echo "checkout dirty; refusing" >> "$LOG"; exit 1; }
# D7: episode line counts per qr run before this night starts (counts only, no outcomes)
{ echo "# $(date '+%F %T') episode lines before night of $TODAY"; for f in "$DATA"/runs/qr-*/episodes.jsonl; do [ -f "$f" ] && echo "$(basename "$(dirname "$f")") $(grep -c . "$f")"; done; } >> "$ARM/line-counts.txt"
echo "blocking-process check:" >> "$LOG"
ps -Ao pid=,command= | grep -E "scripts/run_sweep\.py|lerobot_eval|lerobot-eval|scripts/quant_fidelity\.py" | grep -v grep | cut -c1-200 >> "$LOG"
START="$TODAY 22:00"; STOP="$(date -j -v+1d -f %F "$TODAY" +%F) 07:30"
touch "$MARK"; echo $$ > "$PIDF"
echo "$(date '+%F %T') exec chain pid $$ window $START -> $STOP" >> "$LOG"
cd "$CK" || exit 1
if [ "${QR_TEST:-0}" = 1 ]; then
  exec /usr/bin/nice -n 15 /usr/bin/caffeinate -i /bin/bash -c "QR_DRY=1 /bin/bash scripts/qr_chain.sh '$START' '$STOP' | tail -1; sleep ${QR_TEST_SLEEP:-75}; echo test-survived" >> "$ARM/chain-test.log" 2>&1
fi
exec /usr/bin/nice -n 15 /usr/bin/caffeinate -i /bin/bash scripts/qr_chain.sh "$START" "$STOP" >> "$DATA/qr-chain.log" 2>&1 < /dev/null
