"""Fit qr_chain.sh's dry-run queue into one window with measured speeds (expected values, no randomness).

Input: the QR_DRY=1 output (stdin), the smoke timings (JSON: arm -> {step_s, overhead_s}).
Per episode (PREREG section 8's model): seconds = fp32 seconds per episode at that level (power.json "budget",
from the reference's success rates and 44 s / 155 s per success / failure) x (the arm's seconds per step / fp32's)
+ 2 s between episodes. Per run: the arm's measured overhead (process start, load, quantise, post-processing).
The chain starts no run within 600 s of the stop, run_sweep.py no episode within 240 s of it.
Runs listed "(only if flagged)" are left out unless --flagged. Runs complete already (--done) are skipped.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timedelta

ap = argparse.ArgumentParser()
ap.add_argument("--speeds", required=True)
ap.add_argument("--start", default="2026-12-10 22:00")
ap.add_argument("--stop", default="2026-12-11 07:30")
ap.add_argument("--done", nargs="*", default=[])
ap.add_argument("--flagged", action="store_true")
ap.add_argument("--fp32-s", default='{"0": 89.26, "20": 117.38, "30": 117.38, "0.15": 78.66, "1.6": 100.79}')
a = ap.parse_args()
speeds = json.load(open(a.speeds))
fp32_s = json.loads(a.fp32_s)
ref_step = speeds["fp32"]["step_s"]
t = datetime.strptime(a.start, "%Y-%m-%d %H:%M")
stop = datetime.strptime(a.stop, "%Y-%m-%d %H:%M")
rows, total_eps, run_eps = [], 0, 0
line_re = re.compile(r"^(\S+)\s+(\S+)\s+(.+?)\s+seeds (\S+)\s+(\S+)\s+(\d+) episodes\s+layouts (.*)$")
ended = None
for line in sys.stdin:
    m = line_re.match(line.rstrip("\n"))
    if not m:
        continue
    rid, factor, levels, base, quant, n, rest = m.groups()
    flagged_only = "(only if flagged)" in rest
    render = "policy " in rest
    if flagged_only and not a.flagged:
        rows.append((rid, "left out (only if flagged)"))
        continue
    if rid in a.done:
        rows.append((rid, "complete, skipped"))
        continue
    levels = levels.split()
    n = int(n)
    key = ("render-" if render and quant == "fp32" else "") + quant
    sp = speeds.get(key, speeds.get(quant))
    ratio = sp["step_s"] / ref_step
    ep_s = [fp32_s[lv] * ratio + 2 for lv in levels]
    per_layout = n // len(levels)
    if ended:
        rows.append((rid, "not reached"))
        continue
    if t + timedelta(seconds=600) >= stop:
        rows.append((rid, "not started (under 10 min left)"))
        ended = ended or rid
        continue
    t0 = t
    t += timedelta(seconds=sp["overhead_s"])
    done = 0
    for _ in range(per_layout):
        for s in ep_s:
            if t + timedelta(seconds=240) >= stop:
                break
            t += timedelta(seconds=s)
            done += 1
    total_eps += done
    rows.append((rid, f"{t0:%a %H:%M} -> {t:%H:%M}  {done}/{n} episodes  ({quant}{', render' if render else ''}, "
                      f"{sum(ep_s) / len(ep_s):.0f} s/episode)"))
    if done < n:
        ended = rid
for rid, s in rows:
    print(f"{rid:24s} {s}")
print(f"expected end of the last episode: {t:%a %H:%M}; {total_eps} episodes; the night ends inside: {ended or 'nothing (queue done)'}")
