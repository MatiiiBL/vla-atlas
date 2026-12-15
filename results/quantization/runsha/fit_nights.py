"""Night-by-night fill of qr_chain.sh's queue with measured speeds (expected values, no randomness), using the
chain's rules: no run starts within 600 s of the stop, no episode within 240 s (run_sweep.py), a cut run resumes
the next night (one more policy load). Seconds per episode as in fit_night.py.
Usage: python fit_nights.py --speeds speeds.json --done RUN... < dry_run_clean.txt
"""
import argparse
import json
import re
import sys
from datetime import datetime, timedelta

ap = argparse.ArgumentParser()
ap.add_argument("--speeds", required=True)
ap.add_argument("--done", nargs="*", default=[])
ap.add_argument("--first", default="2026-12-10")
ap.add_argument("--nights", type=int, default=10)
ap.add_argument("--fp32-s", default='{"0": 89.26, "20": 117.38, "30": 117.38, "0.15": 78.66, "1.6": 100.79}')
a = ap.parse_args()
speeds = json.load(open(a.speeds))
fp32_s = json.loads(a.fp32_s)
ref = speeds["fp32"]["step_s"]
line_re = re.compile(r"^(\S+)\s+(\S+)\s+(.+?)\s+seeds (\S+)\s+(\S+)\s+(\d+) episodes\s+layouts (.*)$")
queue = []
for line in sys.stdin:
    m = line_re.match(line.rstrip("\n"))
    if not m:
        continue
    rid, factor, levels, base, quant, n, rest = m.groups()
    if "(only if flagged)" in rest or rid in a.done:
        continue
    render = "policy " in rest
    sp = speeds.get(("render-" if render and quant == "fp32" else "") + quant, speeds.get(quant))
    eps = [fp32_s[lv] * sp["step_s"] / ref + 2 for lv in levels.split()] * (int(n) // len(levels.split()))
    queue.append({"id": rid, "eps": eps, "left": len(eps), "overhead": sp["overhead_s"]})
STAGES = [("camera 40 x 1 (A + B)", "qr-camB4-w8a8"), ("quantised determinism", "qr-repro-camA-w4g32a8"),
          ("camera 40 x 2 (+ C)", "qr-camC4-w8a8"), ("camera 40 x 3 (+ D)", "qr-camD4-w8a8"),
          ("lighting", "qr-lightA-w4g32a8"), ("planned queue (+ descriptive)", "qr-camA-fp32lin"),
          ("extension (+ E)", "qr-camE4-w8a8")]
day = datetime.strptime(a.first, "%Y-%m-%d")
done_on = {}
for k in range(a.nights):
    start = day + timedelta(days=k, hours=22)
    stop = start + timedelta(hours=9, minutes=30)
    t, n_eps, cut = start, 0, None
    for r in queue:
        if r["left"] == 0:
            continue
        if t + timedelta(seconds=600) >= stop:
            cut = cut or f"{r['id']} not started"
            break
        t += timedelta(seconds=r["overhead"])
        while r["left"] and t + timedelta(seconds=240) < stop:
            t += timedelta(seconds=r["eps"][len(r["eps"]) - r["left"]])
            r["left"] -= 1
            n_eps += 1
        if r["left"]:
            cut = f"{r['id']} cut at {len(r['eps']) - r['left']}/{len(r['eps'])}"
            break
        if r["id"] not in done_on:
            done_on[r["id"]] = start
    print(f"night {k + 1} ({start:%a %b %d}): {n_eps} episodes, last ends {t:%H:%M}; stops inside: {cut or 'queue done'}")
    if all(r["left"] == 0 for r in queue):
        break
for name, rid in STAGES:
    d = done_on.get(rid)
    print(f"  {name:32s} complete after the night of {d:%a %b %d}" if d else f"  {name:32s} not complete")
