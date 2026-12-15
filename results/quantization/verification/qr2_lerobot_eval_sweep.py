"""qr-verify2: run one checkout's scripts/run_sweep.py in this process (as `python <checkout>/scripts/run_sweep.py
ARGS` would) and record which atlas modules ran. The file name contains `lerobot_eval` so that other jobs' pgrep
guards count this process as a policy process.

  PYTHONPATH=<checkout> HF_HUB_OFFLINE=1 nice -n 15 python qr2_lerobot_eval_sweep.py <checkout> <out.json> ARGS...
"""
import json
import os
import runpy
import subprocess
import sys
import time

PAT = "run_sweep.py|lerobot|atlas.finetune|atlas/finetune|quant_fidelity"
CUTOFF = time.mktime(time.strptime("2026-12-09 06:30", "%Y-%m-%d %H:%M"))


def ancestors():
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        r = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True)
        try:
            pid = int(r.stdout.strip())
        except ValueError:
            break
    return pids


def guard():
    if time.time() >= CUTOFF:
        raise SystemExit("NOT LOADING: past 06:30 Wed Dec 9")
    out = subprocess.run(["pgrep", "-f", PAT], capture_output=True, text=True).stdout
    mine, others = ancestors(), []
    for pid in (int(t) for t in out.split() if t.isdigit()):
        if pid in mine:
            continue
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        first = cmd.strip().splitlines()[0] if cmd.strip() else ""
        if first and "python" in first.split(" ")[0].lower():
            others.append(f"{pid} {first[:200]}")
    if others:
        raise SystemExit("NOT LOADING, other policy-like Python processes:\n  " + "\n  ".join(others))


ck = os.path.realpath(sys.argv[1])
out_path = sys.argv[2]
args = sys.argv[3:]
guard()
script = os.path.join(ck, "scripts", "run_sweep.py")
sys.argv = [script] + args
sys.path[0] = os.path.dirname(script)  # what `python <script>` puts first
status, t0 = "returned", time.time()
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    status = f"SystemExit({e.code!r})"
finally:
    mods = {m: getattr(sys.modules.get(m), "__file__", None)
            for m in ("atlas", "atlas.paths", "atlas.sweep", "atlas.integration", "atlas.quantize")}
    rec = {"checkout": ck, "args": args, "status": status, "wall_s": round(time.time() - t0, 1), "modules": mods,
           "all_atlas_modules_from_checkout": all(f is None or os.path.realpath(f).startswith(ck + "/atlas/")
                                                  for f in mods.values()),
           "atlas_quantize_imported": "atlas.quantize" in sys.modules,
           "env": {k: os.environ.get(k) for k in ("PYTHONPATH", "HF_HUB_OFFLINE", "PYTHONDONTWRITEBYTECODE")}}
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)
    print("wrapper:", json.dumps(rec), flush=True)
