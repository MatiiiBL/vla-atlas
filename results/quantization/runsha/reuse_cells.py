"""Per-cell reuse check, independent of analyze_quant: for every cell (level, layout, seed) of the qr-repro runs,
sha256 of poses.npy and of the stored actions vs the camft run's same cell. Prints cell keys and hash equality
only (no success, no step counts)."""
import hashlib, json, os, sys
R = os.path.expanduser("~/vla-atlas-data/runs")
pairs = [("qr-repro-stockA", "camft-stock-a"), ("qr-repro-stockB", "camft-stock-b"),
         ("qr-repro-renderA", "camft-render-a"), ("qr-repro-renderB", "camft-render-b")]
def cells(run):
    out = {}
    for l in open(f"{R}/{run}/episodes.jsonl"):
        e = json.loads(l)
        out[(str(e["level"]), int(e["init_state"]), int(e["seed"]))] = e["episode_id"]
    return out
def h(run, ep, f):
    return hashlib.sha256(open(f"{R}/{run}/episodes/{ep}/{f}", "rb").read()).hexdigest()
def acts(run, ep):
    return json.load(open(f"{R}/{run}/episodes/{ep}/meta.json"))["actions"]
rows = []
for a, b in pairs:
    ca, cb = cells(a), cells(b)
    for k in sorted(ca, key=lambda k: (k[1], float(k[0]))):
        if k not in cb:
            rows.append({"run": a, "ref": b, "level": k[0], "layout": k[1], "seed": k[2], "result": "no shared cell"})
            continue
        pa, pb = h(a, ca[k], "poses.npy"), h(b, cb[k], "poses.npy")
        same_act = acts(a, ca[k]) == acts(b, cb[k])
        rows.append({"run": a, "ref": b, "level": k[0], "layout": k[1], "seed": k[2], "poses_sha256": pa[:16],
                     "poses_identical": pa == pb, "actions_identical": same_act,
                     "result": "pass" if pa == pb else "FAIL"})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
for r in rows:
    print(f"{r['run']:17s} vs {r['ref']:15s} camera {r['level']:>4s}  layout {r['layout']}  seed {r['seed']}  "
          f"poses {r.get('poses_sha256', '-')}  {r['result']}{'' if r.get('actions_identical', True) else ' (actions differ)'}")
print({p: all(r["result"] == "pass" for r in rows if r["ref"].startswith(f"camft-{p}")) for p in ("stock", "render")})
