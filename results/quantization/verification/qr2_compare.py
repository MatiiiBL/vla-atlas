"""qr-verify2 comparisons (CPU only, loads no policy).

  python qr2_compare.py c2 qr-verify2-base qr-verify2-ck qr-verify2-ckfp32
  python qr2_compare.py procs out/A.pt out/B.pt         chunks and weight hashes of the same key in two processes
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path.home() / "vla-atlas-data/runs"
TIMING = {"wall_s", "policy_ms_median", "step_ms_median"}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def c2(ids):
    runs, out = {}, {}
    for rid in ids:
        d = RUNS / rid
        header = json.loads((d / "run.json").read_text())
        eps = [json.loads(ln) for ln in (d / "episodes.jsonl").read_text().splitlines() if ln.strip()]
        ep = eps[0]["episode_id"]
        e = d / "episodes" / ep
        meta = json.loads((e / "meta.json").read_text())
        runs[rid] = (header, meta, e)
        out[rid] = {"n_episodes": len(eps), "episode": ep, "success": meta["success"], "n_steps": meta["n_steps"],
                    "n_policy_calls": meta["n_policy_calls"], "git_commit": header["git"]["commit"],
                    "git_dirty": header["git"]["dirty"], "header_keys": sorted(header),
                    "has_quant_keys": "quant" in header or "quantization" in header,
                    "poses_sha256": sha_file(e / "poses.npy"), "mp4_sha256": sha_file(e / "agentview.mp4"),
                    "files": sorted(p.name for p in e.iterdir())}
    ref = ids[0]
    h0, m0, e0 = runs[ref]
    p0 = np.load(e0 / "poses.npy")
    for rid in ids[1:]:
        h, m, e = runs[rid]
        p = np.load(e / "poses.npy")
        c0 = {k: v for k, v in h0["config"].items() if k != "run_id"}
        c = {k: v for k, v in h["config"].items() if k != "run_id"}
        diff_meta = sorted(k for k in set(m) | set(m0) if k not in TIMING and m.get(k) != m0.get(k))
        out[rid]["vs_" + ref] = {
            "poses_npy_bytes_identical": (e / "poses.npy").read_bytes() == (e0 / "poses.npy").read_bytes(),
            "poses_shape": list(p.shape), "poses_max_abs_diff": float(np.abs(p - p0).max()) if p.shape == p0.shape else None,
            "actions_identical": m["actions"] == m0["actions"],
            "meta_keys_differing_except_timing": diff_meta,
            "agentview_mp4_bytes_identical": (e / "agentview.mp4").read_bytes() == (e0 / "agentview.mp4").read_bytes(),
            "config_identical_except_run_id": c == c0,
            "header_keys_identical": sorted(h) == sorted(h0),
            "policy_block_identical": h["policy"] == h0["policy"],
            "versions_identical": h["versions"] == h0["versions"],
            "machine_identical": h["machine"] == h0["machine"],
        }
    print(json.dumps(out, indent=1))


def procs(fa, fb):
    import torch

    A, B = torch.load(fa, weights_only=False), torch.load(fb, weights_only=False)
    out = {"a": fa, "b": fb, "policy_a": A["policy"], "policy_b": B["policy"], "frames_equal": A["frames"] == B["frames"],
           "chunks": {}, "hashes": {}}
    for k in sorted(set(A["chunks"]) & set(B["chunks"])):
        x, y = A["chunks"][k], B["chunks"][k]
        out["chunks"][k] = {"bit_identical": bool(torch.equal(x.view(torch.int32), y.view(torch.int32))),
                            "max_abs": float((x - y).abs().max()), "shape": list(x.shape)}
    for k in sorted(set(A["hashes"]) & set(B["hashes"])):
        ha, hb = A["hashes"][k], B["hashes"][k]
        mods = sorted(set(ha) | set(hb))
        out["hashes"][k] = {"modules": len(mods), "eff_equal": sum(ha.get(n, (0,))[0] == hb.get(n, (1,))[0] for n in mods),
                            "weight_field_equal": sum(ha.get(n, (0, 0))[1] == hb.get(n, (1, 1))[1] for n in mods)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"c2": lambda: c2(sys.argv[2:]), "procs": lambda: procs(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
