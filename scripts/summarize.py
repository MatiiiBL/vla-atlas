"""Summarize a sweep, and export it for the browser viewer.

  python scripts/summarize.py RUN_ID [RUN_ID ...] [--viewer]

Writes results/<run_id>/summary.json and results/<run_id>/episodes.jsonl (small,
committed: the numbers), and with --viewer, viewer/public/data/ (scene,
poses, videos: large, not committed).
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

import atlas.paths as P
from atlas.factors import FACTORS

REPO = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(run_id: str, results_dir: Path) -> dict:
    run_dir = P.DATA / "runs" / run_id
    header = json.loads((run_dir / "run.json").read_text())
    eps = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines() if line.strip()]
    cfg = header["config"]
    factor = FACTORS[cfg["factor"]]
    levels = []
    for lv in cfg["levels"]:
        sel = [e for e in eps if e["level"] == lv]
        k, n = sum(e["success"] for e in sel), len(sel)
        lo, hi = wilson(k, n)
        levels.append({
            "level": lv, "label": factor.label(lv), "stock": lv == factor.stock,
            "n": n, "successes": k, "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)],
            "median_steps_success": float(np.median([e["n_steps"] for e in sel if e["success"]])) if k else None,
        })
    # Paired view: for each init state, which levels succeeded.
    by_init = {}
    for e in eps:
        by_init.setdefault(e["init_state"], {})[str(e["level"])] = e["success"]
    wall = [e["wall_s"] for e in eps]
    pol = [e["policy_ms_median"] for e in eps if e["policy_ms_median"]]
    stp = [e["step_ms_median"] for e in eps if e["step_ms_median"]]
    summary = {
        "run_id": run_id,
        "what": (f"{header['policy']['type']} ({Path(cfg['policy_path']).name}) on {cfg['suite']} task "
                 f"{cfg['task_id']}, factor '{cfg['factor']}', {len(cfg['init_states'])} stored initial states "
                 f"x {len(cfg['levels'])} levels x {cfg['repeats']} repeat(s), simulated"),
        "instruction": eps[0]["instruction"] if eps else None,
        "factor": cfg["factor"],
        "factor_description": factor.description,
        "levels": levels,
        "paired": {str(k): v for k, v in sorted(by_init.items())},
        "n_episodes": len(eps),
        "timing": {
            "episode_wall_s_median": round(float(np.median(wall)), 1) if wall else None,
            "total_wall_min": round(sum(wall) / 60, 1),
            "policy_call_ms_median_of_episode_medians": round(float(np.median(pol)), 1) if pol else None,
            "env_step_ms_median_of_episode_medians": round(float(np.median(stp)), 1) if stp else None,
            "note": "step time = one full loop iteration: policy call + sim step + recording",
        },
        "config": cfg,
        "policy": header["policy"],
        "machine": header["machine"],
        "versions": header["versions"],
        "git": header["git"],
        "started": header["started"],
    }
    out = results_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.copy(run_dir / "episodes.jsonl", out / "episodes.jsonl")
    return summary


def export_viewer(summary: dict, dest: Path) -> dict:
    run_id = summary["run_id"]
    src = P.DATA / "runs" / run_id
    dst = dest / "runs" / run_id
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "scene", dst / "scene")
    episodes = []
    for line in (src / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        ed = dst / "episodes" / e["episode_id"]
        ed.mkdir(parents=True)
        meta = json.loads((src / "episodes" / e["episode_id"] / "meta.json").read_text())
        poses = np.load(src / "episodes" / e["episode_id"] / "poses.npy")
        meta["nbody"] = int(poses.shape[1])
        (ed / "poses.bin").write_bytes(np.ascontiguousarray(poses, dtype="<f4").tobytes())
        (ed / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
        shutil.copy(src / "episodes" / e["episode_id"] / "agentview.mp4", ed / "agentview.mp4")
        episodes.append({k: e[k] for k in ("level", "init_state", "success", "success_step", "n_steps")}
                        | {"id": e["episode_id"]})
    m, v, g = summary["machine"], summary["versions"], summary["git"]
    n_per = summary["levels"][0]["n"] if summary["levels"] else 0
    return {
        "run_id": run_id,
        "factor": summary["factor"],
        "factor_description": summary["factor_description"],
        "instruction": summary["instruction"],
        "policy_label": "SmolVLA (LIBERO fine-tune)",
        "levels": summary["levels"],
        "episodes": episodes,
        "provenance": (
            f"Measured {summary['started'][:10]} on an {m['chip']} ({m['model']}, {m['memory_gb']} GB, {m['os']}): "
            f"SmolVLA, HuggingFaceVLA/smolvla_libero, on {summary['config']['suite']} task "
            f"{summary['config']['task_id']}, in MuJoCo {v['mujoco']} via robosuite {v['robosuite']} / LIBERO "
            f"(hf-libero {v['hf-libero']}), lerobot {v['lerobot']}, torch {v['torch']} on MPS. "
            f"{summary['n_episodes']} episodes, {n_per} per level. Commit {g['commit'][:7]}"
            f"{' (dirty tree)' if g['dirty'] else ''}."
        ),
        "notes": (
            "Simulation only: one small policy, one scene, one task, a handful of episodes per level. "
            "Success is LIBERO's own goal check. The intervals are wide because the samples are small; "
            "read the dots as a first look, not as a measurement of the model in general."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results",
                    help="where summary.json goes (default: results/, which is committed)")
    a = ap.parse_args()
    runs = []
    for rid in a.run_ids:
        s = summarize(rid, a.results_dir)
        print(json.dumps({"run": rid, "levels": [(l["label"], f"{l['successes']}/{l['n']}") for l in s["levels"]],
                          "timing": s["timing"]}, indent=1))
        if a.viewer:
            runs.append(export_viewer(s, REPO / "viewer" / "public" / "data"))
    if a.viewer:
        (REPO / "viewer" / "public" / "data" / "atlas.json").write_text(json.dumps({"runs": runs}, indent=1))


if __name__ == "__main__":
    main()
