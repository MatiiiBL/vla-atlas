"""Summarize a sweep, and export it for the browser viewer.

  python scripts/summarize.py RUN_ID [RUN_ID ...] [--viewer]

Writes results/<run_id>/summary.json and results/<run_id>/episodes.jsonl (small,
committed: the numbers), and with --viewer, viewer/public/data/ (scene,
poses, videos: large, not committed).

The viewer gets each scene packed for the web (viewer/tools/pack-scene.mjs:
simplified, quantized, meshopt-compressed, textures deduplicated) under
data/scenes/<hash of the raw export>/, so runs of the same scene share one copy.
Packing needs Node and `npm ci` in viewer/.
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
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


def checkpoint_name(cfg: dict) -> str:
    """"smolvla_libero" for the stock checkpoint; "fine-tuned: render" for .../runs/render/policy, which
    scripts/finetune/overnight.sh evaluates (every fine-tuned checkpoint's folder is called "policy")."""
    p = Path(cfg["policy_path"])
    return f"fine-tuned: {p.parent.name}" if p.name == "policy" else p.name


def per_level(counts: list[int], what: str = "episodes per level") -> str:
    """"40 episodes per level", or "20–40 episodes per level" for a run stopped between levels."""
    lo, hi = min(counts, default=0), max(counts, default=0)
    return f"{lo} {what}" if lo == hi else f"{lo}–{hi} {what}"


def sessions(header: dict, n_episodes: int) -> list[dict]:
    """Every (re)start of the run that recorded episodes, with its commit: header["git"] is only the first one's."""
    ss = header["sessions"]
    if ss[0]["skipped"]:  # started before sessions were recorded, and resumed since
        ss = [{"started": header["started"], "skipped": 0, "git": header["git"]}, *ss]
    done = [s["skipped"] for s in ss] + [n_episodes]
    known = done == sorted(done)  # else episodes were lost between sessions and run again: whose, run.json does not say
    return [{"started": s["started"], "episodes": b - a if known else None, "commit": s["git"]["commit"],
             "dirty_code": s["git"].get("dirty_code", s["git"]["dirty"])} for s, a, b in zip(ss, done, done[1:]) if b != a]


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
    # Paired view: for each init state and level, the outcome of every repeat (seed), in repeat order.
    by_init = {}
    for e in sorted(eps, key=lambda e: e.get("repeat", 0)):
        by_init.setdefault(e["init_state"], {}).setdefault(str(e["level"]), []).append(e["success"])
    # Cells: one (initial state, level) pair over its seeds, with its own interval.
    cells = []
    for init in sorted(by_init):
        for lv in cfg["levels"]:
            outs = by_init[init].get(str(lv), [])
            k, n = sum(outs), len(outs)
            lo, hi = wilson(k, n)
            cells.append({"init_state": init, "level": lv, "n": n, "successes": k,
                          "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]})
    wall = [e["wall_s"] for e in eps]
    pol = [e["policy_ms_median"] for e in eps if e["policy_ms_median"]]
    stp = [e["step_ms_median"] for e in eps if e["step_ms_median"]]
    summary = {
        "run_id": run_id,
        "what": (f"{header['policy']['type']} ({checkpoint_name(cfg)}) on {cfg['suite']} task "
                 f"{cfg['task_id']}, factor '{cfg['factor']}', {len(cfg['init_states'])} stored initial states "
                 f"x {len(cfg['levels'])} levels x {cfg['repeats']} repeat(s), simulated"),
        "instruction": eps[0]["instruction"] if eps else None,
        "factor": cfg["factor"],
        "factor_description": factor.description,
        "axis_label": factor.axis_label or cfg["factor"],
        "levels": levels,
        "paired": {str(k): v for k, v in sorted(by_init.items())},
        "cells": cells,
        "interval_note": ("95% Wilson score intervals. A level's interval pools its initial states and seeds as if "
                          "independent; episodes from the same initial state are correlated, so it is too narrow "
                          "when initial states differ a lot. Each cell's interval covers its seeds only."),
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
    if "sessions" in header:
        summary["sessions"] = sessions(header, len(eps))
    if "quant" in header:  # a quantised run (atlas/quantize.py); fp32 runs have neither key, as before
        summary["what"] += f", quantised: {header['quant']}"
        summary["quant"] = header["quant"]
        summary["quantization"] = header.get("quantization")
    out = results_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.copy(run_dir / "episodes.jsonl", out / "episodes.jsonl")
    return summary


def stock_scene_json(raw_scene: Path, first_meta: dict) -> bytes:
    """The raw scene.json with stock lights. Exports made before scene.json had a "stock" flag were
    written after the run's first episode had scaled every light by its level; undo that from the
    stock values the episode recorded (the viewer applies each episode's level itself)."""
    scene = json.loads((raw_scene / "scene.json").read_text())
    if "stock" not in scene and first_meta["factor"] == "lighting" and first_meta["level"] != 1.0:
        lv, info = first_meta["level"], first_meta["factor_info"]
        for light, diffuse in zip(scene["lights"], info["light_diffuse_stock"]):
            light["diffuse"] = [round(x, 4) for x in diffuse]  # recorded from float32
            light["ambient"] = [round(x / lv, 4) for x in light["ambient"]]
        scene["headlight"] = {"diffuse": [round(x, 4) for x in info["headlight_diffuse_stock"]],
                              "ambient": [round(x / lv, 4) for x in scene["headlight"]["ambient"]]}
    scene.setdefault("stock", True)
    # canonical bytes, so the same scene hashes the same whichever run exported it
    return json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()


def pack_scene(raw_scene: Path, first_meta: dict, first_frame: np.ndarray, dest: Path) -> str:
    """Pack a raw scene export for the web, once per distinct scene. Returns its path under dest."""
    scene_json = stock_scene_json(raw_scene, first_meta)
    h = hashlib.sha256(b"scene.json" + scene_json)
    for f in sorted(raw_scene.iterdir()):
        if f.name != "scene.json":
            h.update(f.name.encode())
            h.update(f.read_bytes())
    rel = f"scenes/{h.hexdigest()[:12]}"
    out = dest / rel
    if not (out / "scene.json").exists():
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            shutil.copytree(raw_scene, raw)
            (raw / "scene.json").write_bytes(scene_json)
            # Every body's pose at step 0: the packer simplifies meshes far from the policy camera more.
            frame = Path(tmp) / "frame.json"
            frame.write_text(json.dumps({"poses": np.round(first_frame, 6).tolist()}))
            res = subprocess.run(["node", str(REPO / "viewer" / "tools" / "pack-scene.mjs"), str(raw),
                                  str(out), "--frame", str(frame)], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"pack-scene failed (run `npm ci` in viewer/?):\n{res.stderr}")
            report = json.loads(res.stdout)
            print(f"packed {raw_scene} -> {rel}: {report['triangles'][0]} -> {report['triangles'][1]} triangles, "
                  f"meshes.bin {report['meshes_bin'] / 1e6:.2f} MB")
    return rel


def check_scene_fits(run_id: str) -> None:
    """A run exports one scene, its first episode's; a sweep over the background factor's rooms would need one per level."""
    src = P.DATA / "runs" / run_id
    raw = src / "scene" / "scene.json"
    if not raw.exists():
        return
    nbody = len(json.loads(raw.read_text())["bodies"])
    for e in (json.loads(line) for line in (src / "episodes.jsonl").read_text().splitlines() if line.strip()):
        n = np.load(src / "episodes" / e["episode_id"] / "poses.npy", mmap_mode="r").shape[1]
        if n != nbody:
            raise SystemExit(f"{run_id}: {e['episode_id']} has {n} bodies and the run's scene {nbody}, so the viewer "
                             "cannot replay it; it needs one run per background")


def export_viewer(summary: dict, dest: Path) -> dict:
    run_id = summary["run_id"]
    src = P.DATA / "runs" / run_id
    dst = dest / "runs" / run_id
    lines = [json.loads(line) for line in (src / "episodes.jsonl").read_text().splitlines() if line.strip()]
    check_scene_fits(run_id)
    if dst.exists():
        shutil.rmtree(dst)
    first_dir = src / "episodes" / lines[0]["episode_id"]
    first_meta = json.loads((first_dir / "meta.json").read_text())
    scene = pack_scene(src / "scene", first_meta, np.load(first_dir / "poses.npy")[0], dest)
    episodes = []
    for e in lines:
        ed = dst / "episodes" / e["episode_id"]
        ed.mkdir(parents=True)
        meta = json.loads((src / "episodes" / e["episode_id"] / "meta.json").read_text())
        poses = np.load(src / "episodes" / e["episode_id"] / "poses.npy")
        meta["nbody"] = int(poses.shape[1])
        (ed / "poses.bin").write_bytes(np.ascontiguousarray(poses, dtype="<f4").tobytes())
        (ed / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
        shutil.copy(src / "episodes" / e["episode_id"] / "agentview.mp4", ed / "agentview.mp4")
        episodes.append({k: e[k] for k in ("level", "init_state", "success", "success_step", "n_steps")}
                        | {"id": e["episode_id"], "repeat": e.get("repeat", 0), "seed": e["seed"]})
    m, v, g = summary["machine"], summary["versions"], summary["git"]
    parts = summary.get("sessions") or [{"commit": g["commit"], "dirty_code": g.get("dirty_code", g["dirty"])}]
    commits = list(dict.fromkeys(s["commit"][:7] or "unknown" for s in parts))  # a resumed run may span several
    ckpt, device = checkpoint_name(summary["config"]), summary["config"]["device"].upper()
    stock = ckpt == P.SMOLVLA_LIBERO.name
    quant = f", quantised: {summary['quant']}" if "quant" in summary else ""
    return {
        "run_id": run_id,
        "scene": scene,
        "factor": summary["factor"],
        "factor_description": summary["factor_description"],
        "axis_label": summary["axis_label"],
        "instruction": summary["instruction"],
        "policy_label": f"SmolVLA ({'LIBERO fine-tune' if stock else ckpt}{quant})",
        "levels": summary["levels"],
        "cells": summary["cells"],
        "episodes": episodes,
        "provenance": (
            f"Measured {summary['started'][:10]} on an {m['chip']} ({m['model']}, {m['memory_gb']} GB, {m['os']}): "
            f"SmolVLA, {'HuggingFaceVLA/smolvla_libero' if stock else ckpt}{quant}, on {summary['config']['suite']} task "
            f"{summary['config']['task_id']}, in MuJoCo {v['mujoco']} via robosuite {v['robosuite']} / LIBERO "
            f"(hf-libero {v['hf-libero']}), lerobot {v['lerobot']}, torch {v['torch']} on {device}. "
            f"{summary['n_episodes']} episodes, {per_level([lv['n'] for lv in summary['levels']], 'per level')}. "
            f"Commit{'s' if len(commits) > 1 else ''} {', '.join(commits)}"
            f"{' (uncommitted code changes)' if any(s['dirty_code'] for s in parts) else ''}."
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
    ap.add_argument("--viewer-dir", type=Path, default=REPO / "viewer" / "public" / "data",
                    help="where --viewer writes (default: viewer/public/data/)")
    a = ap.parse_args()
    summaries = []
    for rid in a.run_ids:
        s = summarize(rid, a.results_dir)
        print(json.dumps({"run": rid, "levels": [(l["label"], f"{l['successes']}/{l['n']}") for l in s["levels"]],
                          "timing": s["timing"]}, indent=1))
        summaries.append(s)
    if a.viewer:
        for rid in a.run_ids:  # before writing any
            check_scene_fits(rid)
        runs = [export_viewer(s, a.viewer_dir) for s in summaries]
        (a.viewer_dir / "atlas.json").write_text(json.dumps({"runs": runs}, indent=1))


if __name__ == "__main__":
    main()
